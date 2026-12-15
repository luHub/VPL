import json
import time
from pathlib import Path
import numpy as np
import vpl_core

class VPLRustEngine:
    """Drop-in VEM runtime supporting both Dense (Qwen/Mistral) and MoE (gpt-oss-20B) models."""

    def __init__(
        self,
        vplq4_dir: str,
        max_seq_len: int = 4096,
        eps_gate: float = 1e-3,
        min_gate_layer: int = 18,
        num_threads: int = 4,  # Matched to Intel i7-4870HQ 4 physical cores
    ):
        self.bundle_dir = Path(vplq4_dir)
        with open(self.bundle_dir / "vpl_meta.json", "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.max_seq_len = max_seq_len
        self.cache_pos = 0
        self.embed_tokens = np.load(self.bundle_dir / "embed_tokens.npy")
        final_norm = np.load(self.bundle_dir / "final_norm.npy")
        lm_head_q4 = (self.bundle_dir / "lm_head.q4").read_bytes()

        self.rust_rt = vpl_core.RustVEMRuntime(
            d_model=self.meta["d_model"],
            n_heads=self.meta["n_heads"],
            n_kv_heads=self.meta["n_kv_heads"],
            d_ff=self.meta["d_ff"],
            vocab_size=self.meta["vocab_size"],
            max_seq_len=max_seq_len,
            rms_eps=self.meta["rms_eps"],
            rope_theta=self.meta["rope_theta"],
            eps_gate=eps_gate,
            min_gate_layer=min_gate_layer,
            num_threads=num_threads,
        )
        self.rust_rt.set_lm_head(final_norm, lm_head_q4)
        self._load_all_layers()

    def reset_cache(self):
        self.cache_pos = 0

    def _load_all_layers(self):
        is_moe = self.meta.get("is_moe", False)
        num_experts = self.meta.get("num_experts", 0)
        top_k = self.meta.get("top_k", 4)

        for l in range(self.meta["n_layers"]):
            ldir = self.bundle_dir / f"layer_{l:02d}"
            common = dict(
                attn_norm=np.load(ldir / "attn_norm.npy"),
                w_q=(ldir / "w_q.q4").read_bytes(),
                w_k=(ldir / "w_k.q4").read_bytes(),
                w_v=(ldir / "w_v.q4").read_bytes(),
                w_o=(ldir / "w_o.q4").read_bytes(),
                ffn_norm=np.load(ldir / "ffn_norm.npy"),
                b_q=np.load(ldir / "b_q.npy") if (ldir / "b_q.npy").exists() else None,
                b_k=np.load(ldir / "b_k.npy") if (ldir / "b_k.npy").exists() else None,
                b_v=np.load(ldir / "b_v.npy") if (ldir / "b_v.npy").exists() else None,
                b_o=np.load(ldir / "b_o.npy") if (ldir / "b_o.npy").exists() else None,
            )

            if is_moe:
                experts_gate = [(ldir / f"exp_{e:02d}_gate.q4").read_bytes() for e in range(num_experts)]
                experts_up = [(ldir / f"exp_{e:02d}_up.q4").read_bytes() for e in range(num_experts)]
                experts_down = [(ldir / f"exp_{e:02d}_down.q4").read_bytes() for e in range(num_experts)]
                b_router = np.load(ldir / "b_router.npy") if (ldir / "b_router.npy").exists() else None

                self.rust_rt.add_moe_layer(
                    **common,
                    w_router=(ldir / "w_router.q4").read_bytes(),
                    experts_gate=experts_gate,
                    experts_up=experts_up,
                    experts_down=experts_down,
                    top_k=top_k,
                    b_router=b_router,
                )
            else:
                self.rust_rt.add_q4_layer(
                    **common,
                    w_gate=(ldir / "w_gate.q4").read_bytes(),
                    w_up=(ldir / "w_up.q4").read_bytes(),
                    w_down=(ldir / "w_down.q4").read_bytes(),
                )
    def forward_logits(self, token_id: int, pos: int) -> tuple[np.ndarray, int]:
        return self.rust_rt.step_logits(self.embed_tokens[token_id], pos)

    @staticmethod
    def sample_token(logits: np.ndarray, temperature: float = 0.7, top_p: float = 0.9) -> int:
        if temperature <= 1e-5:
            return int(np.argmax(logits))
        scaled = logits / temperature
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)

        sorted_idx = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_idx]
        cutoff = np.searchsorted(np.cumsum(sorted_probs), top_p) + 1
        top_idx = sorted_idx[:cutoff]
        top_probs = sorted_probs[:cutoff]
        top_probs /= np.sum(top_probs)
        return int(np.random.choice(top_idx, p=top_probs))

    def generate_stream(
        self,
        new_prompt_ids: list[int],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_token_ids: set[int] | None = None,
    ):
        eos_ids = eos_token_ids or {151643, 151645, 200002, 199999, 2}

        if self.cache_pos + len(new_prompt_ids) + max_new_tokens >= self.max_seq_len:
            self.reset_cache()

        # 1. Fast prefill: skip vocabulary projection on non-final prompt tokens
        prefill_start = time.perf_counter()
        for tid in new_prompt_ids[:-1]:
            self.rust_rt.step_no_logits(self.embed_tokens[tid], self.cache_pos)
            self.cache_pos += 1
        logits, layers_used = self.forward_logits(new_prompt_ids[-1], self.cache_pos)
        self.cache_pos += 1
        prefill_ms = (time.perf_counter() - prefill_start) * 1000.0

        # 2. Autoregressive decode loop tracking running average of executed layers
        gen_start = time.perf_counter()
        total_layers = 0
        for step_idx in range(max_new_tokens):
            total_layers += layers_used
            avg_layers = total_layers / (step_idx + 1)

            next_id = self.sample_token(logits, temperature=temperature, top_p=top_p)
            elapsed = time.perf_counter() - gen_start
            tps = (step_idx + 1) / max(elapsed, 1e-6)

            yield next_id, tps, prefill_ms, self.cache_pos, avg_layers

            if next_id in eos_ids:
                break
            logits, layers_used = self.forward_logits(next_id, self.cache_pos)
            self.cache_pos += 1

