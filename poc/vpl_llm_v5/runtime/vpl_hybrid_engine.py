import gc
import json
import time
from pathlib import Path
import numpy as np
import vpl_gpu_core

class VPLHybridEngine:
    """Hybrid GPU (Vulkan/wgpu) + CPU (AVX2) VEM runtime."""

    def __init__(
        self,
        vplq4_dir: str,
        n_gpu_layers: int = 0,
        max_seq_len: int = 2048,
        eps_gate: float = 0.0,
        min_gate_layer: int = 18,
        num_threads: int = 4,
    ):
        self.bundle_dir = Path(vplq4_dir)
        with open(self.bundle_dir / "vpl_meta.json", "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        if self.meta.get("d_model", 0) >= 5120 and max_seq_len > 1536:
            max_seq_len = 1536

        self.max_seq_len = max_seq_len
        self.n_gpu_layers = min(n_gpu_layers, self.meta["n_layers"])
        self.cache_pos = 0
        self.embed_tokens = np.load(self.bundle_dir / "embed_tokens.npy", mmap_mode="r")
        final_norm = np.load(self.bundle_dir / "final_norm.npy")
        lm_head_q4 = (self.bundle_dir / "lm_head.q4").read_bytes()

        is_gpt_oss = self.meta.get("model_type") == "gpt_oss"

        self.rust_rt = vpl_gpu_core.RustVEMHybridRuntime(
            d_model=self.meta["d_model"],
            n_heads=self.meta["n_heads"],
            n_kv_heads=self.meta["n_kv_heads"],
            d_ff=self.meta["d_ff"],
            head_dim=self.meta.get("head_dim", 0),
            vocab_size=self.meta["vocab_size"],
            max_seq_len=max_seq_len,
            rms_eps=self.meta["rms_eps"],
            rope_theta=self.meta["rope_theta"],
            use_yarn=is_gpt_oss,
            eps_gate=eps_gate,
            min_gate_layer=min_gate_layer,
            num_threads=num_threads,
            enable_gpu=(self.n_gpu_layers > 0),
        )
        self.gpu_name = self.rust_rt.gpu_device_name()
        self.rust_rt.set_lm_head(final_norm, lm_head_q4)
        del final_norm, lm_head_q4
        self._load_all_layers(is_gpt_oss)
        gc.collect()

    def reset_cache(self):
        self.cache_pos = 0

    def _get_embed(self, token_id: int) -> np.ndarray:
        return np.ascontiguousarray(self.embed_tokens[token_id], dtype=np.float32)

    def _load_all_layers(self, is_gpt_oss: bool):
        is_moe = self.meta.get("is_moe", False)
        num_experts = self.meta.get("num_experts", 0)
        top_k = self.meta.get("top_k", 4)
        layer_types = self.meta.get("layer_types", [])
        sw_size = self.meta.get("sliding_window", 0)

        for l in range(self.meta["n_layers"]):
            ldir = self.bundle_dir / f"layer_{l:02d}"
            on_gpu = l < self.n_gpu_layers
            layer_sw = sw_size if (l < len(layer_types) and layer_types[l] == "sliding_attention") else 0

            common = dict(
                attn_norm=np.load(ldir / "attn_norm.npy"),
                w_q=(ldir / "w_q.q4").read_bytes(),
                w_k=(ldir / "w_k.q4").read_bytes(),
                w_v=(ldir / "w_v.q4").read_bytes(),
                w_o=(ldir / "w_o.q4").read_bytes(),
                ffn_norm=np.load(ldir / "ffn_norm.npy"),
                on_gpu=on_gpu,
                b_q=np.load(ldir / "b_q.npy") if (ldir / "b_q.npy").exists() else None,
                b_k=np.load(ldir / "b_k.npy") if (ldir / "b_k.npy").exists() else None,
                b_v=np.load(ldir / "b_v.npy") if (ldir / "b_v.npy").exists() else None,
                b_o=np.load(ldir / "b_o.npy") if (ldir / "b_o.npy").exists() else None,
                attn_sinks=np.load(ldir / "attn_sinks.npy") if (ldir / "attn_sinks.npy").exists() else None,
                sliding_window=layer_sw,
            )

            if is_moe:
                experts_gate = [(ldir / f"exp_{e:02d}_gate.q4").read_bytes() for e in range(num_experts)]
                experts_up = [(ldir / f"exp_{e:02d}_up.q4").read_bytes() for e in range(num_experts)]
                experts_down = [(ldir / f"exp_{e:02d}_down.q4").read_bytes() for e in range(num_experts)]
                b_router = np.load(ldir / "b_router.npy") if (ldir / "b_router.npy").exists() else None

                has_exp_bias = (ldir / "exp_00_gate_bias.npy").exists()
                exp_gb = [np.load(ldir / f"exp_{e:02d}_gate_bias.npy").tolist() for e in range(num_experts)] if has_exp_bias else None
                exp_ub = [np.load(ldir / f"exp_{e:02d}_up_bias.npy").tolist() for e in range(num_experts)] if has_exp_bias else None
                exp_db = [np.load(ldir / f"exp_{e:02d}_down_bias.npy").tolist() for e in range(num_experts)] if has_exp_bias else None

                self.rust_rt.add_moe_layer(
                    **common,
                    w_router=(ldir / "w_router.q4").read_bytes(),
                    experts_gate=experts_gate,
                    experts_up=experts_up,
                    experts_down=experts_down,
                    top_k=top_k,
                    is_gpt_oss=is_gpt_oss,
                    b_router=b_router,
                    experts_gate_bias=exp_gb,
                    experts_up_bias=exp_ub,
                    experts_down_bias=exp_db,
                )
            else:
                self.rust_rt.add_q4_layer(
                    **common,
                    w_gate=(ldir / "w_gate.q4").read_bytes(),
                    w_up=(ldir / "w_up.q4").read_bytes(),
                    w_down=(ldir / "w_down.q4").read_bytes(),
                )

    def forward_logits(self, token_id: int, pos: int) -> tuple[np.ndarray, int]:
        return self.rust_rt.step_logits(self._get_embed(token_id), pos)

    @staticmethod
    def sample_token(
        logits: np.ndarray,
        temperature: float = 0.7,
        top_p: float = 0.9,
        recent_ids: list[int] | None = None,
        rep_penalty: float = 1.03,
    ) -> int:
        logits = logits.copy()
        if recent_ids and rep_penalty != 1.0:
            for tid in set(recent_ids[-64:]):
                if logits[tid] > 0:
                    logits[tid] /= rep_penalty
                else:
                    logits[tid] *= rep_penalty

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

        if self.cache_pos + len(new_prompt_ids) + 64 >= self.max_seq_len:
            self.reset_cache()

        effective_max_tokens = min(max_new_tokens, self.max_seq_len - self.cache_pos - len(new_prompt_ids))
        if effective_max_tokens <= 0:
            self.reset_cache()
            effective_max_tokens = min(max_new_tokens, self.max_seq_len - len(new_prompt_ids))

        prefill_start = time.perf_counter()
        for tid in new_prompt_ids[:-1]:
            self.rust_rt.step_no_logits(self._get_embed(tid), self.cache_pos)
            self.cache_pos += 1
        logits, layers_used = self.forward_logits(new_prompt_ids[-1], self.cache_pos)
        self.cache_pos += 1
        prefill_ms = (time.perf_counter() - prefill_start) * 1000.0

        gen_start = time.perf_counter()
        total_layers = 0
        generated_ids: list[int] = []

        for step_idx in range(effective_max_tokens):
            total_layers += layers_used
            avg_layers = total_layers / (step_idx + 1)

            next_id = self.sample_token(
                logits,
                temperature=temperature,
                top_p=top_p,
                recent_ids=generated_ids,
                rep_penalty=1.03,
            )
            generated_ids.append(next_id)
            elapsed = time.perf_counter() - gen_start
            tps = (step_idx + 1) / max(elapsed, 1e-6)

            yield next_id, tps, prefill_ms, self.cache_pos, avg_layers

            if next_id in eos_ids or self.cache_pos >= self.max_seq_len:
                break
            logits, layers_used = self.forward_logits(next_id, self.cache_pos)
            self.cache_pos += 1

