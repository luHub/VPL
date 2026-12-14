# poc/vpl_llm_v3/runtime/vpl_rust_engine.py (Part 1 of 3)
import json
import time
from pathlib import Path
import numpy as np
import vpl_core


class VPLRustEngine:
    """Drop-in replacement for vpl_v3_engine.py backed by compiled Rust AVX2 + Q4_0."""

    def __init__(
        self,
        vplq4_dir: str,
        max_seq_len: int = 4096,
        eps_gate: float = 1e-3,
        min_gate_layer: int = 6,
        num_threads: int = 4,  # Matched to Intel i7-4870HQ 4 physical cores
    ):
        self.bundle_dir = Path(vplq4_dir)
        with open(self.bundle_dir / "vpl_meta.json", "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        # Load token embeddings & final RMSNorm in FP32
        self.embed_tokens = np.load(self.bundle_dir / "embed_tokens.npy")
        self.final_norm = np.load(self.bundle_dir / "final_norm.npy")

        # Keep LM head in FP32 for crisp final vocabulary logits
        # (Or unpack lm_head.q4 once at startup to save ~1.5 GB RAM on 7B+ models)
        self.lm_head = self._load_unpacked_lm_head()

        # Initialize compiled Rust VEM Runtime
        self.rust_rt = vpl_core.RustVEMRuntime(
            d_model=self.meta["d_model"],
            n_heads=self.meta["n_heads"],
            n_kv_heads=self.meta["n_kv_heads"],
            d_ff=self.meta["d_ff"],
            max_seq_len=max_seq_len,
            rms_eps=self.meta["rms_eps"],
            rope_theta=self.meta["rope_theta"],
            eps_gate=eps_gate,
            min_gate_layer=min_gate_layer,
            num_threads=num_threads,
        )

        self._load_all_layers()

    def _load_unpacked_lm_head(self) -> np.ndarray:
        """Unpacks lm_head.q4 into contiguous float32 for fast BLAS vocabulary projection."""
        raw = np.fromfile(self.bundle_dir / "lm_head.q4", dtype=np.uint8)
        blocks = raw.reshape(-1, 32)
        scales = blocks[:, 0:2].view(np.uint16).view(np.float16).astype(np.float32)
        qs = blocks[:, 2:18]
        w0 = (qs & 0x0F).astype(np.float32) - 8.0
        w1 = (qs >> 4).astype(np.float32) - 8.0
        unpacked = np.concatenate([w0, w1], axis=1) * scales
        return np.ascontiguousarray(
            unpacked.reshape(self.meta["vocab_size"], self.meta["d_model"])
        )

# poc/vpl_llm_v3/runtime/vpl_rust_engine.py (Part 2 of 3)
    def _load_all_layers(self):
        n_layers = self.meta["n_layers"]
        for l in range(n_layers):
            ldir = self.bundle_dir / f"layer_{l:02d}"

            attn_norm = np.load(ldir / "attn_norm.npy")
            ffn_norm = np.load(ldir / "ffn_norm.npy")

            w_q = (ldir / "w_q.q4").read_bytes()
            w_k = (ldir / "w_k.q4").read_bytes()
            w_v = (ldir / "w_v.q4").read_bytes()
            w_o = (ldir / "w_o.q4").read_bytes()
            w_gate = (ldir / "w_gate.q4").read_bytes()
            w_up = (ldir / "w_up.q4").read_bytes()
            w_down = (ldir / "w_down.q4").read_bytes()

            # Optional affine biases (present in Qwen/DeepSeek; None in Mistral/Olmo)
            b_q = np.load(ldir / "b_q.npy") if (ldir / "b_q.npy").exists() else None
            b_k = np.load(ldir / "b_k.npy") if (ldir / "b_k.npy").exists() else None
            b_v = np.load(ldir / "b_v.npy") if (ldir / "b_v.npy").exists() else None

            self.rust_rt.add_q4_layer(
                attn_norm=attn_norm,
                w_q=w_q,
                w_k=w_k,
                w_v=w_v,
                w_o=w_o,
                ffn_norm=ffn_norm,
                w_gate=w_gate,
                w_up=w_up,
                w_down=w_down,
                b_q=b_q,
                b_k=b_k,
                b_v=b_v,
            )

    def forward_logits(self, token_id: int, pos: int) -> np.ndarray:
        """Runs 1 full VEM state transition in Rust and projects to vocabulary logits."""
        v_in = self.embed_tokens[token_id]
        h_final = self.rust_rt.step(v_in, pos)

        # Final RMSNorm + BLAS vocabulary projection
        inv_rms = 1.0 / np.sqrt(np.mean(h_final * h_final) + self.meta["rms_eps"])
        normed = h_final * inv_rms * self.final_norm
        return self.lm_head @ normed

# poc/vpl_llm_v3/runtime/vpl_rust_engine.py (Part 3 of 3)
    @staticmethod
    def sample_token(logits: np.ndarray, temperature: float = 0.7, top_p: float = 0.9) -> int:
        if temperature <= 1e-5:
            return int(np.argmax(logits))

        scaled = logits / temperature
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)

        # Top-P nucleus filtering
        sorted_idx = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_idx]
        cum_probs = np.cumsum(sorted_probs)
        cutoff = np.searchsorted(cum_probs, top_p) + 1
        top_idx = sorted_idx[:cutoff]
        top_probs = sorted_probs[:cutoff]
        top_probs /= np.sum(top_probs)

        return int(np.random.choice(top_idx, p=top_probs))

    def generate_stream(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_token_ids: set[int] | None = None,
    ):
        """Yields (token_id, tokens_per_sec) one token at a time for Streamlit or CLI."""
        eos_ids = eos_token_ids or {151643, 151645, 2}  # Qwen & Mistral EOS defaults
        pos = 0

        # 1. Prefill prompt tokens into KV-cache
        logits = None
        for tid in prompt_ids:
            logits = self.forward_logits(tid, pos)
            pos += 1

        # 2. Autoregressive generation loop
        gen_start = time.perf_counter()
        for step_idx in range(max_new_tokens):
            next_id = self.sample_token(logits, temperature=temperature, top_p=top_p)
            elapsed = time.perf_counter() - gen_start
            tok_per_sec = (step_idx + 1) / max(elapsed, 1e-6)

            yield next_id, tok_per_sec

            if next_id in eos_ids:
                break

            logits = self.forward_logits(next_id, pos)
            pos += 1


if __name__ == "__main__":
    # Quick standalone benchmark check using your existing Hugging Face tokenizer
    from tokenizers import Tokenizer

    bundle = "./models/qwen2.5-7b-vplq4"
    tok = Tokenizer.from_file("./models/Qwen2.5-7B-Instruct/tokenizer.json")
    engine = VPLRustEngine(bundle, eps_gate=1e-3, num_threads=4)

    prompt = "<|im_start|>user\nExplain Karatsuba multiplication briefly.<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(prompt).ids

    for token_id, tps in engine.generate_stream(ids, max_new_tokens=120):
        print(tok.decode([token_id]), end="", flush=True)
    print(f"\n\n[Final Speed: {tps:.2f} tok/s]")

