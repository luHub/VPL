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

