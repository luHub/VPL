"""
VPL-LLM v3 — Phase 2: FP32 Stateful KV-Cache & Affine-Biased VEM Inference Engine
Location: poc/vpl_llm_v3/runtime/vpl_v3_engine.py

Executes multi-layer decoder transformers (Qwen/Qwen2.5-0.5B-Instruct,
HuggingFaceTB/SmolLM2-360M-Instruct, HuggingFaceTB/SmolLM2-135M-Instruct)
in float32 using VPL sparse affine operators (V_{t+1} = M_full V_t + c_full)
with persistent VPL KV-Cache regions and non-zero projection biases.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Generator, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from poc.vpl_llm_v3.loader.safetensors_to_vpl_v3 import (
    execute_vpl_linear_f32,
    load_checkpoint_to_vpl_v3,
)


def rmsnorm_f32(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm in float32 over the last dimension."""
    x_f = np.asarray(x, dtype=np.float32)
    w_f = np.asarray(weight, dtype=np.float32)
    ms = np.mean(x_f * x_f, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + np.float32(eps))
    return x_f * inv_rms * w_f


def swiglu_f32(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """SwiGLU activation: silu(gate) * up in float32."""
    g = np.asarray(gate, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    # Numerically stable sigmoid
    sig = np.where(g >= 0.0, 1.0 / (1.0 + np.exp(-g)), np.exp(g) / (1.0 + np.exp(g)))
    return (g * sig) * u


def softmax_f32(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax in float32."""
    x_f = np.asarray(x, dtype=np.float32)
    x_max = np.max(x_f, axis=axis, keepdims=True)
    exp_x = np.exp(x_f - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def apply_rope_phasor_f32(
    q: np.ndarray,
    k: np.ndarray,
    positions: np.ndarray,
    rope_theta: float = 10000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply 2D Rotary Position Embedding (RoPE) phasor rotations in float32.
    q: (seq_len, n_heads, d_head)
    k: (seq_len, n_kv_heads, d_head)
    positions: (seq_len,)
    """
    d_head = q.shape[-1]
    half = d_head // 2

    inv_freq = 1.0 / (
        np.float32(rope_theta) ** (np.arange(0, d_head, 2, dtype=np.float32) / np.float32(d_head))
    )
    pos_f = np.asarray(positions, dtype=np.float32)[:, None]  # (seq_len, 1)
    freqs = pos_f * inv_freq[None, :]  # (seq_len, half)
    cos_t = np.cos(freqs)[:, None, :]  # (seq_len, 1, half)
    sin_t = np.sin(freqs)[:, None, :]  # (seq_len, 1, half)

    q1, q2 = q[..., :half], q[..., half:]
    q_rot = np.concatenate([q1 * cos_t - q2 * sin_t, q2 * cos_t + q1 * sin_t], axis=-1)

    k1, k2 = k[..., :half], k[..., half:]
    k_rot = np.concatenate([k1 * cos_t - k2 * sin_t, k2 * cos_t + k1 * sin_t], axis=-1)

    return q_rot.astype(np.float32), k_rot.astype(np.float32)


class VPLKVCacheF32:
    """
    Persistent VPL memory regions storing per-layer Key and Value tensors
    in float32 for O(N) autoregressive token decoding.
    """

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        d_head: int,
        max_len: int = 1024,
    ) -> None:
        self.n_layers = int(n_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.d_head = int(d_head)
        self.max_len = int(max_len)
        self.seq_len = 0

        self.k_regions: List[np.ndarray] = [
            np.zeros((self.max_len, self.n_kv_heads, self.d_head), dtype=np.float32)
            for _ in range(self.n_layers)
        ]
        self.v_regions: List[np.ndarray] = [
            np.zeros((self.max_len, self.n_kv_heads, self.d_head), dtype=np.float32)
            for _ in range(self.n_layers)
        ]

    def reset(self) -> None:
        self.seq_len = 0
        for idx in range(self.n_layers):
            self.k_regions[idx].fill(0.0)
            self.v_regions[idx].fill(0.0)

    def append_and_read(
        self,
        layer_idx: int,
        k_new: np.ndarray,
        v_new: np.ndarray,
        start_pos: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        step_len = k_new.shape[0]
        end_pos = start_pos + step_len
        if end_pos > self.max_len:
            raise ValueError(
                f"VPLKVCacheF32 overflow: end_pos={end_pos} > max_len={self.max_len}"
            )
        self.k_regions[layer_idx][start_pos:end_pos] = k_new
        self.v_regions[layer_idx][start_pos:end_pos] = v_new
        return (
            self.k_regions[layer_idx][:end_pos],
            self.v_regions[layer_idx][:end_pos],
        )

    def memory_bytes(self) -> int:
        return sum(arr.nbytes for arr in self.k_regions) + sum(
            arr.nbytes for arr in self.v_regions
        )


class VPLV3Engine:
    """
    Full multi-layer decoder engine running in VEM float32 with persistent KV-cache
    and non-zero affine bias vector support.
    """

    def __init__(self, bundle: Dict[str, Any], max_cache_len: int = 1024) -> None:
        self.bundle = bundle
        self.spec = bundle["spec"]
        self.tok_emb = np.asarray(bundle["tok_emb"], dtype=np.float32)
        self.norm_final = np.asarray(bundle["norm_final"], dtype=np.float32)
        self.lm_head = bundle["lm_head"]
        self.layers = bundle["layers"]

        self.n_layers = int(self.spec["n_layers"])
        self.d_model = int(self.spec["d_model"])
        self.n_heads = int(self.spec["n_heads"])
        self.n_kv_heads = int(self.spec["n_kv_heads"])
        self.d_head = int(self.spec["d_head"])
        self.rope_theta = float(self.spec.get("rope_theta", 10000.0))
        self.rms_eps = float(self.spec.get("rms_norm_eps", 1e-6))
        self.n_rep = self.n_heads // self.n_kv_heads

        self.kv_cache = VPLKVCacheF32(
            n_layers=self.n_layers,
            n_kv_heads=self.n_kv_heads,
            d_head=self.d_head,
            max_len=max_cache_len,
        )

    def reset_cache(self) -> None:
        self.kv_cache.reset()

    def forward_step(
        self,
        token_ids: Sequence[int],
        use_cache: bool = True,
    ) -> np.ndarray:
        """
        Run a forward pass over `token_ids` (prefill or single-token decode).
        Returns logits of shape (seq_len, vocab_size) in float32.
        """
        ids = np.asarray(token_ids, dtype=np.int64)
        seq_len = ids.shape[0]
        start_pos = self.kv_cache.seq_len if use_cache else 0
        positions = np.arange(start_pos, start_pos + seq_len, dtype=np.int64)

        h = self.tok_emb[ids]  # (seq_len, d_model)
        scale = np.float32(1.0 / np.sqrt(float(self.d_head)))

        for idx, layer in enumerate(self.layers):
            # 1. Pre-Attention RMSNorm
            h_norm = rmsnorm_f32(h, layer["norm_attn"], eps=self.rms_eps)

            # 2. VPL Affine Q, K, V Projections (W @ x + b via M_full & c_full)
            q_flat = execute_vpl_linear_f32(layer["q_proj"], h_norm)
            k_flat = execute_vpl_linear_f32(layer["k_proj"], h_norm)
            v_flat = execute_vpl_linear_f32(layer["v_proj"], h_norm)

            q = q_flat.reshape(seq_len, self.n_heads, self.d_head)
            k = k_flat.reshape(seq_len, self.n_kv_heads, self.d_head)
            v = v_flat.reshape(seq_len, self.n_kv_heads, self.d_head)

            # 3. 2D RoPE Phasor Rotation
            q, k = apply_rope_phasor_f32(q, k, positions, rope_theta=self.rope_theta)

            # 4. Persistent VPL KV-Cache Update
            if use_cache:
                k_full, v_full = self.kv_cache.append_and_read(idx, k, v, start_pos)
            else:
                k_full, v_full = k, v

            total_len = k_full.shape[0]

            # 5. Grouped-Query Attention (repeat KV heads across query groups)
            if self.n_rep > 1:
                k_exp = np.repeat(k_full, self.n_rep, axis=1)  # (total_len, n_heads, d_head)
                v_exp = np.repeat(v_full, self.n_rep, axis=1)
            else:
                k_exp, v_exp = k_full, v_full

            # (n_heads, seq_len, d_head) @ (n_heads, d_head, total_len) -> (n_heads, seq_len, total_len)
            q_t = np.transpose(q, (1, 0, 2))
            k_t = np.transpose(k_exp, (1, 2, 0))
            v_t = np.transpose(v_exp, (1, 0, 2))

            scores = np.matmul(q_t, k_t) * scale

            # Causal mask for multi-token prefill
            if seq_len > 1:
                q_pos = positions[:, None]
                k_pos = np.arange(total_len, dtype=np.int64)[None, :]
                mask = np.where(k_pos > q_pos, np.float32(-1e9), np.float32(0.0))
                scores = scores + mask[None, :, :]

            attn_weights = softmax_f32(scores, axis=-1)
            ctx_t = np.matmul(attn_weights, v_t)  # (n_heads, seq_len, d_head)
            ctx = np.transpose(ctx_t, (1, 0, 2)).reshape(seq_len, self.d_model)

            # 6. Output Projection + Residual
            h = h + execute_vpl_linear_f32(layer["o_proj"], ctx)

            # 7. Pre-FFN RMSNorm + SwiGLU MLP + Residual
            h_ffn = rmsnorm_f32(h, layer["norm_ffn"], eps=self.rms_eps)
            gate = execute_vpl_linear_f32(layer["gate_proj"], h_ffn)
            up = execute_vpl_linear_f32(layer["up_proj"], h_ffn)
            act = swiglu_f32(gate, up)
            h = h + execute_vpl_linear_f32(layer["down_proj"], act)

        if use_cache:
            self.kv_cache.seq_len = start_pos + seq_len

        # 8. Final RMSNorm & LM-Head Projection
        h_out = rmsnorm_f32(h, self.norm_final, eps=self.rms_eps)
        logits = execute_vpl_linear_f32(self.lm_head, h_out)
        return logits

    def stream_generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        eos_token_ids: Optional[Set[int]] = None,
        seed: int = 42,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Prefill `prompt_ids` into VPL KV-cache and stream generated tokens step-by-step.
        """
        stop_ids = eos_token_ids or set()
        rng = np.random.default_rng(seed)

        t_prefill_start = time.perf_counter()
        logits = self.forward_step(prompt_ids, use_cache=True)
        prefill_ms = (time.perf_counter() - t_prefill_start) * 1000.0
        next_logits = logits[-1]

        for step in range(max_new_tokens):
            t_step_start = time.perf_counter()
            if temperature <= 1e-6:
                next_id = int(np.argmax(next_logits))
            else:
                scaled = next_logits / np.float32(temperature)
                probs = softmax_f32(scaled, axis=-1)
                next_id = int(rng.choice(len(probs), p=probs.astype(np.float64)))

            step_ms = (time.perf_counter() - t_step_start) * 1000.0
            yield {
                "step": step,
                "token_id": next_id,
                "prefill_ms": prefill_ms if step == 0 else 0.0,
                "step_ms": step_ms,
                "kv_seq_len": self.kv_cache.seq_len,
            }

            if next_id in stop_ids:
                break

            t_dec_start = time.perf_counter()
            logits = self.forward_step([next_id], use_cache=True)
            next_logits = logits[-1]
            # Attribute forward pass latency to next step timing
            prefill_ms = 0.0
            _ = time.perf_counter() - t_dec_start


def _count_active_bias_projections(bundle: Dict[str, Any]) -> int:
    """Safely count projections with non-zero affine bias vectors even if spec lacks the key."""
    spec = bundle.get("spec", {})
    if "active_bias_projections" in spec:
        return int(spec["active_bias_projections"])
    count = 0
    for layer in bundle.get("layers", []):
        for key in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            op = layer.get(key)
            if isinstance(op, dict) and op.get("has_bias", False):
                count += 1
    return count


def main() -> None:
    from tokenizers import Tokenizer

    repo_id = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Compiling {repo_id} (all 24 layers, FP32 + Affine Biases) into VPL sparse operators...")
    t0 = time.perf_counter()
    bundle = load_checkpoint_to_vpl_v3(repo_id)
    compile_s = time.perf_counter() - t0

    spec = bundle["spec"]
    active_biases = _count_active_bias_projections(bundle)
    print(
        f"Compiled {spec['n_layers']} layers in {compile_s:.2f}s | "
        f"d_model={spec['d_model']} | active_bias_projections={active_biases}"
    )

    tokenizer = Tokenizer.from_file(bundle["tokenizer_path"])
    engine = VPLV3Engine(bundle, max_cache_len=512)

    prompt_text = (
        "<|im_start|>system\nYou are a concise electronics assistant.<|im_end|>\n"
        "<|im_start|>user\nExplain Kirchhoff's Current Law in one clear sentence.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    prompt_ids = tokenizer.encode(prompt_text).ids

    eos_ids: Set[int] = set()
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.token_to_id(tok_str)
        if tid is not None:
            eos_ids.add(int(tid))

    print(f"\nPrompt ({len(prompt_ids)} tokens): Explain Kirchhoff's Current Law in one clear sentence.")
    print("VEM Output: ", end="", flush=True)

    generated: List[int] = []
    t_gen_start = time.perf_counter()
    for out in engine.stream_generate(prompt_ids, max_new_tokens=64, temperature=0.0, eos_token_ids=eos_ids):
        tid = out["token_id"]
        if tid in eos_ids:
            break
        generated.append(tid)
        print(tokenizer.decode([tid]), end="", flush=True)

    total_s = time.perf_counter() - t_gen_start
    tok_s = len(generated) / max(total_s, 1e-6)
    print(f"\n\n[V3 Telemetry] Generated {len(generated)} tokens in {total_s:.2f}s ({tok_s:.2f} tok/s)")


if __name__ == "__main__":
    main()
