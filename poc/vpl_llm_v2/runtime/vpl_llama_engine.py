"""
VPL-LLM v2 — Phase 2 & 3: Stateful VPL KV-Cache & Full Llama/SmolLM2 Autoregressive Engine
Location: poc/vpl_llm_v2/runtime/vpl_llama_engine.py

Executes multi-layer Llama-architecture checkpoints (SmolLM2-135M-Instruct / TinyStories-15M)
inside VEM using persistent VPL KV-cache regions (REGION k_cache, REGION v_cache),
2D RoPE phasor rotations, Grouped-Query Attention (GQA), RMSNorm, and SwiGLU.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np

from poc.vpl_llm_v2.loader.safetensors_to_vpl import (
    execute_vpl_linear,
    load_llama_checkpoint_to_vpl,
)


def apply_rope_phasor(x: np.ndarray, positions: np.ndarray, theta: float = 10000.0) -> np.ndarray:
    """
    Rotary Position Embedding (RoPE) expressed as 2D phasor rotations.
    x shape: (seq_len, n_heads, d_head)
    """
    seq_len, n_heads, d_head = x.shape
    half = d_head // 2
    freq_seq = np.arange(0, half, dtype=np.float64) / half
    inv_freq = 1.0 / (theta ** freq_seq)
    angles = positions[:, None] * inv_freq[None, :]  # (seq_len, half)
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]

    x1 = x[..., :half]
    x2 = x[..., half:]
    rot1 = x1 * cos - x2 * sin
    rot2 = x1 * sin + x2 * cos
    return np.concatenate([rot1, rot2], axis=-1)


def vpl_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """RMSNorm preserving VPL diagonal energy normalization semantics."""
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def vpl_softmax_1d(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable 1D softmax."""
    scaled = logits / max(temperature, 1e-8)
    shifted = scaled - np.max(scaled)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x)


@dataclass
class VPLKVCache:
    """
    Persistent VPL memory regions for Key and Value tensors across all transformer layers:
        REGION k_cache[n_layers, max_seq_len, n_kv_heads, d_head]
        REGION v_cache[n_layers, max_seq_len, n_kv_heads, d_head]
    """
    n_layers: int
    max_seq_len: int
    n_kv_heads: int
    d_head: int
    seq_len: int = 0
    k_region: np.ndarray = field(init=False)
    v_region: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        shape = (self.n_layers, self.max_seq_len, self.n_kv_heads, self.d_head)
        self.k_region = np.zeros(shape, dtype=np.float64)
        self.v_region = np.zeros(shape, dtype=np.float64)

    def reset(self) -> None:
        self.seq_len = 0
        self.k_region.fill(0.0)
        self.v_region.fill(0.0)

    def append_and_read(
        self, layer_idx: int, k_new: np.ndarray, v_new: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Write new token K/V vectors into the persistent VPL cache region and
        return the full causal prefix [0 : end_pos].
        """
        new_tokens = k_new.shape[0]
        start = self.seq_len
        end = start + new_tokens
        if end > self.max_seq_len:
            raise ValueError(f"KV-Cache capacity exceeded: {end} > {self.max_seq_len}")

        self.k_region[layer_idx, start:end] = k_new
        self.v_region[layer_idx, start:end] = v_new
        return self.k_region[layer_idx, :end], self.v_region[layer_idx, :end]

    def advance(self, n_tokens: int) -> None:
        self.seq_len += n_tokens


class VPLLlamaEngine:
    """
    Full Llama / SmolLM2 inference engine executing every linear projection through
    VPL sparse affine state transitions (V_{t+1} = M_full V_t + c_full).
    """

    def __init__(self, bundle: Dict[str, Any], max_cache_len: int = 1024):
        self.spec = bundle["spec"]
        self.tokenizer_path = bundle["tokenizer_path"]
        self.tok_emb = bundle["tok_emb"]
        self.norm_final = bundle["norm_final"]
        self.lm_head = bundle["lm_head"]
        self.layers = bundle["layers"]

        self.max_cache_len = min(max_cache_len, self.spec["context_length"])
        self.kv_cache = VPLKVCache(
            n_layers=self.spec["n_layers"],
            max_seq_len=self.max_cache_len,
            n_kv_heads=self.spec["n_kv_heads"],
            d_head=self.spec["d_head"],
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
        max_layers: Optional[int] = None,
        max_cache_len: int = 1024,
    ) -> "VPLLlamaEngine":
        bundle = load_llama_checkpoint_to_vpl(repo_id=repo_id, max_layers=max_layers)
        return cls(bundle, max_cache_len=max_cache_len)

    def reset_cache(self) -> None:
        self.kv_cache.reset()

    def _forward_layer_cached(
        self, hidden_states: np.ndarray, layer_ops: Dict[str, Any], start_pos: int
    ) -> np.ndarray:
        """
        Execute a single decoder layer for `new_len` tokens starting at `start_pos`.
        Uses persistent VPL KV-cache regions for O(N) incremental decoding.
        """
        new_len, d_model = hidden_states.shape
        n_heads = self.spec["n_heads"]
        n_kv_heads = self.spec["n_kv_heads"]
        d_head = self.spec["d_head"]
        n_rep = n_heads // n_kv_heads
        layer_idx = layer_ops["layer_idx"]

        # 1. Pre-Attention RMSNorm
        normed = vpl_rmsnorm(hidden_states, layer_ops["norm_attn"], eps=self.spec["rms_norm_eps"])

        # 2. VPL Sparse Affine Q, K, V Projections
        q = execute_vpl_linear(layer_ops["q_proj"], normed).reshape(new_len, n_heads, d_head)
        k_new = execute_vpl_linear(layer_ops["k_proj"], normed).reshape(new_len, n_kv_heads, d_head)
        v_new = execute_vpl_linear(layer_ops["v_proj"], normed).reshape(new_len, n_kv_heads, d_head)

        # 3. RoPE Phasor Rotations at exact sequence positions
        positions = np.arange(start_pos, start_pos + new_len, dtype=np.float64)
        q = apply_rope_phasor(q, positions, theta=self.spec["rope_theta"])
        k_new = apply_rope_phasor(k_new, positions, theta=self.spec["rope_theta"])

        # 4. Update & Read Persistent VPL KV-Cache Region
        k_full, v_full = self.kv_cache.append_and_read(layer_idx, k_new, v_new)
        total_len = k_full.shape[0]

        if n_rep > 1:
            k_full = np.repeat(k_full, n_rep, axis=1)
            v_full = np.repeat(v_full, n_rep, axis=1)

        # Transpose to (n_heads, seq, d_head)
        q_h = np.transpose(q, (1, 0, 2))          # (n_heads, new_len, d_head)
        k_h = np.transpose(k_full, (1, 0, 2))     # (n_heads, total_len, d_head)
        v_h = np.transpose(v_full, (1, 0, 2))     # (n_heads, total_len, d_head)

        scores = np.matmul(q_h, np.transpose(k_h, (0, 2, 1))) / np.sqrt(d_head)

        # Causal mask for prefill (new_len > 1) or single-token decode (new_len == 1)
        q_pos = np.arange(start_pos, start_pos + new_len)[:, None]
        k_pos = np.arange(0, total_len)[None, :]
        causal_mask = k_pos > q_pos  # (new_len, total_len)

        scores = np.where(causal_mask[None, :, :], -1e30, scores)
        shifted = scores - np.max(scores, axis=-1, keepdims=True)
        exp_s = np.where(causal_mask[None, :, :], 0.0, np.exp(shifted))
        probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

        attn_out = np.matmul(probs, v_h)  # (n_heads, new_len, d_head)
        attn_concat = np.transpose(attn_out, (1, 0, 2)).reshape(new_len, d_model)

        # 5. Output Projection + Residual
        h = hidden_states + execute_vpl_linear(layer_ops["o_proj"], attn_concat)

        # 6. Pre-FFN RMSNorm + SwiGLU MLP + Residual
        ffn_in = vpl_rmsnorm(h, layer_ops["norm_ffn"], eps=self.spec["rms_norm_eps"])
        gate = execute_vpl_linear(layer_ops["gate_proj"], ffn_in)
        up = execute_vpl_linear(layer_ops["up_proj"], ffn_in)
        swiglu = (gate / (1.0 + np.exp(-gate))) * up
        out = h + execute_vpl_linear(layer_ops["down_proj"], swiglu)
        return out

    def forward_step(self, token_ids: List[int]) -> np.ndarray:
        """
        Run prefill (len(token_ids) > 1) or incremental 1-token decode (len(token_ids) == 1)
        through all VPL layers and return the next-token logits (vocab_size,).
        """
        ids = np.asarray(token_ids, dtype=np.int64)
        new_len = ids.shape[0]
        start_pos = self.kv_cache.seq_len

        h = self.tok_emb[ids]  # (new_len, d_model)
        for layer_ops in self.layers:
            h = self._forward_layer_cached(h, layer_ops, start_pos=start_pos)

        self.kv_cache.advance(new_len)

        # Project only the final token hidden state through final RMSNorm + VPL LM Head
        last_h = vpl_rmsnorm(h[-1], self.norm_final, eps=self.spec["rms_norm_eps"])
        logits = execute_vpl_linear(self.lm_head, last_h)
        return logits

    def stream_generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.9,
        eos_token_ids: Optional[List[int]] = None,
        seed: int = 42,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Autoregressively yield generated tokens one by one using the persistent VPL KV-cache.
        """
        self.reset_cache()
        rng = np.random.default_rng(seed)
        eos_set = set(eos_token_ids or [])

        # 1. Prefill prompt
        t0 = time.perf_counter()
        logits = self.forward_step(prompt_ids)
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        for step in range(max_new_tokens):
            t_step = time.perf_counter()
            if temperature <= 1e-5:
                next_id = int(np.argmax(logits))
            else:
                probs = vpl_softmax_1d(logits, temperature=temperature)
                sorted_idx = np.argsort(probs)[::-1]
                sorted_probs = probs[sorted_idx]
                cum_probs = np.cumsum(sorted_probs)
                cutoff = int(np.searchsorted(cum_probs, top_p)) + 1
                top_idx = sorted_idx[:cutoff]
                top_probs = probs[top_idx] / np.sum(probs[top_idx])
                next_id = int(rng.choice(top_idx, p=top_probs))

            step_ms = (time.perf_counter() - t_step) * 1000.0 + (prefill_ms if step == 0 else 0.0)
            yield {
                "step": step,
                "token_id": next_id,
                "cache_len": self.kv_cache.seq_len,
                "latency_ms": step_ms,
                "is_prefill_step": (step == 0),
            }

            if next_id in eos_set:
                break

            # 2. Incremental 1-token decode step
            logits = self.forward_step([next_id])


if __name__ == "__main__":
    from tokenizers import Tokenizer

    print("Compiling SmolLM2-135M-Instruct (all 30 layers) into VPL sparse operators...")
    t_load = time.perf_counter()
    engine = VPLLlamaEngine.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", max_cache_len=256)
    tok = Tokenizer.from_file(engine.tokenizer_path)
    print(f"Compiled 30 layers in {time.perf_counter() - t_load:.2f}s.")

    prompt = "<|im_start|>user\nExplain Ohm's Law in one clear sentence.<|im_end|>\n<|im_start|>assistant\n"
    prompt_ids = tok.encode(prompt).ids
    eos_ids = [tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")]
    eos_ids = [i for i in eos_ids if i is not None]

    print(f"\nPrompt ({len(prompt_ids)} tokens): Explain Ohm's Law in one clear sentence.\nVEM Output: ", end="", flush=True)
    generated_ids = []
    for event in engine.stream_generate(prompt_ids, max_new_tokens=48, temperature=0.0, eos_token_ids=eos_ids):
        tid = event["token_id"]
        if tid in eos_ids:
            break
        generated_ids.append(tid)
        print(tok.decode(generated_ids)[len(tok.decode(generated_ids[:-1])):], end="", flush=True)
    print("\n")
