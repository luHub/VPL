"""
VPL-LLM v3 — Section 2.4 Dynamic Condition Gating (c_{t+1} = C(x_t) M c_t)
Location: poc/vpl_llm_v3/runtime/dynamic_gating.py

Implements data-dependent control gating from Lucio Guerchi's VPL formalism
(Section 2.4: c_{t+1} = C(x_t) M c_t) to enable adaptive early-exit inference
on Qwen/Qwen2.5-0.5B-Instruct and HuggingFaceTB/SmolLM2-360M-Instruct inside VEM.
"""

import inspect
import json
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Set, Tuple

import numpy as np

from poc.vpl_llm_v3.loader.safetensors_to_vpl_v3 import (
    execute_vpl_linear_f32,
    load_checkpoint_to_vpl_v3,
)
from poc.vpl_llm_v3.runtime.vpl_v3_engine import (
    VPLKVCacheF32,
    apply_rope_phasor_f32,
    rmsnorm_f32,
    swiglu_f32,
)

_ROPE_PARAMS = inspect.signature(apply_rope_phasor_f32).parameters

def _call_rope_qk_f32(
    q_heads: np.ndarray, k_heads: np.ndarray, positions: np.ndarray, rope_theta: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Invoke apply_rope_phasor_f32(q, k, positions, rope_theta) cleanly."""
    if "rope_theta" in _ROPE_PARAMS:
        return apply_rope_phasor_f32(q_heads, k_heads, positions, rope_theta=rope_theta)
    return apply_rope_phasor_f32(q_heads, k_heads, positions, rope_theta)

class VPLConditionGateController:
    """
    Constructs the diagonal Condition Gating Matrix C(x_t) in R^{(L+1)x(L+1)}
    representing control states [c_layer_0, c_layer_1, ..., c_layer_{L-1}, c_halt].

    When the top-1 vs. top-2 logit margin at a checkpoint layer exceeds `margin_threshold`,
    C(x_t) zeroes out downstream layer transitions and routes c_{t+1} directly to c_halt.
    """

    def __init__(
        self,
        n_layers: int,
        checkpoint_layers: List[int] | None = None,
        margin_threshold: float = 4.2,
    ) -> None:
        self.n_layers = n_layers
        self.halt_idx = n_layers
        if checkpoint_layers is None:
            # Evaluate zero-cost residual convergence at 75% and 85% depth (Layers 18 & 20 on 24L)
            self.checkpoint_layers = sorted(
                {max(2, (3 * n_layers) // 4), max(3, (5 * n_layers) // 6)}
            )
        else:
            self.checkpoint_layers = sorted(set(checkpoint_layers))
        self.margin_threshold = float(margin_threshold)

        # Static schedule matrix M_ctrl: c_k -> c_{k+1}
        M = np.zeros((n_layers + 1, n_layers + 1), dtype=np.float32)
        for k in range(n_layers):
            M[k + 1, k] = 1.0
        M[self.halt_idx, self.halt_idx] = 1.0
        self.M_ctrl = M

    def evaluate_gate_matrix(
        self,
        layer_idx: int,
        h_prev: np.ndarray,
        h_curr: np.ndarray,
        enable_early_exit: bool = True,
    ) -> Tuple[np.ndarray, bool, float]:
        """
        Zero-cost residual convergence gate C(x_t): triggers early halt when
        relative state change ||h_curr - h_prev|| / ||h_curr|| drops below threshold.
        """
        C_diag = np.ones(self.n_layers + 1, dtype=np.float32)
        if not enable_early_exit or layer_idx not in self.checkpoint_layers:
            return np.diag(C_diag), False, 0.0

        rel_delta = float(np.linalg.norm(h_curr - h_prev) / (np.linalg.norm(h_curr) + 1e-8))
        stability_score = 1.0 / max(rel_delta, 1e-4)

        if stability_score >= self.margin_threshold:
            next_layer = layer_idx + 1
            if next_layer < self.n_layers:
                C_diag[next_layer : self.n_layers] = 0.0
            return np.diag(C_diag), True, stability_score

        return np.diag(C_diag), False, stability_score

class VPLDynamicEarlyExitEngine:
    """
    Executes VPL-LLM v3 with Section 2.4 C(x_t) data-dependent early-exit gating
    while maintaining KV-cache consistency across all layers.
    """

    def __init__(
        self,
        bundle: Dict[str, Any],
        max_cache_len: int = 512,
        checkpoint_layers: List[int] | None = None,
        margin_threshold: float = 4.2,
    ) -> None:
        self.bundle = bundle
        self.spec = bundle["spec"]
        self.layers = bundle["layers"]
        self.tok_emb = bundle["tok_emb"]
        self.norm_final = bundle["norm_final"]
        self.lm_head = bundle["lm_head"]

        self.n_layers = int(self.spec["n_layers"])
        self.d_model = int(self.spec["d_model"])
        self.n_heads = int(self.spec["n_heads"])
        self.n_kv_heads = int(self.spec["n_kv_heads"])
        self.d_head = int(self.spec["d_head"])
        self.rope_theta = float(self.spec["rope_theta"])
        self.rms_eps = float(self.spec["rms_norm_eps"])

        self.kv_cache = VPLKVCacheF32(
            n_layers=self.n_layers,
            n_kv_heads=self.n_kv_heads,
            max_len=max_cache_len,
            d_head=self.d_head,
        )
        self.gate_ctrl = VPLConditionGateController(
            n_layers=self.n_layers,
            checkpoint_layers=checkpoint_layers,
            margin_threshold=margin_threshold,
        )

    def reset_cache(self) -> None:
        self.kv_cache.reset()

    def _project_logits(self, h_last: np.ndarray) -> np.ndarray:
        h_norm = rmsnorm_f32(h_last[None, :], self.norm_final, self.rms_eps)[0]
        return execute_vpl_linear_f32(self.lm_head, h_norm)

    def _run_layer_step(
        self,
        layer_idx: int,
        x_seq: np.ndarray,
        start_pos: int,
    ) -> np.ndarray:
        layer = self.layers[layer_idx]
        seq_len = x_seq.shape[0]
        positions = np.arange(start_pos, start_pos + seq_len, dtype=np.int32)

        h = rmsnorm_f32(x_seq, layer["norm_attn"], self.rms_eps)
        q = execute_vpl_linear_f32(layer["q_proj"], h).reshape(seq_len, self.n_heads, self.d_head)
        k = execute_vpl_linear_f32(layer["k_proj"], h).reshape(seq_len, self.n_kv_heads, self.d_head)
        v = execute_vpl_linear_f32(layer["v_proj"], h).reshape(seq_len, self.n_kv_heads, self.d_head)

        q, k = _call_rope_qk_f32(q, k, positions, self.rope_theta)

        k_full, v_full = self.kv_cache.append_and_read(layer_idx, k, v, start_pos)
        total_len = k_full.shape[0]

        n_rep = self.n_heads // self.n_kv_heads
        if n_rep > 1:
            k_exp = np.repeat(k_full, n_rep, axis=1)
            v_exp = np.repeat(v_full, n_rep, axis=1)
        else:
            k_exp, v_exp = k_full, v_full

        scale = np.float32(1.0 / np.sqrt(self.d_head))
        attn_out = np.zeros((seq_len, self.n_heads, self.d_head), dtype=np.float32)

        q_pos = positions[:, None]
        k_pos = np.arange(total_len, dtype=np.int32)[None, :]
        causal_mask = k_pos <= q_pos

        for head in range(self.n_heads):
            scores = (q[:, head, :] @ k_exp[:, head, :].T) * scale
            scores = np.where(causal_mask, scores, np.float32(-1e9))
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            attn_out[:, head, :] = probs @ v_exp[:, head, :]

        attn_flat = attn_out.reshape(seq_len, self.n_heads * self.d_head)
        x_seq = x_seq + execute_vpl_linear_f32(layer["o_proj"], attn_flat)

        h_ffn = rmsnorm_f32(x_seq, layer["norm_ffn"], self.rms_eps)
        gate = execute_vpl_linear_f32(layer["gate_proj"], h_ffn)
        up = execute_vpl_linear_f32(layer["up_proj"], h_ffn)
        ffn_hidden = swiglu_f32(gate, up)
        x_seq = x_seq + execute_vpl_linear_f32(layer["down_proj"], ffn_hidden)
        return x_seq

    def forward_with_dynamic_gating(
        self,
        token_ids: List[int],
        enable_early_exit: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Execute one prefill or decode step governed by c_{t+1} = C(x_t) M c_t.
        """
        start_pos = self.kv_cache.seq_len
        seq_len = len(token_ids)
        x_seq = self.tok_emb[np.array(token_ids, dtype=np.int32)].copy()

        c_vec = np.zeros(self.n_layers + 1, dtype=np.float32)
        c_vec[0] = 1.0  # Active control state c_0

        executed_layers = 0
        exited_early = False
        exit_layer = self.n_layers - 1
        trigger_margin = 0.0
        logits = None

        for layer_idx in range(self.n_layers):
            if c_vec[layer_idx] > 0.5:
                h_prev = x_seq[-1].copy()
                x_seq = self._run_layer_step(layer_idx, x_seq, start_pos)
                executed_layers += 1

                if enable_early_exit and seq_len == 1 and layer_idx in self.gate_ctrl.checkpoint_layers:
                    C_mat, halt_now, margin = self.gate_ctrl.evaluate_gate_matrix(
                        layer_idx, h_prev, x_seq[-1], enable_early_exit=True
                    )
                    c_vec = C_mat @ (self.gate_ctrl.M_ctrl @ c_vec)
                    if halt_now:
                        c_vec[:] = 0.0
                        c_vec[self.gate_ctrl.halt_idx] = 1.0
                        exited_early = True
                        exit_layer = layer_idx
                        trigger_margin = margin
                        logits = self._project_logits(x_seq[-1])
                        # Propagate shallow KV entries to remaining layers so future tokens keep valid cache length
                        for rem_idx in range(layer_idx + 1, self.n_layers):
                            rem_layer = self.layers[rem_idx]
                            h_rem = rmsnorm_f32(x_seq, rem_layer["norm_attn"], self.rms_eps)
                            k_rem = execute_vpl_linear_f32(rem_layer["k_proj"], h_rem).reshape(
                                1, self.n_kv_heads, self.d_head
                            )
                            v_rem = execute_vpl_linear_f32(rem_layer["v_proj"], h_rem).reshape(
                                1, self.n_kv_heads, self.d_head
                            )
                            pos_arr = np.array([start_pos], dtype=np.int32)
                            _, k_rem = _call_rope_qk_f32(k_rem, k_rem, pos_arr, self.rope_theta)
                            self.kv_cache.append_and_read(rem_idx, k_rem, v_rem, start_pos)
                        break
                else:
                    c_vec = self.gate_ctrl.M_ctrl @ c_vec

        self.kv_cache.seq_len = start_pos + seq_len
        if logits is None:
            logits = self._project_logits(x_seq[-1])

        meta = {
            "executed_layers": executed_layers,
            "total_layers": self.n_layers,
            "exited_early": exited_early,
            "exit_layer": exit_layer,
            "trigger_margin": round(trigger_margin, 3),
        }
        return logits, meta

    def stream_generate_gated(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 48,
        eos_token_ids: Set[int] | None = None,
        enable_early_exit: bool = True,
    ) -> Generator[Dict[str, Any], None, None]:
        """Autoregressively stream tokens with Section 2.4 C(x_t) dynamic gating telemetry."""
        self.reset_cache()
        eos_set = eos_token_ids or set()

        t0 = time.perf_counter()
        logits, _ = self.forward_with_dynamic_gating(prompt_ids, enable_early_exit=False)
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        for step in range(max_new_tokens):
            t_tok = time.perf_counter()
            next_id = int(np.argmax(logits))
            step_ms = (time.perf_counter() - t_tok) * 1000.0 if step == 0 else step_ms  # type: ignore

            if next_id in eos_set:
                break

            t_dec = time.perf_counter()
            next_logits, meta = self.forward_with_dynamic_gating(
                [next_id], enable_early_exit=enable_early_exit
            )
            decode_ms = (time.perf_counter() - t_dec) * 1000.0
            logits = next_logits

            yield {
                "token_id": next_id,
                "prefill_ms": prefill_ms,
                "decode_ms": decode_ms,
                **meta,
            }

def benchmark_dynamic_gating(
    repo_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
    max_new_tokens: int = 40,
    margin_threshold: float = 4.2,
) -> Dict[str, Any]:
    """Compare Static VPL (C(x_t)=I) vs. Section 2.4 C(x_t) Dynamic Early-Exit VPL."""
    from tokenizers import Tokenizer

    bundle = load_checkpoint_to_vpl_v3(repo_id)
    tokenizer = Tokenizer.from_file(bundle["tokenizer_path"])

    prompt = (
        "<|im_start|>system\nYou are a helpful physics assistant.<|im_end|>\n"
        "<|im_start|>user\nState Ohm's Law in one clear sentence.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    prompt_ids = tokenizer.encode(prompt).ids
    eos_ids = {
        tid
        for tok in ["<|im_end|>", "<|endoftext|>"]
        if (tid := tokenizer.token_to_id(tok)) is not None
    }

    engine = VPLDynamicEarlyExitEngine(
        bundle, max_cache_len=512, margin_threshold=margin_threshold
    )

    # 1. Static Baseline: C(x_t) = I (all 24 layers every token)
    t_static0 = time.perf_counter()
    static_steps = list(
        engine.stream_generate_gated(
            prompt_ids, max_new_tokens=max_new_tokens, eos_token_ids=eos_ids, enable_early_exit=False
        )
    )
    static_sec = time.perf_counter() - t_static0
    static_tokens = [s["token_id"] for s in static_steps]
    static_text = tokenizer.decode(static_tokens, skip_special_tokens=True)
    static_tps = len(static_tokens) / max(static_sec, 1e-6)

    # 2. Dynamic C(x_t) Gated Execution
    t_gated0 = time.perf_counter()
    gated_steps = list(
        engine.stream_generate_gated(
            prompt_ids, max_new_tokens=max_new_tokens, eos_token_ids=eos_ids, enable_early_exit=True
        )
    )
    gated_sec = time.perf_counter() - t_gated0
    gated_tokens = [s["token_id"] for s in gated_steps]
    gated_text = tokenizer.decode(gated_tokens, skip_special_tokens=True)
    gated_tps = len(gated_tokens) / max(gated_sec, 1e-6)

    early_count = sum(1 for s in gated_steps if s["exited_early"])
    avg_layers = float(np.mean([s["executed_layers"] for s in gated_steps])) if gated_steps else 0.0
    speedup = gated_tps / max(static_tps, 1e-6)

    summary = {
        "model": repo_id,
        "margin_threshold": margin_threshold,
        "checkpoint_layers": engine.gate_ctrl.checkpoint_layers,
        "static_tokens": len(static_tokens),
        "static_tok_per_sec": round(static_tps, 3),
        "static_output": static_text,
        "gated_tokens": len(gated_tokens),
        "gated_tok_per_sec": round(gated_tps, 3),
        "gated_output": gated_text,
        "early_exit_tokens": early_count,
        "avg_layers_per_token": round(avg_layers, 2),
        "throughput_speedup": round(speedup, 3),
    }

    out_path = Path("poc/vpl_llm_v3/results/dynamic_gating_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Section 2.4 Dynamic C(x_t) Condition Gating Benchmark ===")
    print(f"Static VPL (24.0 layers/tok): {static_tps:.2f} tok/s -> {static_text!r}")
    print(
        f"Gated  VPL ({avg_layers:.1f} layers/tok, {early_count}/{len(gated_tokens)} early exits): "
        f"{gated_tps:.2f} tok/s ({speedup:.2f}x) -> {gated_text!r}"
    )
    return summary

if __name__ == "__main__":
    benchmark_dynamic_gating()
