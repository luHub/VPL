"""
VPL-LLM v3 — Live VEM State & Matrix Action Tracer
Location: poc/vpl_llm_v3/runtime/execution_tracer.py

Captures layer-by-layer state evolution V_t = [c_t; x_t], control gating transitions
c_{t+1} = C(x_t) M c_t, and per-projection 16x16 hardware tile energy maps for a prompt.
"""

from typing import Any, Dict, List
import numpy as np

from poc.vpl_llm_v3.loader.safetensors_to_vpl_v3 import execute_vpl_linear_f32
from poc.vpl_llm_v3.runtime.dynamic_gating import VPLDynamicEarlyExitEngine, _call_rope_qk_f32
from poc.vpl_llm_v3.runtime.vpl_v3_engine import rmsnorm_f32, swiglu_f32

def trace_prompt_execution_map(
    engine: VPLDynamicEarlyExitEngine,
    prompt_ids: List[int],
    enable_early_exit: bool = False,
) -> Dict[str, Any]:
    """
    Run a single forward trace of `prompt_ids` through VEM and record the state vector V_t,
    control state c_t, residual hidden state x_t, and 16x16 tile energy map at every layer.
    """
    engine.reset_cache()
    seq_len = len(prompt_ids)
    x_seq = engine.tok_emb[np.array(prompt_ids, dtype=np.int32)].copy()
    positions = np.arange(0, seq_len, dtype=np.int32)

    n_layers = engine.n_layers
    c_vec = np.zeros(n_layers + 1, dtype=np.float32)
    c_vec[0] = 1.0

    steps: List[Dict[str, Any]] = []
    steps.append(
        {
            "step_idx": 0,
            "stage": "Token Embedding (c_0)",
            "layer_idx": -1,
            "c_vec": c_vec.copy(),
            "x_last": x_seq[-1].copy(),
            "q_proj_act": np.zeros(engine.d_model, dtype=np.float32),
            "mlp_gate_act": np.zeros(engine.spec["d_ff"], dtype=np.float32),
            "tile_energy_16x16": np.zeros((16, 16), dtype=np.float32),
            "residual_delta": 0.0,
            "halted": False,
        }
    )

    for layer_idx in range(n_layers):
        layer = engine.layers[layer_idx]
        h_prev = x_seq[-1].copy()

        h = rmsnorm_f32(x_seq, layer["norm_attn"], engine.rms_eps)
        q_raw = execute_vpl_linear_f32(layer["q_proj"], h)
        k_raw = execute_vpl_linear_f32(layer["k_proj"], h)
        v_raw = execute_vpl_linear_f32(layer["v_proj"], h)

        q = q_raw.reshape(seq_len, engine.n_heads, engine.d_head)
        k = k_raw.reshape(seq_len, engine.n_kv_heads, engine.d_head)
        v = v_raw.reshape(seq_len, engine.n_kv_heads, engine.d_head)

        q, k = _call_rope_qk_f32(q, k, positions, engine.rope_theta)
        k_full, v_full = engine.kv_cache.append_and_read(layer_idx, k, v, 0)

        n_rep = engine.n_heads // engine.n_kv_heads
        k_exp = np.repeat(k_full, n_rep, axis=1) if n_rep > 1 else k_full
        v_exp = np.repeat(v_full, n_rep, axis=1) if n_rep > 1 else v_full

        scale = np.float32(1.0 / np.sqrt(engine.d_head))
        attn_out = np.zeros((seq_len, engine.n_heads, engine.d_head), dtype=np.float32)
        causal_mask = np.arange(seq_len)[None, :] <= np.arange(seq_len)[:, None]

        for head in range(engine.n_heads):
            scores = (q[:, head, :] @ k_exp[:, head, :].T) * scale
            scores = np.where(causal_mask, scores, np.float32(-1e9))
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            attn_out[:, head, :] = probs @ v_exp[:, head, :]

        attn_flat = attn_out.reshape(seq_len, engine.n_heads * engine.d_head)
        x_seq = x_seq + execute_vpl_linear_f32(layer["o_proj"], attn_flat)

        h_ffn = rmsnorm_f32(x_seq, layer["norm_ffn"], engine.rms_eps)
        gate = execute_vpl_linear_f32(layer["gate_proj"], h_ffn)
        up = execute_vpl_linear_f32(layer["up_proj"], h_ffn)
        ffn_hidden = swiglu_f32(gate, up)
        x_seq = x_seq + execute_vpl_linear_f32(layer["down_proj"], ffn_hidden)

        W_q = layer["q_proj"]["W"]
        x_last_in = h[-1]
        n_rt = min(16, W_q.shape[0] // 16)
        n_ct = min(16, W_q.shape[1] // 16)
        tile_map = np.zeros((16, 16), dtype=np.float32)
        for rt in range(n_rt):
            for ct in range(n_ct):
                w_blk = W_q[rt * 16 : (rt + 1) * 16, ct * 16 : (ct + 1) * 16]
                x_blk = x_last_in[ct * 16 : (ct + 1) * 16]
                tile_map[rt, ct] = float(np.linalg.norm(w_blk @ x_blk))

        rel_delta = float(
            np.linalg.norm(x_seq[-1] - h_prev) / (np.linalg.norm(x_seq[-1]) + 1e-8)
        )

        C_mat, halt_now, _ = engine.gate_ctrl.evaluate_gate_matrix(
            layer_idx, h_prev, x_seq[-1], enable_early_exit=enable_early_exit
        )
        c_vec = C_mat @ (engine.gate_ctrl.M_ctrl @ c_vec)
        if halt_now:
            c_vec[:] = 0.0
            c_vec[engine.gate_ctrl.halt_idx] = 1.0

        steps.append(
            {
                "step_idx": layer_idx + 1,
                "stage": f"Layer {layer_idx} (c_{layer_idx + 1})" + (" -> HALT" if halt_now else ""),
                "layer_idx": layer_idx,
                "c_vec": c_vec.copy(),
                "x_last": x_seq[-1].copy(),
                "q_proj_act": q_raw[-1].copy(),
                "mlp_gate_act": ffn_hidden[-1].copy(),
                "tile_energy_16x16": tile_map,
                "residual_delta": rel_delta,
                "halted": halt_now,
            }
        )
        if halt_now:
            break

    h_final = rmsnorm_f32(x_seq[-1][None, :], engine.norm_final, engine.rms_eps)[0]
    logits = execute_vpl_linear_f32(engine.lm_head, h_final)
    top_ids = np.argsort(logits)[-8:][::-1]

    return {
        "steps": steps,
        "top_token_ids": [int(i) for i in top_ids],
        "top_logits": [float(logits[i]) for i in top_ids],
    }
