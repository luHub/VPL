"""
VPL-LLM v2 — Phase 1: Zero-Training Hugging Face / Safetensors-to-VPL Compiler
Location: poc/vpl_llm_v2/loader/safetensors_to_vpl.py

Downloads pretrained Llama-architecture checkpoints (e.g. HuggingFaceTB/SmolLM2-135M-Instruct
or roneneldan/TinyStories-15M) and lowers their weight matrices into VPL sparse affine operators
(V_{t+1} = M_full V_t + c_full) without PyTorch dependencies, including native BF16 -> FP64 unpacking.
"""

import json
import struct
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import scipy.sparse as sp


def _read_safetensors_header(weights_path: Path) -> Tuple[Dict[str, Any], int]:
    """Parse the JSON tensor metadata header directly from a .safetensors file."""
    with weights_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header, 8 + header_len


def _load_tensor_as_f64(
    weights_path: Path,
    header: Dict[str, Any],
    data_offset: int,
    name: str,
    safe_handle=None,
) -> np.ndarray:
    """
    Load any tensor as float64, unpacking IEEE bfloat16 directly via bit-shifting
    when NumPy lacks native bfloat16 support.
    """
    meta = header[name]
    dtype_str = meta["dtype"]
    shape = tuple(meta["shape"])

    if dtype_str == "BF16":
        start, end = meta["data_offsets"]
        with weights_path.open("rb") as f:
            f.seek(data_offset + start)
            raw_bytes = f.read(end - start)
        u16 = np.frombuffer(raw_bytes, dtype="<u2").reshape(shape)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).astype(np.float64)

    if safe_handle is not None:
        return np.asarray(safe_handle.get_tensor(name), dtype=np.float64)

    from safetensors import safe_open
    with safe_open(str(weights_path), framework="numpy", device="cpu") as f:
        return np.asarray(f.get_tensor(name), dtype=np.float64)


def compile_matrix_to_vpl_operator(W: np.ndarray, b: np.ndarray | None = None) -> Dict[str, Any]:
    """
    Construct the composite VPL affine evolution operator:
        V_{t+1} = M_full @ V_t + c_full
    for y = W @ x + b, where W has shape (rows, cols).
    """
    W_f64 = np.asarray(W, dtype=np.float64)
    rows, cols = W_f64.shape
    b_f64 = np.zeros(rows, dtype=np.float64) if b is None else np.asarray(b, dtype=np.float64)

    # State layout: [c_0, c_1, c_2, x_0..x_{cols-1}, y_0..y_{rows-1}]
    state_dim = 3 + cols + rows
    M = sp.lil_matrix((state_dim, state_dim), dtype=np.float64)

    # Control transitions: c0 -> c1 -> c2 (halt)
    M[1, 0] = 1.0
    M[2, 1] = 1.0

    # Input persistence
    for c in range(cols):
        M[3 + c, 3 + c] = 1.0

    # Linear projection block W into output y region
    M[3 + cols : 3 + cols + rows, 3 : 3 + cols] = W_f64

    c_full = np.zeros(state_dim, dtype=np.float64)
    c_full[3 + cols : 3 + cols + rows] = b_f64

    return {
        "rows": rows,
        "cols": cols,
        "state_dim": state_dim,
        "M_full": M.tocsr(),
        "c_full": c_full,
        "W": W_f64,
        "b": b_f64,
    }


def execute_vpl_linear(op: Dict[str, Any], x: np.ndarray) -> np.ndarray:
    """
    Execute V_{t+1} = M_full @ V_t + c_full for a 1D vector or 2D sequence (seq_len, cols).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    rows, cols = op["rows"], op["cols"]

    if x_arr.ndim == 1:
        V0 = np.zeros(op["state_dim"], dtype=np.float64)
        V0[0] = 1.0
        V0[3 : 3 + cols] = x_arr
        V1 = op["M_full"].dot(V0) + op["c_full"]
        return V1[3 + cols : 3 + cols + rows]

    # Batched sequence execution across tokens
    seq_len = x_arr.shape[0]
    V0 = np.zeros((op["state_dim"], seq_len), dtype=np.float64)
    V0[0, :] = 1.0
    V0[3 : 3 + cols, :] = x_arr.T
    V1 = op["M_full"].dot(V0) + op["c_full"][:, None]
    return V1[3 + cols : 3 + cols + rows, :].T


def download_hf_checkpoint(
    repo_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    cache_dir: Path | None = None,
) -> Tuple[Path, Path, Path]:
    """Download config.json, tokenizer.json, and model.safetensors from Hugging Face Hub."""
    from huggingface_hub import hf_hub_download

    kwargs = {"cache_dir": str(cache_dir)} if cache_dir is not None else {}
    config_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json", **kwargs))
    tokenizer_path = Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json", **kwargs))
    weights_path = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors", **kwargs))
    return config_path, tokenizer_path, weights_path


def load_llama_checkpoint_to_vpl(
    repo_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    max_layers: int | None = None,
    cache_dir: Path | None = None,
) -> Dict[str, Any]:
    """
    Load a Llama-architecture safetensors checkpoint (SmolLM2 / TinyStories)
    and compile its layers into VPL affine operators.
    """
    from safetensors import safe_open

    config_path, tokenizer_path, weights_path = download_hf_checkpoint(repo_id, cache_dir=cache_dir)
    hf_cfg = json.loads(config_path.read_text(encoding="utf-8"))

    n_layers = int(hf_cfg["num_hidden_layers"])
    if max_layers is not None:
        n_layers = min(n_layers, max_layers)

    d_model = int(hf_cfg["hidden_size"])
    n_heads = int(hf_cfg["num_attention_heads"])
    n_kv_heads = int(hf_cfg.get("num_key_value_heads", n_heads))
    d_head = int(hf_cfg.get("head_dim", d_model // n_heads))
    d_ff = int(hf_cfg["intermediate_size"])
    vocab_size = int(hf_cfg["vocab_size"])
    max_pos = int(hf_cfg.get("max_position_embeddings", 2048))
    rope_theta = float(hf_cfg.get("rope_theta", 10000.0))
    rms_eps = float(hf_cfg.get("rms_norm_eps", 1e-5))
    tie_embeddings = bool(hf_cfg.get("tie_word_embeddings", True))

    spec = {
        "repo_id": repo_id,
        "vocab_size": vocab_size,
        "context_length": max_pos,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "d_head": d_head,
        "d_ff": d_ff,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_eps,
        "tie_word_embeddings": tie_embeddings,
    }

    header, data_offset = _read_safetensors_header(weights_path)
    tensor_keys = {k for k in header.keys() if k != "__metadata__"}

    layers = []
    with safe_open(str(weights_path), framework="numpy", device="cpu") as f:
        def get_f64(name: str) -> np.ndarray:
            return _load_tensor_as_f64(weights_path, header, data_offset, name, safe_handle=f)

        tok_emb = get_f64("model.embed_tokens.weight")
        norm_final = get_f64("model.norm.weight")
        if "lm_head.weight" in tensor_keys:
            lm_head_w = get_f64("lm_head.weight")
        else:
            lm_head_w = tok_emb

        for idx in range(n_layers):
            prefix = f"model.layers.{idx}"
            layer_ops = {
                "layer_idx": idx,
                "norm_attn": get_f64(f"{prefix}.input_layernorm.weight"),
                "q_proj": compile_matrix_to_vpl_operator(get_f64(f"{prefix}.self_attn.q_proj.weight")),
                "k_proj": compile_matrix_to_vpl_operator(get_f64(f"{prefix}.self_attn.k_proj.weight")),
                "v_proj": compile_matrix_to_vpl_operator(get_f64(f"{prefix}.self_attn.v_proj.weight")),
                "o_proj": compile_matrix_to_vpl_operator(get_f64(f"{prefix}.self_attn.o_proj.weight")),
                "norm_ffn": get_f64(f"{prefix}.post_attention_layernorm.weight"),
                "gate_proj": compile_matrix_to_vpl_operator(get_f64(f"{prefix}.mlp.gate_proj.weight")),
                "up_proj": compile_matrix_to_vpl_operator(get_f64(f"{prefix}.mlp.up_proj.weight")),
                "down_proj": compile_matrix_to_vpl_operator(get_f64(f"{prefix}.mlp.down_proj.weight")),
            }
            layers.append(layer_ops)

    return {
        "spec": spec,
        "tokenizer_path": str(tokenizer_path),
        "tok_emb": tok_emb,
        "norm_final": norm_final,
        "lm_head": compile_matrix_to_vpl_operator(lm_head_w),
        "layers": layers,
    }


if __name__ == "__main__":
    bundle = load_llama_checkpoint_to_vpl("HuggingFaceTB/SmolLM2-135M-Instruct", max_layers=1)
    s = bundle["spec"]
    print(f"Loaded {s['repo_id']} -> d_model={s['d_model']}, heads={s['n_heads']} (kv={s['n_kv_heads']}), d_ff={s['d_ff']}")
    x_test = np.ones((4, s["d_model"]), dtype=np.float64)
    q_out = execute_vpl_linear(bundle["layers"][0]["q_proj"], x_test)
    print(f"Layer 0 VPL q_proj output shape: {q_out.shape} | sample[0,:4]={q_out[0, :4]}")

