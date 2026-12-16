import json
import struct
import sys
from pathlib import Path
import numpy as np
from safetensors import safe_open

def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Builds exact 256-entry float32 lookup table for OCP float8_e4m3fn (1-4-3, bias=7)."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 15 and m == 7:
            lut[b] = np.nan
        elif e == 0:
            lut[b] = s * (m / 8.0) * (2.0 ** -6)
        else:
            lut[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut

FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()

MXFP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

def unpack_mxfp4_to_f32(blocks_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Unpacks OCP MXFP4 (_blocks U8 + _scales E8M0 U8) with interleaved even/odd nibbles."""
    lo = MXFP4_E2M1_LUT[blocks_u8 & 0x0F]
    hi = MXFP4_E2M1_LUT[blocks_u8 >> 4]
    vals = np.stack([lo, hi], axis=-1).reshape(*blocks_u8.shape[:-1], 32)

    scales_f32 = np.ldexp(1.0, scales_u8.astype(np.int32) - 127).astype(np.float32)
    unpacked = vals * scales_f32[..., None]
    return unpacked.reshape(*blocks_u8.shape[:-2], -1)

def quantize_matrix_q4_aligned(weight: np.ndarray) -> bytes:
    """Packs a 2D float32 matrix [rows, cols] into compact 18-byte BlockQ4 structs (2B scale + 16B qs)."""
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Q4 quantization, got shape {w.shape}")

    rows, cols = w.shape
    assert cols % 32 == 0, f"Column count ({cols}) must be divisible by 32"

    num_blocks = (rows * cols) // 32
    blocks = w.reshape(num_blocks, 32)

    max_abs = np.max(np.abs(blocks), axis=1)
    scales_f32 = max_abs / 7.0
    inv_scales = np.zeros_like(scales_f32)
    np.divide(1.0, scales_f32, out=inv_scales, where=scales_f32 > 0.0)

    q = np.rint(blocks * inv_scales[:, None]).astype(np.int8)
    q = np.clip(q, -8, 7) + 8
    q_u8 = q.astype(np.uint8)

    packed_qs = q_u8[:, :16] | (q_u8[:, 16:] << 4)

    out = np.zeros((num_blocks, 18), dtype=np.uint8)
    scales_u16 = scales_f32.astype(np.float16).view(np.uint16)
    out[:, 0:2] = scales_u16.view(np.uint8).reshape(num_blocks, 2)
    out[:, 2:18] = packed_qs

    return out.tobytes()

class SafeTensorsReader:
    """Zero-PyTorch reader supporting BF16, FP16, FP32, F8_E4M3, and MXFP4 safetensors."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                self.weight_map = json.load(f)["weight_map"]
        else:
            single_file = model_dir / "model.safetensors"
            with safe_open(single_file, framework="numpy") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}

        self._handles = {}

    def get_tensor(self, name: str) -> np.ndarray | None:
        if f"{name}_blocks" in self.weight_map and f"{name}_scales" in self.weight_map:
            blocks = self._read_raw_u8(f"{name}_blocks")
            scales = self._read_raw_u8(f"{name}_scales")
            return unpack_mxfp4_to_f32(blocks, scales)

        if name not in self.weight_map:
            return None

        shard_name = self.weight_map[name]
        if shard_name not in self._handles:
            self._handles[shard_name] = safe_open(self.model_dir / shard_name, framework="numpy")

        handle = self._handles[shard_name]
        tensor_slice = handle.get_slice(name)
        shape = tuple(tensor_slice.get_shape())
        dtype = tensor_slice.get_dtype()

        if dtype == "BF16":
            raw_bytes = self._read_raw_bytes(self.model_dir / shard_name, name)
            raw_u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
            return (raw_u16.astype(np.uint32) << 16).view(np.float32)

        if dtype == "F8_E4M3":
            raw_bytes = self._read_raw_bytes(self.model_dir / shard_name, name)
            raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(shape)
            w = FP8_E4M3_LUT[raw_u8]
            scale_inv = self.get_tensor(f"{name}_scale_inv")
            if scale_inv is not None:
                return w * scale_inv
            weight_scale = self.get_tensor(f"{name}_scale")
            if weight_scale is not None:
                return w * weight_scale
            return w

        return handle.get_tensor(name).astype(np.float32).reshape(shape)

    def _read_raw_u8(self, name: str) -> np.ndarray:
        shard_name = self.weight_map[name]
        if shard_name not in self._handles:
            self._handles[shard_name] = safe_open(self.model_dir / shard_name, framework="numpy")
        shape = tuple(self._handles[shard_name].get_slice(name).get_shape())
        raw_bytes = self._read_raw_bytes(self.model_dir / shard_name, name)
        return np.frombuffer(raw_bytes, dtype=np.uint8).reshape(shape)

    @staticmethod
    def _read_raw_bytes(file_path: Path, tensor_name: str) -> bytes:
        with open(file_path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
            start, end = header[tensor_name]["data_offsets"]
            f.seek(8 + header_len + start)
            return f.read(end - start)

    def close(self):
        self._handles.clear()

def parse_model_config(model_dir: Path) -> dict:
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        root_cfg = json.load(f)

    cfg = root_cfg.get("text_config", root_cfg)
    num_experts = cfg.get("num_local_experts", cfg.get("num_experts", 0))
    d_model = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]

    return {
        "model_type": cfg.get("model_type", "llama"),
        "d_model": d_model,
        "n_layers": cfg["num_hidden_layers"],
        "n_heads": n_heads,
        "n_kv_heads": cfg.get("num_key_value_heads", n_heads),
        "head_dim": cfg.get("head_dim", d_model // n_heads),
        "d_ff": cfg["intermediate_size"],
        "rms_eps": cfg.get("rms_norm_eps", 1e-6),
        "rope_theta": cfg.get("rope_theta", 1000000.0),
        "sliding_window": cfg.get("sliding_window", 0),
        "layer_types": cfg.get("layer_types", []),
        "vocab_size": cfg["vocab_size"],
        "tie_word_embeddings": cfg.get("tie_word_embeddings", False),
        "is_moe": num_experts > 0,
        "num_experts": num_experts,
        "top_k": cfg.get("num_experts_per_tok", cfg.get("experts_per_token", 4)),
    }

def export_model_to_vplq4(model_dir: str, output_dir: str):
    src = Path(model_dir)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    meta = parse_model_config(src)
    reader = SafeTensorsReader(src)

    lm_prefix = "language_model." if "language_model.model.embed_tokens.weight" in reader.weight_map else ""

    embed = reader.get_tensor(f"{lm_prefix}model.embed_tokens.weight").reshape(meta["vocab_size"], meta["d_model"])
    np.save(dst / "embed_tokens.npy", embed.astype(np.float16))
    np.save(dst / "final_norm.npy", reader.get_tensor(f"{lm_prefix}model.norm.weight"))

    lm_head = reader.get_tensor(f"{lm_prefix}lm_head.weight")
    lm_head = embed if (lm_head is None or meta["tie_word_embeddings"]) else lm_head.reshape(meta["vocab_size"], meta["d_model"])
    with open(dst / "lm_head.q4", "wb") as f:
        f.write(quantize_matrix_q4_aligned(lm_head))
    del embed, lm_head

    for l in range(meta["n_layers"]):
        prefix = f"{lm_prefix}model.layers.{l}"
        layer_dir = dst / f"layer_{l:02d}"
        layer_dir.mkdir(exist_ok=True)

        np.save(layer_dir / "attn_norm.npy", reader.get_tensor(f"{prefix}.input_layernorm.weight"))
        np.save(layer_dir / "ffn_norm.npy", reader.get_tensor(f"{prefix}.post_attention_layernorm.weight"))

        for w_file, t_name in [
            ("w_q.q4", f"{prefix}.self_attn.q_proj.weight"),
            ("w_k.q4", f"{prefix}.self_attn.k_proj.weight"),
            ("w_v.q4", f"{prefix}.self_attn.v_proj.weight"),
            ("w_o.q4", f"{prefix}.self_attn.o_proj.weight"),
        ]:
            (layer_dir / w_file).write_bytes(quantize_matrix_q4_aligned(reader.get_tensor(t_name)))

        for b_file, t_name in [
            ("b_q.npy", f"{prefix}.self_attn.q_proj.bias"),
            ("b_k.npy", f"{prefix}.self_attn.k_proj.bias"),
            ("b_v.npy", f"{prefix}.self_attn.v_proj.bias"),
            ("b_o.npy", f"{prefix}.self_attn.o_proj.bias"),
        ]:
            bias = reader.get_tensor(t_name)
            if bias is not None:
                np.save(layer_dir / b_file, bias)

        sinks = reader.get_tensor(f"{prefix}.self_attn.sinks")
        if sinks is not None:
            np.save(layer_dir / "attn_sinks.npy", sinks)

        if meta["is_moe"]:
            router_w = reader.get_tensor(f"{prefix}.mlp.router.weight")
            if router_w is None:
                router_w = reader.get_tensor(f"{prefix}.block_sparse_moe.gate.weight")
            (layer_dir / "w_router.q4").write_bytes(quantize_matrix_q4_aligned(router_w))

            router_b = reader.get_tensor(f"{prefix}.mlp.router.bias")
            if router_b is not None:
                np.save(layer_dir / "b_router.npy", router_b)

            stacked_gate_up = reader.get_tensor(f"{prefix}.mlp.experts.gate_up_proj")
            stacked_down = reader.get_tensor(f"{prefix}.mlp.experts.down_proj")
            stacked_gu_bias = reader.get_tensor(f"{prefix}.mlp.experts.gate_up_proj_bias")
            stacked_d_bias = reader.get_tensor(f"{prefix}.mlp.experts.down_proj_bias")

            for e in range(meta["num_experts"]):
                if stacked_gate_up is not None:
                    gu = stacked_gate_up[e]
                    g_w, u_w = gu[0::2], gu[1::2]
                    d_w = stacked_down[e]
                else:
                    g_w = reader.get_tensor(f"{prefix}.mlp.experts.{e}.gate_proj.weight")
                    u_w = reader.get_tensor(f"{prefix}.mlp.experts.{e}.up_proj.weight")
                    d_w = reader.get_tensor(f"{prefix}.mlp.experts.{e}.down_proj.weight")

                (layer_dir / f"exp_{e:02d}_gate.q4").write_bytes(quantize_matrix_q4_aligned(g_w))
                (layer_dir / f"exp_{e:02d}_up.q4").write_bytes(quantize_matrix_q4_aligned(u_w))
                (layer_dir / f"exp_{e:02d}_down.q4").write_bytes(quantize_matrix_q4_aligned(d_w))

                if stacked_gu_bias is not None:
                    gb, ub = stacked_gu_bias[e][0::2], stacked_gu_bias[e][1::2]
                    np.save(layer_dir / f"exp_{e:02d}_gate_bias.npy", gb)
                    np.save(layer_dir / f"exp_{e:02d}_up_bias.npy", ub)
                if stacked_d_bias is not None:
                    np.save(layer_dir / f"exp_{e:02d}_down_bias.npy", stacked_d_bias[e])
        else:
            for w_file, t_name in [
                ("w_gate.q4", f"{prefix}.mlp.gate_proj.weight"),
                ("w_up.q4", f"{prefix}.mlp.up_proj.weight"),
                ("w_down.q4", f"{prefix}.mlp.down_proj.weight"),
            ]:
                (layer_dir / w_file).write_bytes(quantize_matrix_q4_aligned(reader.get_tensor(t_name)))

        print(f"Packed {'MoE' if meta['is_moe'] else 'Dense'} layer {l + 1}/{meta['n_layers']}")

    with open(dst / "vpl_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    reader.close()
    print(f"Done! Exported .vplq4 bundle to {dst}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python pack_q4.py <hf_model_dir> <output_vplq4_dir>")
        sys.exit(1)
    export_model_to_vplq4(sys.argv[1], sys.argv[2])

