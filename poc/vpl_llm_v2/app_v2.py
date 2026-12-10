"""
VPL-LLM v2 Studio — Interactive 135M-Parameter VEM Chat & 16x16 Mixed-Signal Tile Workbench
Location: poc/vpl_llm_v2/app_v2.py

Combines:
  1. Live 30-layer HuggingFaceTB/SmolLM2-135M-Instruct chat running inside VEM
     (Grouped-Query Attention, 2D RoPE phasor rotations, persistent VPL KV-Cache).
  2. Real-time 16x16 Hardware Tile Lowering on any SmolLM2 layer & projection
     (VEM float64 vs. Q4.12 Verilog RTL vs. ngspice Differential Conductance Crossbar)
     with live resistor-mismatch tolerance stress-testing.
"""

import sys
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from tokenizers import Tokenizer

from poc.vpl_llm_v2.hardware.tiled_lowering import (
    generate_tiled_verilog_rtl,
    partition_matrix_into_tiles,
    simulate_tile_in_ngspice,
    simulate_tiles_in_verilog,
)
from poc.vpl_llm_v2.loader.safetensors_to_vpl import load_llama_checkpoint_to_vpl
from poc.vpl_llm_v2.runtime.vpl_llama_engine import VPLLlamaEngine

st.set_page_config(
    page_title="VPL-LLM v2 Studio | SmolLM2-135M & 16x16 Hardware Tiles",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource(show_spinner="Compiling all 30 layers of SmolLM2-135M-Instruct into VPL sparse operators...")
def get_vpl_engine(repo_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct", max_cache_len: int = 512):
    bundle = load_llama_checkpoint_to_vpl(repo_id=repo_id)
    tokenizer = Tokenizer.from_file(bundle["tokenizer_path"])
    engine = VPLLlamaEngine(bundle, max_cache_len=max_cache_len)
    return engine, tokenizer


def format_chatml(messages: List[Dict[str, str]], system_prompt: str) -> str:
    parts = [f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n"]
    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content'].strip()}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _extract_token_id(step_item: Any) -> int:
    if isinstance(step_item, dict):
        for k in ("token_id", "next_token_id", "id", "token"):
            if k in step_item:
                return int(step_item[k])
        raise KeyError(f"Could not find token id key in yielded dict: {list(step_item.keys())}")
    return int(step_item)


def simulate_noisy_ngspice_tile(
    W_tile: np.ndarray,
    x_tile: np.ndarray,
    work_dir: Path,
    resistor_tol_pct: float = 0.0,
    opamp_gain: float = 1e6,
    seed: int = 42,
) -> np.ndarray:
    """
    Inject physical manufacturing resistor mismatch (+/- resistor_tol_pct %) into W_tile
    and simulate the 16x16 Differential Conductance Crossbar in ngspice.
    """
    W_eff = W_tile.copy()
    if resistor_tol_pct > 0.0:
        rng = np.random.default_rng(seed)
        sigma = (resistor_tol_pct / 100.0) / 3.0
        noise = rng.normal(1.0, sigma, size=W_eff.shape)
        noise = np.clip(noise, 0.5, 1.5)
        W_eff = W_eff * noise

    return simulate_tile_in_ngspice(
        W_eff,
        x_tile,
        work_dir=work_dir,
        tile_name="studio_tile_16x16",
        v_unit=0.2,
        r_unit=10000.0,
        opamp_gain=opamp_gain,
    )


def main():
    st.title("⚡ VPL-LLM v2 Studio: 135M Pretrained LLM & 16×16 Hardware Tile Workbench")
    st.caption(
        "Running **HuggingFaceTB/SmolLM2-135M-Instruct** (30 layers, GQA, RoPE phasors, stateful VPL KV-Cache) "
        "in VEM alongside live **16×16 Verilog RTL** and **ngspice Differential Conductance Crossbar** lowering."
    )

    with st.sidebar:
        st.header("1. VEM Runtime Settings")
        max_new_tokens = st.slider("Max New Tokens", min_value=32, max_value=320, value=144, step=16)
        temperature = st.slider("Sampling Temperature (0 = Greedy)", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
        system_prompt = st.text_area(
            "System Prompt",
            value="You are a concise, helpful engineering and physics assistant.",
            height=70,
        )
        if st.button("Reset Chat & VPL KV-Cache"):
            st.session_state["messages"] = []
            st.rerun()

        st.divider()
        st.header("2. Analog Crossbar Physics")
        resistor_tol = st.slider(
            "Resistor Mismatch Tolerance (±%)", min_value=0.0, max_value=20.0, value=0.0, step=0.5
        )
        opamp_exp = st.select_slider(
            "Op-Amp Open-Loop Gain (A_OL)",
            options=[1e2, 1e3, 1e4, 1e5, 1e6],
            value=1e6,
            format_func=lambda v: f"10^{int(np.log10(v))}",
        )

    engine, tokenizer = get_vpl_engine()
    spec = engine.spec

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Checkpoint", "SmolLM2-135M", f"{spec['n_layers']} Layers | d={spec['d_model']}")
    c2.metric("Attention & RoPE", f"{spec['n_heads']}Q / {spec['n_kv_heads']}KV", f"d_head={spec['d_head']}")
    c3.metric("Vocabulary", f"{spec['vocab_size']:,} BPE", f"Context={spec['context_length']}")
    has_iverilog = shutil.which("iverilog") is not None
    has_ngspice = shutil.which("ngspice") is not None
    c4.metric(
        "Hardware Simulators",
        f"RTL: {'ON' if has_iverilog else 'N/A'} | SPICE: {'ON' if has_ngspice else 'N/A'}",
        "16×16 Tile Target",
    )

    tab_chat, tab_hw = st.tabs(
        ["💬 Tab 1: Live 30-Layer VEM Chat", "🔬 Tab 2: 16×16 Verilog & ngspice Tile Lowering"]
    )

    # =========================================================================
    # TAB 1: LIVE 30-LAYER SMOLLM2 CHAT INSIDE VEM
    # =========================================================================
    with tab_chat:
        if "messages" not in st.session_state:
            st.session_state["messages"] = [
                {
                    "role": "assistant",
                    "content": "Ready! All 30 layers of SmolLM2-135M-Instruct are compiled into VPL sparse affine operators. Ask me anything.",
                }
            ]

        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_input = st.chat_input("Ask SmolLM2-135M-Instruct (executed via VPL sparse matrices in VEM)...")
        if user_input:
            st.session_state["messages"].append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            chat_history = [
                m
                for i, m in enumerate(st.session_state["messages"])
                if not (i == 0 and m["role"] == "assistant")
            ]
            prompt_str = format_chatml(chat_history, system_prompt)
            prompt_ids = tokenizer.encode(prompt_str).ids

            eos_ids = set()
            for tok_str in ("<|im_end|>", "<|endoftext|>", "</s>"):
                tid = tokenizer.token_to_id(tok_str)
                if tid is not None:
                    eos_ids.add(int(tid))

            with st.chat_message("assistant"):
                msg_placeholder = st.empty()
                stats_placeholder = st.empty()
                generated_tokens: List[int] = []
                t0 = time.perf_counter()
                prefill_ms = 0.0

                for step_idx, step_item in enumerate(
                    engine.stream_generate(
                        prompt_ids,
                        max_new_tokens=max_new_tokens,
                        eos_token_ids=eos_ids,
                        temperature=temperature,
                    )
                ):
                    if step_idx == 0:
                        prefill_ms = (time.perf_counter() - t0) * 1000.0
                    tok_id = _extract_token_id(step_item)
                    generated_tokens.append(tok_id)
                    partial_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
                    msg_placeholder.markdown(partial_text + "▌")

                total_s = time.perf_counter() - t0
                final_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
                msg_placeholder.markdown(final_text)

                decode_tokens = max(1, len(generated_tokens) - 1)
                decode_s = max(1e-6, total_s - (prefill_ms / 1000.0))
                tok_per_sec = decode_tokens / decode_s
                cache_cap = getattr(engine.kv_cache, "max_len", getattr(engine.kv_cache, "max_cache_len", 512))
                stats_placeholder.caption(
                    f"VEM Telemetry: Prefill={prefill_ms:.1f} ms ({len(prompt_ids)} tok) | "
                    f"Decode={tok_per_sec:.2f} tok/s ({len(generated_tokens)} tok) | "
                    f"VPL KV-Cache={engine.kv_cache.seq_len}/{cache_cap}"
                )

            st.session_state["messages"].append({"role": "assistant", "content": final_text})

    # =========================================================================
    # TAB 2: REAL SMOLLM2 16x16 HARDWARE TILE LOWERING (VEM vs VERILOG vs SPICE)
    # =========================================================================
    with tab_hw:
        st.subheader("Lower Real SmolLM2-135M Projection Matrices into 16×16 Hardware Tiles")

        col_sel1, col_sel2, col_sel3 = st.columns(3)
        layer_idx = col_sel1.selectbox("Transformer Layer", options=list(range(spec["n_layers"])), index=0)
        proj_name = col_sel2.selectbox(
            "Weight Projection Matrix",
            options=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            index=0,
        )

        W_full = engine.layers[layer_idx][proj_name]["W"]
        rows, cols = W_full.shape
        n_rt = (rows + 15) // 16
        n_ct = (cols + 15) // 16
        tile_idx = col_sel3.number_input(
            f"Tile Index (0 to {n_rt * n_ct - 1} | Grid {n_rt}×{n_ct})",
            min_value=0,
            max_value=n_rt * n_ct - 1,
            value=0,
            step=1,
        )

        if st.button("⚡ Lower & Simulate Selected 16×16 Tile Across All 3 Backends", type="primary"):
            rng = np.random.default_rng(100 + layer_idx)
            x_vec = rng.normal(0.0, 0.25, size=(cols,))
            part = partition_matrix_into_tiles(W_full, x_vec, tile_size=16)
            tile = part["tiles"][int(tile_idx)]
            W_tile = tile["W_tile"]
            x_tile = tile["x_tile"]

            y_vem = W_tile @ x_tile
            work_dir = Path("poc/vpl_llm_v2/results/studio_tile_run")

            y_verilog = None
            ver_err = None
            if has_iverilog:
                y_verilog = simulate_tiles_in_verilog([tile], tile_size=16, work_dir=work_dir / "verilog")[0]
                ver_err = float(np.max(np.abs(y_verilog - y_vem)))

            y_spice = None
            spice_err = None
            if has_ngspice:
                y_spice = simulate_noisy_ngspice_tile(
                    W_tile,
                    x_tile,
                    work_dir=work_dir / "spice",
                    resistor_tol_pct=resistor_tol,
                    opamp_gain=float(opamp_exp),
                )
                spice_err = float(np.max(np.abs(y_spice - y_vem)))

            m1, m2, m3 = st.columns(3)
            m1.metric(
                "VEM Software (float64)",
                f"Tile ({tile['row_tile']}, {tile['col_tile']})",
                "MaxErr: 0.00e+00 (Golden)",
            )
            m2.metric(
                "Digital Verilog RTL (Q4.12)",
                "iverilog + vvp",
                f"MaxErr: {ver_err:.2e}" if ver_err is not None else "iverilog not installed",
            )
            m3.metric(
                "Analog Crossbar (ngspice)",
                f"Tol=±{resistor_tol:.1f}% | A_OL=10^{int(np.log10(opamp_exp))}",
                f"MaxErr: {spice_err:.2e}" if spice_err is not None else "ngspice not installed",
            )

            fig, ax = plt.subplots(figsize=(10, 3.6))
            ch = np.arange(16)
            width = 0.27
            ax.bar(ch - width, y_vem, width=width, label="VEM (float64)", color="#2563EB")
            if y_verilog is not None:
                ax.bar(ch, y_verilog, width=width, label="Verilog RTL (Q4.12)", color="#16A34A")
            if y_spice is not None:
                ax.bar(ch + width, y_spice, width=width, label="ngspice Crossbar", color="#EA580C")
            ax.set_xticks(ch)
            ax.set_xticklabels([f"y[{i}]" for i in ch], fontsize=8)
            ax.set_ylabel("Output Value")
            ax.set_title(
                f"SmolLM2-135M Layer {layer_idx} `{proj_name}` — Tile ({tile['row_tile']},{tile['col_tile']}) Cross-Backend Parity"
            )
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.legend()
            st.pyplot(fig)

            it1, it2, it3 = st.tabs(["16×16 Weight Heatmap", "Generated Verilog RTL (.v)", "Generated SPICE Netlist (.cir)"])
            with it1:
                fig_w, ax_w = plt.subplots(figsize=(5, 4))
                im = ax_w.imshow(W_tile, cmap="RdBu_r", aspect="equal")
                ax_w.set_title(f"SmolLM2 Layer {layer_idx} {proj_name} Tile ({tile['row_tile']},{tile['col_tile']})")
                plt.colorbar(im, ax=ax_w)
                st.pyplot(fig_w)
            with it2:
                st.code(generate_tiled_verilog_rtl(tile_size=16, frac_bits=12), language="verilog")
            with it3:
                cir_file = work_dir / "spice" / "studio_tile_16x16.cir"
                if cir_file.exists():
                    st.code(cir_file.read_text(encoding="utf-8")[:4000] + "\n... (512 crossbar resistors)", language="spice")


if __name__ == "__main__":
    main()
