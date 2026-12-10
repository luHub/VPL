"""
VPL-LLM v3 Studio — Multi-Model FP32 VEM Runtime, Dynamic C(x_t) Gating & 16x16 Mixed-Signal Tile Lowering
Location: poc/vpl_llm_v3/app_v3.py
"""

import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from poc.vpl_llm_v3.hardware.ir_to_qasm import simulate_vpl_in_qasm_statevector
from poc.vpl_llm_v3.hardware.tiled_biased_lowering import (
    partition_biased_matrix_into_tiles,
    simulate_biased_tile_in_ngspice,
    simulate_biased_tiles_in_verilog,
)
from poc.vpl_llm_v3.loader.safetensors_to_vpl_v3 import load_checkpoint_to_vpl_v3
from poc.vpl_llm_v3.runtime.dynamic_gating import VPLDynamicEarlyExitEngine
from poc.vpl_llm_v3.runtime.execution_tracer import trace_prompt_execution_map

MODEL_CHOICES = {
    "Qwen2.5-0.5B-Instruct (494M | Biased c_full != 0)": "Qwen/Qwen2.5-0.5B-Instruct",
    "SmolLM2-360M-Instruct (360M | 32-Layer Llama)": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "SmolLM2-135M-Instruct (135M | 30-Layer Fast)": "HuggingFaceTB/SmolLM2-135M-Instruct",
}

@st.cache_resource(show_spinner=False)
def get_vpl_v3_runtime(repo_id: str, max_cache_len: int = 512) -> Tuple[VPLDynamicEarlyExitEngine, Any]:
    """Load and cache the selected FP32 VPL engine and BPE tokenizer in RAM."""
    from tokenizers import Tokenizer

    bundle = load_checkpoint_to_vpl_v3(repo_id)
    tokenizer = Tokenizer.from_file(bundle["tokenizer_path"])
    engine = VPLDynamicEarlyExitEngine(bundle, max_cache_len=max_cache_len, margin_threshold=4.5)
    return engine, tokenizer

def _extract_tile_coords(tile: Dict[str, Any]) -> Tuple[int, int]:
    """Safely extract (row_tile, col_tile) from a partitioned tile dict."""
    for r_key, c_key in [
        ("row_tile", "col_tile"),
        ("tile_row", "tile_col"),
        ("row_idx", "col_idx"),
    ]:
        if r_key in tile and c_key in tile:
            return int(tile[r_key]), int(tile[c_key])
    raise KeyError(f"Tile dict missing row/col indices; keys: {list(tile.keys())}")

def _format_chatml_prompt(messages: list[Dict[str, str]], system_prompt: str) -> str:
    """Format multi-turn history using ChatML tags shared by Qwen2.5 and SmolLM2."""
    parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>"]
    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)

def main() -> None:
    st.set_page_config(
        page_title="VPL-LLM v3 Studio — Multi-Model & Dynamic C(x_t) Gating",
        layout="wide",
    )

    st.title("VPL-LLM v3 Studio: Multi-Model FP32 VEM & Biased Mixed-Signal Workbench")
    st.caption(
        "Zero-training ingestion of pretrained LLMs into float32 VPL sparse affine operators "
        "(V_{t+1} = M_full V_t + c_full) with Section 2.4 C(x_t) early-exit gating and 16x16 hardware tile lowering."
    )

    with st.sidebar:
        st.header("1. Active VPL Model")
        model_label = st.selectbox("Select Pretrained Checkpoint", list(MODEL_CHOICES.keys()), index=0)
        repo_id = MODEL_CHOICES[model_label]

        st.header("2. Inference & Section 2.4 C(x_t) Gating")
        enable_gating = st.toggle(
            "Enable Dynamic C(x_t) Early-Exit Gating",
            value=False,
            help="Section 2.4 (c_{t+1} = C(x_t) M c_t): halts early when residual state stabilizes.",
        )
        margin_threshold = st.slider(
            "Residual Stability Threshold",
            min_value=1.5,
            max_value=5.0,
            value=4.5,
            step=0.1,
            disabled=not enable_gating,
        )
        max_new_tokens = st.slider("Max New Tokens", min_value=32, max_value=320, value=144, step=16)
        system_prompt = st.text_area(
            "System Prompt",
            value="You are a concise, accurate electronics and computer science assistant.",
            height=75,
        )
        if st.button("Clear Chat & Reset KV-Cache", use_container_width=True):
            st.session_state["v3_messages"] = []

        st.header("3. Analog Crossbar Stress Test")
        mismatch_pct = st.slider("Resistor Mismatch Tolerance (±%)", 0.0, 20.0, 0.0, 0.5)
        opamp_exp = st.slider("Op-Amp Open-Loop Gain (10^x)", 2.0, 6.0, 6.0, 0.5)
        opamp_gain = 10.0 ** opamp_exp

    with st.spinner(f"Compiling {repo_id} into FP32 VPL sparse operators..."):
        engine, tokenizer = get_vpl_v3_runtime(repo_id)

    engine.gate_ctrl.margin_threshold = float(margin_threshold)
    spec = engine.spec

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Checkpoint", repo_id.split("/")[-1])
    c2.metric("Layers / Hidden Dim", f"{spec['n_layers']}L / d={spec['d_model']}")
    c3.metric("Active Affine Biases", f"{spec.get('active_bias_projections', 0)} projections")
    c4.metric("GQA Heads (Q / KV)", f"{spec['n_heads']} / {spec['n_kv_heads']}")

    tab_chat, tab_hw, tab_map = st.tabs(
        [
            "Tab 1: Live VEM Chat & Section 2.4 C(x_t) Gating",
            "Tab 2: 16x16 Biased Verilog RTL & ngspice Crossbar Lowering",
            "Tab 3: Dynamic Matrix & State Action Map",
        ]
    )

    with tab_chat:
        if "v3_messages" not in st.session_state:
            st.session_state["v3_messages"] = []

        for msg in st.session_state["v3_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "telemetry" in msg:
                    st.caption(msg["telemetry"])

        user_prompt = st.chat_input(f"Ask {repo_id.split('/')[-1]} inside VEM...")
        if user_prompt:
            st.session_state["v3_messages"].append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            full_prompt = _format_chatml_prompt(st.session_state["v3_messages"], system_prompt)
            prompt_ids = tokenizer.encode(full_prompt).ids
            eos_ids = {
                tid
                for tok in ["<|im_end|>", "<|endoftext|>"]
                if (tid := tokenizer.token_to_id(tok)) is not None
            }

            with st.chat_message("assistant"):
                placeholder = st.empty()
                generated_ids: list[int] = []
                step_records: list[Dict[str, Any]] = []
                t_start = time.perf_counter()

                for step_info in engine.stream_generate_gated(
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    eos_token_ids=eos_ids,
                    enable_early_exit=enable_gating,
                ):
                    tid = int(step_info["token_id"])
                    generated_ids.append(tid)
                    step_records.append(step_info)
                    partial = tokenizer.decode(generated_ids, skip_special_tokens=True)
                    placeholder.markdown(partial + " ▌")

                total_sec = time.perf_counter() - t_start
                final_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                placeholder.markdown(final_text)

                prefill_ms = step_records[0]["prefill_ms"] if step_records else 0.0
                decode_sec = max(total_sec - (prefill_ms / 1000.0), 1e-6)
                tok_per_sec = len(generated_ids) / decode_sec
                early_exits = sum(1 for r in step_records if r.get("exited_early"))
                avg_layers = (
                    float(np.mean([r["executed_layers"] for r in step_records]))
                    if step_records
                    else float(spec["n_layers"])
                )
                mode_tag = f"C(x_t) Gated (tau={margin_threshold:.1f})" if enable_gating else "Static C(x_t)=I"
                telemetry = (
                    f"VEM Telemetry [{mode_tag}]: Prefill={prefill_ms:.1f} ms ({len(prompt_ids)} tok) | "
                    f"Decode={tok_per_sec:.2f} tok/s ({len(generated_ids)} tok) | "
                    f"Avg Layers={avg_layers:.1f}/{spec['n_layers']} ({early_exits} early exits)"
                )
                st.caption(telemetry)

            st.session_state["v3_messages"].append(
                {"role": "assistant", "content": final_text, "telemetry": telemetry}
            )

    with tab_hw:
        st.subheader("16x16 Biased Mixed-Signal Hardware Tile Lowering (y = Wx + b)")
        col_a, col_b, col_c, col_d = st.columns(4)
        layer_idx = col_a.number_input("Transformer Layer", 0, spec["n_layers"] - 1, 0, step=1)
        proj_name = col_b.selectbox(
            "Projection Matrix",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            index=0,
        )

        op = engine.layers[int(layer_idx)][proj_name]
        W_mat, b_vec = op["W"], op["b"]
        n_rt = (W_mat.shape[0] + 15) // 16
        n_ct = (W_mat.shape[1] + 15) // 16

        tile_r = col_c.number_input(f"Row Tile (0..{n_rt - 1})", 0, n_rt - 1, 0, step=1)
        tile_c = col_d.number_input(f"Col Tile (0..{n_ct - 1})", 0, n_ct - 1, 0, step=1)

        if st.button("Lower & Simulate 16x16 Tile Across VEM, Verilog RTL & ngspice", type="primary"):
            rng = np.random.default_rng(42)
            x_in = rng.normal(0.0, 0.25, size=(W_mat.shape[1],)).astype(np.float32)
            part = partition_biased_matrix_into_tiles(W_mat, x_in, b=b_vec, tile_size=16)

            selected_tile = None
            for t in part["tiles"]:
                tr, tc = _extract_tile_coords(t)
                if tr == int(tile_r) and tc == int(tile_c):
                    selected_tile = t
                    break

            if selected_tile is None:
                st.error("Selected tile coordinates out of range.")
                return

            y_vem = selected_tile["W_tile"] @ selected_tile["x_tile"] + selected_tile["b_tile"]

            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                y_verilog = simulate_biased_tiles_in_verilog(
                    [selected_tile], tile_size=16, work_dir=tmp_path / "ver"
                )[0]
                y_spice = simulate_biased_tile_in_ngspice(
                    selected_tile["W_tile"],
                    selected_tile["x_tile"],
                    b_tile=selected_tile["b_tile"],
                    work_dir=tmp_path / "spice",
                    tile_name=f"tile_r{int(tile_r)}_c{int(tile_c)}",
                    opamp_gain=opamp_gain,
                    mismatch_pct=mismatch_pct,
                )

            qasm_res = simulate_vpl_in_qasm_statevector(
                selected_tile["W_tile"][:4, :4].astype(np.float64),
                selected_tile["x_tile"][:4].astype(np.float64),
                b=selected_tile["b_tile"][:4].astype(np.float64),
            )
            y_vem_4 = (
                selected_tile["W_tile"][:4, :4].astype(np.float64)
                @ selected_tile["x_tile"][:4].astype(np.float64)
                + selected_tile["b_tile"][:4].astype(np.float64)
            )
            qasm_err = float(np.max(np.abs(qasm_res["y_qasm"] - y_vem_4)))

            ver_err = float(np.max(np.abs(y_verilog - y_vem)))
            sp_err = float(np.max(np.abs(y_spice - y_vem)))
            bias_norm = float(np.linalg.norm(selected_tile["b_tile"]))

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Matrix Grid (16x16)", f"{n_rt}x{n_ct} ({part['total_tiles']})")
            m2.metric("Bias Norm ||b_tile||", f"{bias_norm:.4f}")
            m3.metric("Verilog Q7.8 MaxErr", f"{ver_err:.2e}")
            m4.metric("ngspice Crossbar MaxErr", f"{sp_err:.2e}")
            m5.metric("OpenQASM 3.0 MaxErr", f"{qasm_err:.2e}")

            c_v, c_s, c_q = st.tabs(["Verilog RTL (.v)", "ngspice Netlist (.cir)", "OpenQASM 3.0 (.qasm)"])
            with c_v:
                from poc.vpl_llm_v3.hardware.tiled_biased_lowering import generate_biased_verilog_rtl
                st.code(generate_biased_verilog_rtl(16), language="verilog")
            with c_s:
                spice_files = list((tmp_path / "spice").glob("*.cir"))
                if spice_files:
                    st.code(spice_files[0].read_text(encoding="utf-8"), language="text")
            with c_q:
                st.code(qasm_res["qasm_source"], language="text")

            fig, ax = plt.subplots(figsize=(9, 3.6))
            idx = np.arange(16)
            w = 0.27
            ax.bar(idx - w, y_vem, width=w, label="VEM (FP32 Golden)", color="#1D4ED8")
            ax.bar(idx, y_verilog, width=w, label="Verilog RTL (Q7.8)", color="#059669")
            ax.bar(idx + w, y_spice, width=w, label="ngspice Biased Crossbar", color="#D97706")
            ax.set_title(
                f"{repo_id.split('/')[-1]} Layer {int(layer_idx)} {proj_name} — "
                f"Tile [{int(tile_r)}, {int(tile_c)}] (Mismatch=±{mismatch_pct:.1f}%, A_OL=1e{opamp_exp:.1f})"
            )
            ax.set_xlabel("Tile Output Channel (0..15)")
            ax.set_ylabel("Activation Value")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.legend()
            st.pyplot(fig)

    with tab_map:
        st.subheader("Live VEM State Evolution V_t = [c_t; x_t] & Matrix Action Map")
        st.caption(
            "Step through or animate how the control state c_t, residual data vector x_t, "
            "and 16x16 hardware crossbar tile energy evolve across layers for a prompt."
        )
        col_p, col_b1, col_b2 = st.columns([3, 1, 1])
        map_prompt = col_p.text_input(
            "Trace Input Prompt",
            value="Ohm's Law states that voltage equals",
        )
        run_trace = col_b1.button("Trace Prompt Execution", type="primary", use_container_width=True)
        auto_play = col_b2.button("Auto-Play Layers", use_container_width=True)

        if run_trace or auto_play or "v3_trace_data" not in st.session_state:
            ids = tokenizer.encode(map_prompt).ids
            if not ids:
                ids = [1]
            st.session_state["v3_trace_data"] = trace_prompt_execution_map(
                engine, ids, enable_early_exit=enable_gating
            )

        trace = st.session_state["v3_trace_data"]
        steps = trace["steps"]
        max_step = len(steps) - 1

        top_decoded = [
            f"{tokenizer.decode([tid])!r} ({lg:.2f})"
            for tid, lg in zip(trace["top_token_ids"][:5], trace["top_logits"][:5])
        ]
        st.info(f"**Predicted Next Token Candidates:** {' | '.join(top_decoded)}")

        frame_placeholder = st.empty()

        def _render_trace_frame(step_idx: int) -> None:
            st_data = steps[step_idx]
            with frame_placeholder.container():
                k1, k2, k3 = st.columns(3)
                k1.metric("Execution Stage", st_data["stage"])
                k2.metric("Residual Norm ||x_t||_2", f"{float(np.linalg.norm(st_data['x_last'])):.2f}")
                k3.metric("Relative Layer Delta", f"{st_data['residual_delta']:.3f}")

                fig_m, axes = plt.subplots(1, 3, figsize=(13, 3.6))

                axes[0].bar(np.arange(len(st_data["c_vec"])), st_data["c_vec"], color="#2563EB")
                axes[0].set_ylim(0, 1.15)
                axes[0].set_title("Control State Vector c_t")
                axes[0].set_xlabel("Control Register (0..L-1, Halt)")
                axes[0].set_ylabel("State Amplitude")

                x_slice = st_data["x_last"][:128]
                axes[1].imshow(x_slice.reshape(8, 16), aspect="auto", cmap="RdBu_r", vmin=-3.0, vmax=3.0)
                axes[1].set_title("Data State x_t (First 128 Channels)")
                axes[1].set_xlabel("Channel Col")
                axes[1].set_ylabel("Channel Row")

                im = axes[2].imshow(st_data["tile_energy_16x16"], aspect="auto", cmap="inferno")
                axes[2].set_title("16x16 Crossbar Tile Action Energy")
                axes[2].set_xlabel("Input Tile Col (0..15)")
                axes[2].set_ylabel("Output Tile Row (0..15)")
                fig_m.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

                plt.tight_layout()
                st.pyplot(fig_m)
                plt.close(fig_m)

        if auto_play:
            for idx_step in range(len(steps)):
                _render_trace_frame(idx_step)
                time.sleep(0.22)
        else:
            sel_step = st.slider("Scrub VEM Execution Step (Layer 0 -> Halt)", 0, max_step, max_step)
            _render_trace_frame(sel_step)

if __name__ == "__main__":
    main()
