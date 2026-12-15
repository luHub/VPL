import gc
import re
import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poc.vpl_llm_v4.runtime.vpl_rust_engine import VPLRustEngine

LOCAL_BUNDLES = {
    "Qwen2.5-7B (Rust Q4)": "./models/qwen2.5-7b-vplq4",
    "Qwen2.5-0.5B (Rust Q4)": "./models/qwen2.5-0.5b-vplq4",
    "Devstral-24B (Rust Q4)": "./models/devstral-24b-vplq4",
    "gpt-oss-20B (Rust MoE Q4)": "./models/gpt-oss-20b-vplq4",
}

def normalize_latex(text: str) -> str:
    """Converts LLM \\[...\\] and \\(...\\) delimiters into Streamlit KaTeX $$...$$ and $...$."""
    parts = re.split(r"(```[\s\(\S\)]*?```)", text)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\\\[([\s\S]*?)\\\]", r"\n$$\n\1\n$$\n", parts[i])
        parts[i] = re.sub(r"\\\((.*?)\\\)", r"$\1$", parts[i])
    return "".join(parts)

@st.cache_resource(show_spinner=False, max_entries=1)
def load_rust_studio_engine(bundle_path: str, tok_file: str, cores: int = 4):
    gc.collect()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_file)
    rt = VPLRustEngine(bundle_path, eps_gate=0.001, num_threads=cores)
    return rt, tok

def format_turn_delta(user_query: str, sys_msg: str, is_first_turn: bool, model_label: str) -> str:
    if "Devstral" in model_label or "Mistral" in model_label:
        if is_first_turn:
            return f"<s>[SYSTEM_PROMPT]{sys_msg}[/SYSTEM_PROMPT][INST]{user_query}[/INST]"
        return f"</s>[INST]{user_query}[/INST]"

    if "gpt-oss" in model_label:
        if is_first_turn:
            return (
                f"<|start|>system<|message|>{sys_msg}<|end|>"
                f"<|start|>user<|message|>{user_query}<|end|>"
                f"<|start|>assistant"
            )
        return (
            f"<|end|><|start|>user<|message|>{user_query}<|end|>"
            f"<|start|>assistant"
        )

    if is_first_turn:
        return (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{user_query}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    return (
        f"<|im_end|>\n"
        f"<|im_start|>user\n{user_query}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
def render_chat_tab(
    rt: VPLRustEngine,
    tok,
    model_label: str,
    max_toks: int,
    temp: float,
    sys_msg: str,
    ui_batch: int,
):
    st.session_state.setdefault("v4_history", [])
    for entry in st.session_state["v4_history"]:
        with st.chat_message(entry["role"]):
            st.markdown(normalize_latex(entry["content"]))
            if "telemetry" in entry:
                st.caption(entry["telemetry"])

    query = st.chat_input("Ask a math, coding, or engineering question...")
    if not query:
        return

    cache_pos = getattr(rt, "cache_pos", 0)
    is_first_turn = len(st.session_state["v4_history"]) == 0 or cache_pos == 0
    st.session_state["v4_history"].append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(normalize_latex(query))

    delta_text = format_turn_delta(query, sys_msg, is_first_turn, model_label)
    new_ids = tok.encode(delta_text).ids

    with st.chat_message("assistant"):
        box = st.empty()
        n_layers = rt.meta["n_layers"]
        out_ids, speed, prefill_ms, ctx_used, avg_layers = [], 0.0, 0.0, 0, float(n_layers)

        for idx, (tid, tps, pf_ms, c_pos, avg_l) in enumerate(
            rt.generate_stream(new_ids, max_new_tokens=max_toks, temperature=temp)
        ):
            out_ids.append(tid)
            speed, prefill_ms, ctx_used, avg_layers = tps, pf_ms, c_pos, avg_l
            if (idx + 1) % ui_batch == 0:
                partial = tok.decode(out_ids, skip_special_tokens=True)
                box.markdown(normalize_latex(partial) + " ▌")

        reply = tok.decode(out_ids, skip_special_tokens=True)
        box.markdown(normalize_latex(reply))

        saved_pct = max(0.0, (1.0 - (avg_layers / n_layers)) * 100.0)
        telemetry = (
            f"Rust AVX2 Q4_0 | {len(out_ids)} tok @ {speed:.2f} tok/s | "
            f"Avg Layers: {avg_layers:.1f}/{n_layers} ({saved_pct:.0f}% skipped) | "
            f"Prefill: {prefill_ms:.0f} ms | KV Cache: {ctx_used}/{rt.max_seq_len}"
        )
        st.caption(telemetry)
        st.session_state["v4_history"].append(
            {"role": "assistant", "content": reply, "telemetry": telemetry}
        )

def main():
    st.set_page_config(page_title="VPL-LLM v4 Studio (Rust Q4)", layout="wide")
    st.title("VPL-LLM v4 Studio: Rust AVX2 Q4_0 & Hardware Workbench")

    with st.sidebar:
        label = st.selectbox("Model Bundle", list(LOCAL_BUNDLES.keys()))
        bundle_dir = st.text_input("Bundle Path", LOCAL_BUNDLES[label])
        tok_path = st.text_input("Tokenizer JSON", f"{bundle_dir}/tokenizer.json")
        cores = st.slider("CPU Threads (i7-4870HQ = 4)", 1, 8, 4)
        gate_eps = st.number_input("C(x_t) Gate Epsilon", 0.0, 1.0, 0.20, step=0.02, format="%.4f")
        ui_batch = st.slider("UI Stream Batch (tokens)", 1, 8, 3)
        max_toks = st.slider("Max New Tokens", 32, 1024, 256)
        temp = st.slider("Temperature", 0.0, 1.5, 0.6)
        sys_msg = st.text_area(
            "System Prompt",
            "You are a concise coding, electronics, and math assistant. Format math equations in LaTeX using $...$ for inline and $$...$$ for display blocks.",
        )

        rt, tok = load_rust_studio_engine(bundle_dir, tok_path, cores)
        if hasattr(rt.rust_rt, "set_eps_gate"):
            rt.rust_rt.set_eps_gate(float(gate_eps))

        cache_pos = getattr(rt, "cache_pos", 0)
        max_seq = getattr(rt, "max_seq_len", 4096)
        st.progress(min(cache_pos / max_seq, 1.0), text=f"KV Cache: {cache_pos} / {max_seq} tokens")

        if st.button("Clear Chat & Reset KV-Cache", use_container_width=True):
            st.session_state["v4_history"] = []
            if hasattr(rt, "reset_cache"):
                rt.reset_cache()
            st.rerun()

    t1, t2 = st.tabs(["Rust Q4 Live Chat", "FP32 Tri-Backend Parity (v3)"])
    with t1:
        render_chat_tab(rt, tok, label, max_toks, temp, sys_msg, ui_batch)
    with t2:
        st.info("Run `streamlit run poc/vpl_llm_v3/app_v3.py` for 16x16 Verilog, ngspice & OpenQASM 3.0 checks.")

if __name__ == "__main__":
    main()

