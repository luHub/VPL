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
    "gpt-oss-20B (Rust MoE Q4)": "./models/gpt-oss-20b-vplq4",
    "Qwen2.5-7B (Rust Q4)": "./models/qwen2.5-7b-vplq4",
    "Qwen2.5-0.5B (Rust Q4)": "./models/qwen2.5-0.5b-vplq4",
    "Devstral-24B (Rust Q4)": "./models/devstral-24b-vplq4",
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
    rt = VPLRustEngine(bundle_path, eps_gate=0.0, num_threads=cores)

    if Path(tok_file).exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_file)
    else:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")

        class TiktokenAdapter:
            def encode(self, text: str):
                class Res:
                    ids = enc.encode(text, allowed_special="all")
                return Res()

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return enc.decode([i for i in ids if i < 199998] if skip_special_tokens else ids)

        tok = TiktokenAdapter()

    return rt, tok

def encode_turn_ids(
    tok,
    user_query: str,
    sys_msg: str,
    is_first_turn: bool,
    model_label: str,
    fast_direct: bool = False,
) -> list[int]:
    """Encodes ONLY new turn tokens using exact special token IDs for Harmony, ChatML, or Mistral."""
    if "gpt-oss" in model_label:
        # OpenAI Harmony special token IDs:
        # <|channel|>=200005, <|start|>=200006, <|end|>=200007, <|message|>=200008
        CHANNEL, START, END, MSG = 200005, 200006, 200007, 200008
        ids = []
        if is_first_turn:
            ids += [START] + tok.encode("system").ids + [MSG] + tok.encode(sys_msg).ids + [END]
        else:
            ids += [END]
        ids += [START] + tok.encode("user").ids + [MSG] + tok.encode(user_query).ids + [END]
        ids += [START] + tok.encode("assistant").ids
        if fast_direct:
            # Skip internal analysis channel and jump directly to <|channel|>final<|message|>
            ids += [CHANNEL] + tok.encode("final").ids + [MSG]
        return ids

    if "Devstral" in model_label or "Mistral" in model_label:
        text = (
            f"<s>[SYSTEM_PROMPT]{sys_msg}[/SYSTEM_PROMPT][INST]{user_query}[/INST]"
            if is_first_turn
            else f"</s>[INST]{user_query}[/INST]"
        )
        return tok.encode(text).ids

    # Default ChatML (Qwen2.5 / Qwen3 / DeepSeek-R1)
    text = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{user_query}<|im_end|>\n<|im_start|>assistant\n"
        if is_first_turn
        else f"<|im_end|>\n<|im_start|>user\n{user_query}<|im_end|>\n<|im_start|>assistant\n"
    )
    return tok.encode(text).ids

def render_harmony_message(raw_text: str, is_streaming: bool = False):
    """Splits gpt-oss-20b analysis trace into a collapsible expander and renders final answer."""
    cursor = " ▌" if is_streaming else ""
    if "assistantfinal" in raw_text:
        thought, final = raw_text.split("assistantfinal", 1)
        thought = thought.removeprefix("analysis").strip()
        if thought:
            with st.expander("🧠 Reasoning Trace (Harmony Analysis)", expanded=False):
                st.markdown(normalize_latex(thought))
        st.markdown(normalize_latex(final.strip()) + cursor)
    elif raw_text.startswith("analysis"):
        with st.expander("🧠 Reasoning Trace (Thinking...)", expanded=True):
            st.markdown(normalize_latex(raw_text.removeprefix("analysis").strip()) + cursor)
    else:
        st.markdown(normalize_latex(raw_text.removeprefix("final").strip()) + cursor)

def render_chat_tab(
    rt: VPLRustEngine,
    tok,
    model_label: str,
    max_toks: int,
    temp: float,
    sys_msg: str,
    ui_batch: int,
    fast_direct: bool,
):
    st.session_state.setdefault("v4_history", [])
    for entry in st.session_state["v4_history"]:
        with st.chat_message(entry["role"]):
            if entry["role"] == "assistant":
                render_harmony_message(entry["content"], is_streaming=False)
            else:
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

    new_ids = encode_turn_ids(tok, query, sys_msg, is_first_turn, model_label, fast_direct=fast_direct)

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
                with box.container():
                    render_harmony_message(partial, is_streaming=True)

        reply = tok.decode(out_ids, skip_special_tokens=True)
        with box.container():
            render_harmony_message(reply, is_streaming=False)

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

        fast_direct = st.toggle(
            "Fast Direct Answer (Skip Long Reasoning)",
            value=True,
            disabled="gpt-oss" not in label,
            help="Appends <|channel|>final<|message|> so gpt-oss-20B answers immediately without a long analysis trace.",
        )

        gate_eps = st.number_input("C(x_t) Gate Epsilon", 0.0, 1.0, 0.0, step=0.02, format="%.4f")
        ui_batch = st.slider("UI Stream Batch (tokens)", 1, 8, 3)
        max_toks = st.slider("Max New Tokens", 64, 2048, 768, step=64)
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
        render_chat_tab(rt, tok, label, max_toks, temp, sys_msg, ui_batch, fast_direct)
    with t2:
        st.info("Run `streamlit run poc/vpl_llm_v3/app_v3.py` for 16x16 Verilog, ngspice & OpenQASM 3.0 checks.")

if __name__ == "__main__":
    main()

