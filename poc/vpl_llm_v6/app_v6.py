import gc
import re
import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poc.vpl_llm_v5.runtime.vpl_hybrid_engine import VPLHybridEngine

# (bundle_path, default_gpu_layers_for_4GB_VRAM)
LOCAL_BUNDLES = {
    "gpt-oss-20B (AVX2 MoE Q4 — 6.30 tok/s)": ("./models/gpt-oss-20b-vplq4", 0),
    "Qwen2.5-7B (Hybrid GPU+CPU Q4)": ("./models/qwen2.5-7b-vplq4", 22),
    "Devstral-24B (Hybrid GPU+CPU Q4)": ("./models/devstral-24b-vplq4", 10),
    "Qwen2.5-0.5B (AVX2 Q4 — 46.20 tok/s)": ("./models/qwen2.5-0.5b-vplq4", 0),
}

def normalize_latex(text: str) -> str:
    parts = re.split(r"(```[\s\(\S\)]*?```)", text)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\\\[([\s\S]*?)\\\]", r"\n$$\n\1\n$$\n", parts[i])
        parts[i] = re.sub(r"\\\((.*?)\\\)", r"$\1$", parts[i])
    return "".join(parts)

@st.cache_resource(show_spinner="Initializing VPL-v5 Hybrid Engine (GTX 980M + AVX2)...", max_entries=1)
def load_hybrid_studio_engine(bundle_path: str, tok_file: str, gpu_layers: int, cores: int = 4):
    gc.collect()
    rt = VPLHybridEngine(bundle_path, n_gpu_layers=gpu_layers, eps_gate=0.0, num_threads=cores)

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
    if "gpt-oss" in model_label:
        CHANNEL, START, END, MSG = 200005, 200006, 200007, 200008
        ids = []
        if is_first_turn:
            ids += [START] + tok.encode("system").ids + [MSG] + tok.encode(sys_msg).ids + [END]
        else:
            ids += [END]
        ids += [START] + tok.encode("user").ids + [MSG] + tok.encode(user_query).ids + [END]
        ids += [START] + tok.encode("assistant").ids
        if fast_direct:
            ids += [CHANNEL] + tok.encode("final").ids + [MSG]
        return ids

    if "Devstral" in model_label or "Mistral" in model_label:
        text = (
            f"<s>[SYSTEM_PROMPT]{sys_msg}[/SYSTEM_PROMPT][INST]{user_query}[/INST]"
            if is_first_turn
            else f"</s>[INST]{user_query}[/INST]"
        )
        return tok.encode(text).ids

    text = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{user_query}<|im_end|>\n<|im_start|>assistant\n"
        if is_first_turn
        else f"<|im_end|>\n<|im_start|>user\n{user_query}<|im_end|>\n<|im_start|>assistant\n"
    )
    return tok.encode(text).ids

def render_harmony_message(raw_text: str, is_streaming: bool = False):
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
    rt: VPLHybridEngine,
    tok,
    model_label: str,
    max_toks: int,
    temp: float,
    sys_msg: str,
    ui_batch: int,
    fast_direct: bool,
):
    st.session_state.setdefault("v5_history", [])
    for entry in st.session_state["v5_history"]:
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
    is_first_turn = len(st.session_state["v5_history"]) == 0 or cache_pos == 0
    st.session_state["v5_history"].append({"role": "user", "content": query})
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
            f"VPL-v5 ({rt.n_gpu_layers}/{n_layers} GPU + AVX2 FP16 KV) | {len(out_ids)} tok @ {speed:.2f} tok/s | "
            f"Avg Layers: {avg_layers:.1f}/{n_layers} ({saved_pct:.0f}% skipped) | "
            f"Prefill: {prefill_ms:.0f} ms | KV Cache: {ctx_used}/{rt.max_seq_len}"
        )
        st.caption(telemetry)
        st.session_state["v5_history"].append(
            {"role": "assistant", "content": reply, "telemetry": telemetry}
        )

def main():
    st.set_page_config(page_title="VPL-LLM v5 Studio (Hybrid GPU + AVX2)", layout="wide")
    st.title("VPL-LLM v5 Studio: Vulkan/wgpu GPU + Rust AVX2 Hybrid Runtime")

    with st.sidebar:
        label = st.selectbox("Model Bundle", list(LOCAL_BUNDLES.keys()))
        default_dir, default_gpu_layers = LOCAL_BUNDLES[label]
        bundle_dir = st.text_input("Bundle Path", default_dir)
        tok_path = st.text_input("Tokenizer JSON", f"{bundle_dir}/tokenizer.json")

        gpu_layers = st.slider(
            "GPU Offload Layers (4 GB VRAM Budget)",
            0,
            40,
            default_gpu_layers,
            help="0 = pure AVX2 CPU (fastest on gpt-oss-20B at 6.30 tok/s); >0 = offloads layers 0..N to GTX 980M GDDR5 VRAM.",
        )
        cores = st.slider("CPU Threads (i7-4870HQ = 4)", 1, 8, 4)

        fast_direct = st.toggle(
            "Fast Direct Answer (Skip Long Reasoning)",
            value=True,
            disabled="gpt-oss" not in label,
        )

        gate_eps = st.number_input("C(x_t) Gate Epsilon", 0.0, 1.0, 0.0, step=0.02, format="%.4f")
        ui_batch = st.slider("UI Stream Batch (tokens)", 1, 8, 3)
        max_toks = st.slider("Max New Tokens", 64, 1536, 768, step=64)
        temp = st.slider("Temperature", 0.0, 1.5, 0.4)
        sys_msg = st.text_area(
            "System Prompt",
            "You are a concise coding, electronics, and math assistant. Format math equations in LaTeX using $...$ for inline and $$...$$ for display blocks.",
        )

        rt, tok = load_hybrid_studio_engine(bundle_dir, tok_path, gpu_layers, cores)
        st.success(f"Active Runtime: **{rt.gpu_name}** ({rt.n_gpu_layers}/{rt.meta['n_layers']} layers in VRAM)")

        if hasattr(rt.rust_rt, "set_eps_gate"):
            rt.rust_rt.set_eps_gate(float(gate_eps))

        cache_pos = getattr(rt, "cache_pos", 0)
        max_seq = getattr(rt, "max_seq_len", 2048)
        st.progress(min(cache_pos / max_seq, 1.0), text=f"KV Cache: {cache_pos} / {max_seq} tokens")

        if st.button("Clear Chat & Reset KV-Cache", use_container_width=True):
            st.session_state["v5_history"] = []
            if hasattr(rt, "reset_cache"):
                rt.reset_cache()
            st.rerun()

    render_chat_tab(rt, tok, label, max_toks, temp, sys_msg, ui_batch, fast_direct)

if __name__ == "__main__":
    main()

