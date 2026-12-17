import argparse
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer

AUDITEX_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(AUDITEX_ROOT))
sys.path.insert(0, str(AUDITEX_ROOT / "runtime"))

from vpl_rust_engine import VPLRustEngine
from graph import MathDependencyGraph
from parser import parse_tex_document
from prompts import encode_harmony_audit, parse_audit_response

def run_engine_turn(
    engine: VPLRustEngine,
    tokenizer: Tokenizer,
    prompt_ids: list[int],
    max_new_tokens: int = 250,
    temperature: float = 0.65,
) -> tuple[str, float, int]:
    engine.reset_cache()

    if len(prompt_ids) > engine.max_seq_len - 180:
        prompt_ids = prompt_ids[: engine.max_seq_len - 180]
    available = engine.max_seq_len - len(prompt_ids) - 16
    gen_budget = min(max_new_tokens, available)

    eos_ids = {151643, 151645, 200002, 200005, 200007, 200012, 199999, 2}
    out_ids: list[int] = []
    last_tps = 0.0

    for next_id, tps, _prefill_ms, _cache_pos, _avg_layers in engine.generate_stream(
        new_prompt_ids=prompt_ids,
        max_new_tokens=gen_budget,
        temperature=temperature,
        top_p=0.9,
        eos_token_ids=eos_ids,
    ):
        last_tps = tps
        if next_id in eos_ids:
            break
        out_ids.append(next_id)
        if len(out_ids) % 25 == 0:
            print(f"\r       ... {len(out_ids)} tok ({last_tps:.2f} tok/s)", end="", flush=True)

    if out_ids:
        print("\r" + " " * 45 + "\r", end="", flush=True)

    decoded = tokenizer.decode(out_ids, skip_special_tokens=True)
    return decoded, last_tps, len(prompt_ids)

def main():
    ap = argparse.ArgumentParser(
        description="AudiTeX: Hybrid Deterministic Graph + Plain-Prose gpt-oss-20b Math Auditor"
    )
    ap.add_argument("tex_file", help="Path to target .tex file")
    ap.add_argument("--model-dir", default="./models/gpt-oss-20b-vplq4")
    ap.add_argument("--out-dir", default="./auditex_out")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=1280)
    ap.add_argument("--max-chars", type=int, default=1400)
    ap.add_argument("--max-tokens", type=int, default=250)
    ap.add_argument("--start-chunk", type=int, default=1)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.tex_file).stem

    report_path = out_dir / f"{stem}_audit.md"
    graph_path = out_dir / f"{stem}_graph.json"

    macros, det_nodes, raw_chunks = parse_tex_document(args.tex_file, max_chars=args.max_chars)
    chunks = [c for c in raw_chunks if c["title"].strip().lower() not in {"references", "bibliography"}]

    graph = MathDependencyGraph(str(graph_path))
    graph.set_macros(macros)
    graph.add_nodes(det_nodes)
    cycles = graph.find_cycles()

    print(
        f"[AudiTeX] Parsed '{args.tex_file}': {len(chunks)} math chunks, "
        f"{len(graph.nodes)} graph nodes extracted deterministically, {len(cycles)} cycles."
    )
    print(f"[AudiTeX] Loading {args.model_dir} (threads={args.threads}, max_seq_len={args.max_seq_len}, eps_gate=0.0)...")

    t_load = time.time()
    tokenizer = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    engine = VPLRustEngine(
        vplq4_dir=args.model_dir,
        max_seq_len=args.max_seq_len,
        eps_gate=0.0,
        num_threads=args.threads,
    )
    print(f"[AudiTeX] Engine ready in {time.time() - t_load:.1f}s.\n")

    sections_md = []
    if args.start_chunk > 1 and report_path.exists():
        existing = report_path.read_text(encoding="utf-8")
        parts = existing.split("---\n", 1)
        if len(parts) > 1:
            sections_md.append(parts[1].strip() + "\n")

    counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}

    for idx in range(args.start_chunk, len(chunks) + 1):
        chunk = chunks[idx - 1]
        t0 = time.time()
        ctx_slice = graph.build_context_slice(chunk["tex"], max_hops=1)
        prompt_ids = encode_harmony_audit(
            tokenizer, ctx_slice, chunk["title"], chunk["tex"], idx, len(chunks)
        )

        print(f"[{idx}/{len(chunks)}] Auditing '{chunk['title']}'...")

        raw_out, tps, prompt_toks = run_engine_turn(
            engine=engine,
            tokenizer=tokenizer,
            prompt_ids=prompt_ids,
            max_new_tokens=args.max_tokens,
            temperature=0.65,
        )

        findings = parse_audit_response(raw_out)
        dt = time.time() - t0
        print(f"       -> Done in {dt:.1f}s ({tps:.2f} tok/s, prompt={prompt_toks} tok)")

        sections_md.append(f"## {idx}. {chunk['title']}\n\n{findings}\n")

        full_body = "\n".join(sections_md)
        for lvl in counts:
            counts[lvl] = full_body.count(f"[{lvl}]")

        header = [
            f"# AudiTeX Structural Report: `{Path(args.tex_file).name}`\n",
            f"- **Triage Summary:** `{counts['HIGH']} HIGH` | `{counts['MEDIUM']} MEDIUM` | `{counts['LOW']} LOW`",
            f"- **Deterministic Graph Nodes:** `{len(graph.nodes)}` | **Circular Dependencies:** `{len(cycles)}`\n",
        ]
        if cycles:
            header.append(f"> **Cycle Alert:** Detected circular reasoning chains: `{cycles}`\n")
        header.append("---\n")
        report_path.write_text("\n".join(header) + full_body, encoding="utf-8")

    print(f"\n[AudiTeX] Finished! Report: {report_path} | Graph: {graph_path}")

if __name__ == "__main__":
    main()
