import argparse
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer

AUDIDRIVER_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(AUDIDRIVER_ROOT))
sys.path.insert(0, str(AUDIDRIVER_ROOT / "runtime"))

from vpl_rust_engine import VPLRustEngine
from graph import DriverDependencyGraph
from prompts import encode_driver_prompt, parse_driver_response
from scanner import scan_driver_directory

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
        description="AudiDriver: Recursive Linux Driver Explainer & Auditor on VPL-LLM v4"
    )
    ap.add_argument("driver_dir", help="Path to target driver directory")
    ap.add_argument("--mode", choices=["explain", "audit"], default="explain")
    ap.add_argument("--model-dir", default="./models/gpt-oss-20b-vplq4")
    ap.add_argument("--out-dir", default="./audidriver_out")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=1280)
    ap.add_argument("--max-chars", type=int, default=1400)
    ap.add_argument("--max-tokens", type=int, default=250)
    ap.add_argument("--start-chunk", type=int, default=1)
    ap.add_argument("--skip-tables", action="store_true", help="Skip static *_table.c register arrays")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    driver_name = Path(args.driver_dir).resolve().name

    report_path = out_dir / f"{driver_name}_{args.mode}.md"
    graph_path = out_dir / f"{driver_name}_graph.json"

    meta_docs, det_nodes, chunks = scan_driver_directory(args.driver_dir, max_chars=args.max_chars)
    if args.skip_tables:
        chunks = [c for c in chunks if not c["file"].endswith("_table.c")]

    graph = DriverDependencyGraph(str(graph_path))
    graph.set_metadata(meta_docs)
    graph.add_nodes(det_nodes)
    cycles = graph.find_cycles()

    print(
        f"[AudiDriver] Scanned '{driver_name}' ({args.mode} mode): "
        f"{len(chunks)} C function chunks, {len(graph.nodes)} structs/headers/funcs indexed."
    )
    if "TODO" in meta_docs:
        print(f"[AudiDriver] Found staging TODO file ({len(meta_docs['TODO'].splitlines())} lines).")

    print(f"[AudiDriver] Loading {args.model_dir} (threads={args.threads}, max_seq_len={args.max_seq_len}, eps_gate=0.0)...")
    t_load = time.time()
    tokenizer = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    engine = VPLRustEngine(
        vplq4_dir=args.model_dir,
        max_seq_len=args.max_seq_len,
        eps_gate=0.0,
        num_threads=args.threads,
    )
    print(f"[AudiDriver] Engine ready in {time.time() - t_load:.1f}s.\n")

    sections_md = []
    if args.start_chunk > 1 and report_path.exists():
        existing = report_path.read_text(encoding="utf-8")
        parts = existing.split("---\n", 1)
        if len(parts) > 1:
            sections_md.append(parts[1].strip() + "\n")

    counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    current_file = ""

    for idx in range(args.start_chunk, len(chunks) + 1):
        chunk = chunks[idx - 1]
        t0 = time.time()
        ctx_slice = graph.build_context_slice(chunk["code"], max_items=3)
        prompt_ids = encode_driver_prompt(
            tokenizer, args.mode, ctx_slice, chunk["file"], chunk["func"], chunk["code"], idx, len(chunks)
        )

        print(f"[{idx}/{len(chunks)}] {args.mode.capitalize()} '{chunk['file']}::{chunk['func']}'...")

        raw_out, tps, prompt_toks = run_engine_turn(
            engine=engine,
            tokenizer=tokenizer,
            prompt_ids=prompt_ids,
            max_new_tokens=args.max_tokens,
            temperature=0.65,
        )

        result_md = parse_driver_response(raw_out, args.mode)
        dt = time.time() - t0
        print(f"       -> Done in {dt:.1f}s ({tps:.2f} tok/s, prompt={prompt_toks} tok)")

        if chunk["file"] != current_file:
            current_file = chunk["file"]
            sections_md.append(f"## File: `{current_file}`\n")

        sections_md.append(f"### {idx}. `{chunk['func']}`\n\n{result_md}\n")

        full_body = "\n".join(sections_md)
        header = [
            f"# AudiDriver Report ({args.mode.upper()}): `{driver_name}`\n",
            f"- **Indexed Symbols (Structs/Headers/Funcs):** `{len(graph.nodes)}` | **Recursive Call Cycles:** `{len(cycles)}`",
        ]
        if args.mode == "audit":
            for lvl in counts:
                counts[lvl] = full_body.count(f"[{lvl}]")
            header.append(f"- **Triage Summary:** `{counts['HIGH']} HIGH` | `{counts['MEDIUM']} MEDIUM` | `{counts['LOW']} LOW`")
        if "TODO" in meta_docs:
            header.append("\n### Existing Staging `TODO`\n```text\n" + meta_docs["TODO"].strip() + "\n```")
        header.append("\n---\n")

        report_path.write_text("\n".join(header) + full_body, encoding="utf-8")

    print(f"\n[AudiDriver] Finished! Report: {report_path} | Graph: {graph_path}")

if __name__ == "__main__":
    main()
