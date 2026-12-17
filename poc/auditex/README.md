# AudiTeX: Hybrid Deterministic Graph + Local LLM LaTeX Math Auditor

**AudiTeX** (`poc/auditex`) is a local mathematical proof and structure auditor built on the **VPL-LLM v4** Rust AVX2/FMA inference stack (`vpl_core`). It audits long `.tex` manuscripts on 24 GB RAM systems using `gpt-oss-20b` (~16 GB RAM total) by pairing **deterministic Python graph extraction** with **plain-prose LLM mathematical review** inside a bounded `1,280`-token context window.

## Architecture

1. **Deterministic Graph & LaTeX Parser (`parser.py` & `graph.py`):**
   - Strips `%` comments and captures custom preamble macros (`\newcommand`, `\DeclareMathOperator`).
   - Deterministically indexes all `\section`/`\subsection` definitions, formal theorem/lemma blocks, display equations (`\[...\]`, `\begin{equation}`, `\begin{align}`), and `\ref`/`\eqref` dependency edges into `*_graph.json` in milliseconds—with zero LLM formatting drift.
   - Splits the document body along theorem/section boundaries (with automatic paragraph/line sub-splitting for oversized proofs) and filters out non-math prose sections.
2. **1-Hop Context Slicer (`graph.py`):**
   - Before auditing each math chunk, Python traverses 1 hop backward through `*_graph.json` from matched `\ref` tags and symbols to inject only relevant ancestor equations/definitions into the prompt.
3. **Plain-Prose Harmony Referee (`prompts.py`):**
   - Uses `gpt-oss-20b`'s native Harmony `final` channel (`app_v4.py` token IDs `200005..200008`, `temperature=0.65`) inside a `1,280`-token window (`--max-chars 1400 --max-tokens 250`) to produce concise, loop-free `[HIGH]`, `[MEDIUM]`, and `[LOW]` mathematical review bullets.
4. **Incremental & Resumable Runner (`run_auditex.py`):**
   - Resets `cache_pos = 0` per chunk, streams a live 25-token progress heartbeat, saves Markdown and JSON snapshots after every chunk, and supports resuming via `--start-chunk`.

## Directory Layout

```text
poc/auditex/
├── README.md             # Documentation & CLI usage
├── parser.py             # Deterministic graph builder, macro extractor & LaTeX sub-splitter
├── graph.py              # MathDependencyGraph (1-hop context slicer & cycle detector)
├── prompts.py            # Harmony plain-prose referee prompt & response cleaner
├── run_auditex.py        # Resumable CLI entrypoint wired to VPLRustEngine
├── loader/               # .safetensors -> .vplq4 quantizer
├── runtime/              # VPLRustEngine Python wrapper
└── vpl_core/             # Compiled Rust AVX2/FMA PyO3 extension
```

## Quick Start

From the repository root (`VPL/`), run:

```bash
python poc/auditex/run_auditex.py poc/auditex/paper_v13.tex \
  --model-dir ./models/gpt-oss-20b-vplq4 \
  --max-seq-len 1280 \
  --max-chars 1400 \
  --max-tokens 250
```

### Resuming an Interrupted Run

```bash
python poc/auditex/run_auditex.py poc/auditex/paper_v13.tex \
  --start-chunk 10 \
  --max-seq-len 1280 \
  --max-chars 1400 \
  --max-tokens 250
```

## Output Artifacts

- **`auditex_out/<paper>_audit.md`**: Triage summary (`HIGH` / `MEDIUM` / `LOW` counts), cycle alerts, and section-by-section plain-English mathematical review bullets.
- **`auditex_out/<paper>_graph.json`**: Deterministic JSON map of sections, equations, symbols, and `\ref` dependency edges.
