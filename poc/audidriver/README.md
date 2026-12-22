# AudiDriver: Local Linux Driver Explorer & Defect Auditor

**AudiDriver** (`poc/audidriver`) is a local Linux kernel driver learning and code-review tool built on the **VPL-LLM v4** Rust AVX2/FMA inference stack (`vpl_core`). It recursively scans driver directories (such as `drivers/staging/<driver>/` or `drivers/net/wireless/realtek/rtw88/`), builds a deterministic C struct and call graph, and runs `gpt-oss-20b` in a bounded `1,024`-token window (~16 GB RAM total on a 24 GB machine).

## Architecture

1. **Recursive C & Header Scanner (`scanner.py`):**
   - Walks target directories recursively, capturing `Kconfig`, `Makefile`, `TODO`, and `README` metadata.
   - Deterministically extracts `struct` definitions, `#define` register bitmasks, C function signatures, and function-to-function call edges into `*_graph.json` in milliseconds.
   - Splits `.c` files at function boundaries (with automatic line-level sub-splitting for oversized functions) and optionally skips static register arrays (`--skip-tables`).
2. **1-Hop Subsystem Context Slicer (`graph.py`):**
   - Before analyzing each C function chunk, Python retrieves up to 3 referenced `struct` or callee definitions (~110 chars each) so `gpt-oss-20b` understands shared driver state without overflowing its sliding-window attention.
3. **Dual-Mode Harmony Engine (`prompts.py` & `run_audidriver.py`):**
   - Uses `gpt-oss-20b`'s native Harmony `final` channel (`200005..200008`, `temperature=0.65`) inside a tight `1,024`-token window (`--max-chars 1100 --max-tokens 190`) to avoid sliding-window drift.
   - **`--mode explain`:** Generates concise, plain-English walkthroughs covering lifecycle roles (`probe`, `init`, `remove`), hardware I/O, locking, and data structures.
   - **`--mode audit`:** Flags confidence-tiered **`[HIGH]`**, **`[MEDIUM]`**, and **`[LOW]`** kernel defects (missing error unwinding/`kfree`, unlocked shared struct access, unchecked `copy_from_user`, deprecated APIs) alongside any existing staging `TODO` list.
4. **Vim-Ready ASCII Tree Visualizer (`visualize_driver.py`):**
   - Renders `*_graph.json` into a console/Vim-friendly directory breakdown, struct usage map, and call hierarchy (`*_tree.txt`) with zero LLM overhead.

## Directory Layout

- `README.md` — Documentation & CLI usage
- `scanner.py` — Recursive directory walker, struct/macro extractor & C function splitter
- `graph.py` — `DriverDependencyGraph` (1-hop context slicer & call-cycle detector)
- `prompts.py` — Harmony plain-prose prompts (`explain` & `audit` modes)
- `run_audidriver.py` — Resumable CLI entrypoint wired to `VPLRustEngine`
- `visualize_driver.py` — Vim-ready ASCII directory, struct & call-graph renderer
- `loader/` — `.safetensors` -> `.vplq4` quantizer
- `runtime/` — `VPLRustEngine` Python wrapper
- `vpl_core/` — Compiled Rust AVX2/FMA PyO3 extension
