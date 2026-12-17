# Architectural Vision: Structured Local LLM Pipelines (AudiTeX & AudiDriver)

## Core Philosophy: The LLM as a Stateful Verifier, Not a Chatbot

Instead of treating a local LLM as an interactive chat assistant with a massive, fragile context window, these PoCs (**AudiTeX** and **AudiDriver**) treat the model as a **stateless logic kernel embedded inside a stateful, deterministic Python/Rust orchestrator**.

## System Architecture

```text
+-------------------------------------------------------------------+

|  Source Artifact (.tex manuscript OR drivers/staging/<dir> tree)  |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+

| 1. Structure-Aware Parser (Python)                                |
|    - Splits along semantic boundaries (\theorem, \proof, C funcs) |
|    - Extracts macros / header structs before main pass            |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+

| 2. External Dependency Graph (JSON DAG in RAM/Disk)               |
|    - Stores Definitions, Lemmas, Structs, Functions & Edges       |
|    - Runs exact checks in Python (cycle & orphan detection)       |
+-----------------+---------------------------------+---------------+
                  | (2-hop ancestor slice:          ^ (GRAPH_UPDATE

                  |  ~200-400 tokens)               |  JSON delta)
                  v                                 |
+-------------------------------------------------------------------+

| 3. Stateless Inference Kernel (VPLRustEngine / gpt-oss-20b)       |
|    - Resets KV cache (cache_pos = 0) per structural chunk         |
|    - <|channel|>analysis : Private step-by-step verification      |
|    - <|channel|>final    : Structured JSON + [HIGH/MED/LOW] audit |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+

| 4. Incremental Artifacts (Saved after every chunk)                |
|    - *_audit.md / *_explainer.md  (Human-readable triage report)  |
|    - *_graph.json                 (Reusable cross-audit map)      |
+-------------------------------------------------------------------+
```

## Key Design Pillars

### 1. Externalized Memory via Explicit Dependency Graphs
* **The Bottleneck:** On constrained local hardware (e.g., 24 GB RAM running a 20B MoE model like `gpt-oss-20b`), stuffing an entire LaTeX manuscript or Linux kernel driver directory into the KV cache degrades attention quality and exhausts memory.
* **The Solution:** Python maintains the global state outside the model in a lightweight **Directed Acyclic Graph (JSON)**. As the LLM processes each structural unit (a theorem block or C function), it extracts formal definitions, symbols, and dependency edges. For subsequent chunks, Python walks the graph backward (e.g., 2 hops) and injects **only the relevant ancestor context** (~200–400 tokens) into a freshly reset KV cache.

### 2. Domain-Specific Structural Decomposition
* **Documents are not flat text:** Arbitrary token chunking breaks mathematical proofs and C control flow.
* **Structure-aware parsing:** Python parses the artifact along its natural semantic boundaries—`\section` and `\begin{theorem}/\begin{proof}` blocks in LaTeX (`auditex`), or header structs and C functions across recursive directories in Linux drivers (`audidriver`).

### 3. Separating Chain-of-Thought Reasoning from Machine-Readable Contracts
* **Dual-channel execution:** Leveraging Harmony reasoning channels (`<|channel|>analysis` vs. `<|channel|>final`), the model is given room to verify multi-step algebra or pointer/locking lifecycles privately before emitting a strict, structured output contract (`GRAPH_UPDATE` JSON + confidence-tiered `HIGH` / `MEDIUM` / `LOW` findings).
* **Deterministic + Probabilistic Hybrid:** Python handles exact structural checks that LLMs are bad at (cycle detection in lemma dependencies, call-graph traversal, incremental checkpointing, and triage counting), while the LLM focuses strictly on local semantic and logical verification.

### 4. Reusable Cross-Artifact Verification
* By compiling raw source artifacts (`.tex` papers or `.c`/`.h` driver trees) into normalized JSON knowledge graphs first, the system enables **cross-modal auditing**—such as verifying whether a high-level "driver explainer" accurately reflects every core struct, locking invariant, and hardware path discovered in the underlying source code.
