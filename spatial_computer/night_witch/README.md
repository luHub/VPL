# NIGHTWITCH
**VPL // Autonomous Performance Auditor & Survival Gatekeeper**

> *"Trust nothing. Measure everything. Promote only what survives."*

**NIGHTWITCH** is an independent, headless offline auditing system for the **Virtual Phase Logic (VPL) Spatial Computer**. Grounded in the **Entropy Engine Framework (EEF v0.5)**, NIGHTWITCH decouples *creation and evolution* (VPL) from *adversarial verification and selection* (NIGHTWITCH).

While VPL generates proto-language, ingests curiosity, synthesizes Python AST skills, and mutates child nodes across its 16-subtick phase-folded cortex, NIGHTWITCH operates silently on saved checkpoints (`.npz` QSPI Flash images, `_rules.json` graphs, and `learned_skills/`) to prevent silent regressions, bloat, and catastrophic forgetting.

---

## Core Philosophy

1. **VPL creates and evolves. NIGHTWITCH questions and verifies.**
2. **Zero Real-Time Interference:** Runs completely offline and headless against serialized checkpoints—never stalling VPL's 16-tick Master Phasor Clock, stereo formant synthesis, or HDMI HUD.
3. **Metrics Are Sensors, Not Targets:** Procedural test generation prevents Darwinian mitosis (`vpl_mitosis.py`) from overfitting to static benchmarks.
4. **Survival Through Repurposing:** Rejected `Gen N+1` branches are not blindly erased; valid `AVOID_<ERROR>` lessons and verified AST skills are harvested and repurposed before the failed branch reaches End of Life.

---

## Architecture & Modules

```text
nightwitch/
├── __init__.py
├── cli.py          # Offline CLI entry point & audit orchestrator
├── probe.py        # Challenge the machine (headless VPL cortex & Q8.8 runner)
├── lab.py          # Generate experiments (procedural multi-hop, noise & AST suites)
├── metrics.py      # Measure performance (accuracy, sparsity, BRAM stocks & flows)
├── archive.py      # Preserve evidence (immutable lineage, skill repurposing & journals)
├── verdict.py      # Decide promotion or rejection (EEF decision economics & gating)
└── oracle.py       # Compare generations & detect regressions (Gen N vs Gen N+1)
```

### Module Breakdown
* **`nightwitch.probe` (Challenge the Machine):** Loads candidate `.npz` weights and `AssociativeMemoryBRAM` states into a headless `hub_router` instance. Injects multi-hop queries (`A => B => C`), noisy 8D sensory vectors, and Q8.8 fixed-point boundary tests without initializing GUI or audio hardware.
* **`nightwitch.lab` (Generate Experiments):** Procedurally synthesizes held-out inference chains, contradictory rule traps (to quarantine noisy Wikipedia curiosity), and unseen Python AST validation tasks.
* **`nightwitch.metrics` (Measure Performance):** Evaluates objective telemetry and EEF critical stocks: multi-hop reasoning accuracy, Node 3 IK/rover motor precision, BRAM slot utilization/collisions, synaptic sparsity, and Kalman surprise (`e_t`) calibration.
* **`nightwitch.oracle` (Compare Generations):** Runs side-by-side A/B evaluations between the current `champion/` (`Gen N`) and candidate (`Gen N+1` or `post_rem`), flagging lost bridge rules, accuracy drops, or unjustified neuron bloat (`+4,000N` neurogenesis).
* **`nightwitch.verdict` (Decide Promotion or Rejection):** Enforces EEF decision economics (`V(a) = B(a) − C(a) − R(a) − O(a)`) and damping rules. Issues a deterministic `verdict.json` (`PROMOTED` or `REJECTED`).
* **`nightwitch.archive` (Preserve Evidence):** Maintains the immutable evolutionary lineage, updates `champion/`, harvests reusable `learned_skills/` and `AVOID_<ERROR>` lessons from rejected candidates, and logs human-readable summaries to `audit_journal.md`.

---

## Entropy Engine (EEF v0.5) Enforcement

NIGHTWITCH translates Entropy Engine principles into concrete gating policies for VPL:

| EEF Principle | NIGHTWITCH Mechanism | VPL Rule Enforced |
| :--- | :--- | :--- |
| **Decision Economics**<br>`V(a) = B(a) − C(a) − R(a) − O(a)` | `verdict.py` | Candidate gains (**B**) must exceed compute/neuron cost (**C**), rule-loss risk (**R**), and BRAM slot opportunity cost (**O**). |
| **Sufficient Complexity** | `oracle.py` | Rejects `Gen N+1` checkpoints that add neurons or rules without a statistically significant gain over `Gen N`. |
| **Stocks, Flows & Rebalancing** | `metrics.py` | Protects minimum viable thresholds for free 512-slot BRAM capacity, core grounded rules, and synaptic sparsity after REM sleep. |
| **Dynamic Stability & Damping** | `verdict.py` | Prevents oscillatory mutations by requiring candidates to outperform the champion across multiple procedural seeds. |
| **Repurposing & End of Life** | `archive.py` | Extracts verified AST skills and `AVOID_<ERROR>` constraints from rejected checkpoints before retiring the branch. |

---

## Quick Start

### 1. Run an Offline Audit Manually
Evaluate a candidate checkpoint against the current champion:

```bash
python -m nightwitch.cli \
  --candidate spatial_computer/sim/staging/gen_15 \
  --champion nightwitch_store/champion \
  --out nightwitch_store/audits
```

### 2. Optional Q8.8 FPGA Bit-Accuracy Check
Verify that a promoted checkpoint does not overflow or degrade under Q8.8 fixed-point quantization before Verilog RTL synthesis:

```bash
python -m nightwitch.cli \
  --candidate nightwitch_store/champion \
  --quantize q8.8
```

---

## VPL Integration Hooks (File-Based Handoff)

Because NIGHTWITCH runs offline, VPL interacts with it strictly through atomic checkpoint exports:

1. **Darwinian Mitosis (`vpl_mitosis.py`):** When `[G]` or `MITOSIS` spawns `Gen N+1`, VPL writes its candidate snapshot to `staging/gen_N+1/` and triggers `nightwitch.cli` asynchronously. VPL promotes the genome on the next cycle only if `verdict.json` returns `"status": "PROMOTED"`.
2. **REM Dream Consolidation (`dream_engine.py`):** VPL snapshots `staging/pre_rem/` before synaptic pruning and `staging/post_rem/` afterward. If `nightwitch.oracle` detects catastrophic forgetting of multi-hop bridge rules, VPL rolls back to `pre_rem/`.
3. **Code Forge & Curiosity (`vpl_code_forge.py` / `vpl_desktop_reader.py`):** Newly forged skills in `learned_skills/` and newly ingested web rules remain quarantined until validated by `nightwitch.lab`.

---

## Outputs

Each audit produces two artifacts in `nightwitch_store/audits/<timestamp>_gen_N/`:
* **`verdict.json`**: Machine-readable telemetry, EEF `V(a)` breakdown, regression diffs, and final `PROMOTED` / `REJECTED` status.
* **`audit_journal.md`**: Append-only Markdown flight recorder summarizing what improved, what regressed, and what potential was repurposed.
