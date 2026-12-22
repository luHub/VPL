# NIGHTWITCH
**VPL // Autonomous Performance Auditor, Memory Pruner & Survival Gatekeeper**

> *"Trust nothing. Measure everything. Promote only what survives."*

**NIGHTWITCH** (`spatial_computer/night_witch`) is an independent, headless offline auditing and memory-hygiene daemon for the **Virtual Phase Logic (VPL) Spatial Computer**. Grounded in the **Entropy Engine Framework (EEF v0.5)**, NIGHTWITCH decouples *generative evolution* (`spatial_computer/sim`) from *adversarial verification, pruning, and selection* (`spatial_computer/night_witch`).

While VPL coins proto-language, ingests Wikipedia/Wiktionary curiosity, synthesizes Python AST skills, and evolves child nodes across its 16-subtick phase-folded cortex, NIGHTWITCH runs silently on saved checkpoints (`vpl_qspi_flash_node{1,2,3}.npz`, `vpl_swarm_rules.json`, `vpl_qspi_flash_node*_rules.json`, `vpl_swarm_gen.json`, `vpl_node3_motor_memory.json`, and `learned_skills/`) to prevent catastrophic forgetting, synonym bloat, and fixed-point overflow.

---

## Core Philosophy

1. **VPL creates and evolves. NIGHTWITCH questions, prunes, and verifies.**
2. **Zero Real-Time Interference:** Runs completely offline and headless—never stalling VPL's 16-tick Master Phasor Clock, stereo formant voice synthesis, or HDMI HUD.
3. **Metrics Are Sensors, Not Targets:** Procedural 2,500-chain sweeps and noisy 8D sensory probes prevent Darwinian mitosis (`vpl_mitosis.py`) from overfitting to static benchmarks.
4. **Survival Through Repurposing:** Rejected `Gen N+1` branches are quarantined rather than blindly erased; valid `AVOID_<ERROR>` safety guardrails and verified Python AST skills are harvested into `champion/` before retiring the failed branch.

---

## Directory & Module Architecture

```text
spatial_computer/
├── sim/                            # Live VPL Spatial Computer simulator
└── night_witch/                    # Headless auditor & survival gatekeeper
    ├── __init__.py                 # Lazy package exports (run_audit)
    ├── cli.py                      # CLI orchestrator & --watch background daemon
    ├── archive.py                  # Multi-node .npz/JSON loader, promotion, rollback & usage ledger
    ├── lab.py                      # Procedural 2,500-chain & 8D sensory experiment generator
    ├── probe.py                    # Headless multi-hop, BRAM orthogonality, AST & Q8.8 challenger
    ├── metrics.py                  # Static EEF stocks & Q8.8 fixed-point bounds inspector
    ├── prune.py                    # Rule deduplicator, proto-alias capper, code-leak & BRAM cleaner
    ├── oracle.py                   # Gen N vs Gen N+1 regression & parameter-bloat detector
    ├── verdict.py                  # EEF decision economics V(a) = B(a) - C(a) - R(a) - O(a)
    ├── hook.py                     # Non-blocking background subprocess trigger with lockfile guard
    └── store/                      # Isolated runtime state (add to .gitignore)
        ├── champion/               # Verified Gen-N baseline ready for live sync or FPGA export
        ├── staging/                # Atomic snapshots copied from live sim/ before audit
        ├── rejected/               # Quarantined failed branches (post-repurposing)
        ├── audits/                 # Per-generation verdict.json telemetry reports
        ├── rule_usage.json         # Persistent rule hit & idle decay counters
        ├── audit_journal.md        # Human-readable Markdown evolutionary flight recorder
        └── nightwitch.log          # Background daemon execution log
```

---

## Entropy Engine (EEF v0.5) Enforcement

| EEF Principle | NIGHTWITCH Module | VPL Rule Enforced |
| :--- | :--- | :--- |
| **Hard Constraints & Viability** | `metrics.py` & `verdict.py` | Instant veto if `NaN`/`Inf` values or signed Q8.8 fixed-point overflows (`[-128.0, +127.996]`) occur. |
| **Decision Economics**<br>`V(a) = B(a) − C(a) − R(a) − O(a)` | `verdict.py` | Candidate gains (**B**: accuracy, motor precision, sparsity, grounded rules) must outweigh parameter growth cost (**C**), regression risk (**R**), and memory density opportunity cost (**O**). |
| **Sufficient Complexity & Hygiene** | `prune.py` & `oracle.py` | Strips self-loops, malformed JSON syntax, stopword hubs (`THE`, `AND`, `OF`), `LEARN_CODE` Python leaks (`WITH OPEN(`, `JSON.DUMP(`), redundant coined proto-word synonyms (`max_proto_aliases=3`), and collinear 512-slot BRAM rows (`cosine >= 0.995`) while protecting terminal sink nodes (`JUMP`). |
| **Dynamic Stability & Damping** | `verdict.py` | Prevents oscillatory mutations via damping thresholds and skips redundant writes when candidate and champion fingerprints match (`NO_CHANGE`). |
| **Survival Through Repurposing** | `archive.py` | Extracts verified `learned_skills/*.py` and `AVOID_<ERROR>` guardrails from rejected candidates into `champion/`. |

---

## CLI Usage & Workflows

Run all commands from the `VPL/` repository root:

### 1. Continuous Background Daemon (`--watch`)
Monitor live VPL QSPI Flash and rule files automatically, debouncing writes and auditing every new `SAVE`, REM dream, or promoted mitosis generation:

```bash
python -m spatial_computer.night_witch.cli --watch --quantize q8.8 --interval 5
```

### 2. One-Shot Live Snapshot Audit
Snapshot current live files in `spatial_computer/sim/`, run Q8.8 verification, and update `champion/` if promoted:

```bash
python -m spatial_computer.night_witch.cli --snapshot-live --quantize q8.8
```

### 3. Surgical Memory & Rule Pruning (`--prune --sync-live`)
*(Run while VPL is stopped so live RAM does not overwrite synced files.)*
Deduplicates repeated rules, caps redundant CV proto-word aliases, strips Python code/stopword noise, frees collinear BRAM slots, updates embedded `.npz` `rules_json`, verifies zero regressions, and writes the cleaned state back to `spatial_computer/sim/`:

```bash
python -m spatial_computer.night_witch.cli \
  --snapshot-live \
  --prune \
  --max-idle-cycles 10 \
  --quantize q8.8 \
  --sync-live
```

### 4. Manual Sync (`champion/` -> Live `sim/`)
Restore the verified `champion/` snapshot into `spatial_computer/sim/` at any time (while VPL is stopped):

```bash
python -c "from spatial_computer.night_witch import archive; print('Synced to:', archive.restore_champion_to_live())"
```

---

## Monitoring & Telemetry

* **Stream the Evolutionary Flight Recorder:**
  ```bash
  tail -f spatial_computer/night_witch/store/audit_journal.md
  ```
* **Inspect Latest Full `verdict.json` Report:**
  ```bash
  cat \$(ls -t spatial_computer/night_witch/store/audits/*/verdict.json | head -n 1)
  ```
* **Inspect Rule Hit & Decay Counters:**
  ```bash
  cat spatial_computer/night_witch/store/rule_usage.json
  ```

