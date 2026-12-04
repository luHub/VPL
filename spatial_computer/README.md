# VPL Spatial Computer — Living Multi-FPGA Swarm & 80,000N Phasor Cortex

A real-time, self-organizing **Vector-Phasor Logic (VPL) Spatial Computer** simulator and hardware RTL blueprint. Driven by a complex Master Phasor Clock (\(\phi_{t+1} = e^{j 2\pi / 16}\phi_t\)), the system unifies **80,000 phase-folded neurons**, **multi-hop symbolic rule inference**, **multimodal Text + Audio + Video concept binding**, **autonomous REM dream consolidation**, **calligraphic ideogram writing**, and **Darwinian Swarm mitosis** across multi-node UDP clusters.

---

## Core Architecture

1. **Hub-and-Star Multi-FPGA Topology (`hub_router.py`)**
   * **Master Phasor Clock (`16` sub-ticks/cycle):** Synchronizes weight commits on phase zero-crossing (x₀) and drives a living harmonic **VPL Communication Glyph** on the HDMI HUD.
   * **Worker 1 (`80,000N` Rank-128 Reasoning Cortex):** Low-rank factorized recurrence (\(U \cdot (V \cdot h)\), rank `128`) across 4 phase-folded layers (`320,000` virtual states) with a persistent **Working-Memory Scratchpad (`WM`)** and 2-branch internal mental rollout simulator.
   * **Worker 2 (Meta-Hebbian Learner):** Computes bounded Hebbian plasticity updates on x₀ zero-crossings and stages them into double-buffered Shadow Weights.
   * **Worker 3 (Rolling DFX Reprogrammer):** Dynamically hot-swaps hardware personas (`VOICE_FORMANT`, `ADAPTIVE_DENOISE`, `PHASOR_SYNTH`) without halting the real-time clock.
   * **Kalman State Observer & 512-Slot Associative BRAM:** Tracks surprise residual (\(e_t\)), triggers structural neurogenesis, and stores up to `512` orthogonal sensory/symbolic prototypes.

2. **Multimodal Sensory & Symbolic Engine**
   * **Live Audio & Harmonic Lexicoms (`voice_synth.py`, `main.py`):** Captures 8-band microphone FFTs and speaks named or custom 3-note state lexicoms.
   * **Spatial Vision Socket (`vision_io.py`):** Splits webcam motion into 8 spatial channels (`V0`–`V7`) with live inferred text overlays rendered directly onto the video feed.
   * **Unified Text + Audio + Video Binder (`vpl_binder.py`):** Binds camera gestures and acoustic signatures to symbolic words (`BIND <WORD>`) so seeing a gesture triggers multi-hop text rule inference.
   * **Text, PDF, Web & Python Grammar Forager (`vpl_text_io.py`, `vpl_desktop_reader.py`):** Reads clipboard text, local `.txt`/`.md`/`.pdf` documents, live web pages (`FETCH` / `DEEP`), and `.py` source files (`LEARN_CODE`) to extract `X -> Y` rules automatically.
   * **Autonomous Curiosity Loop:** Detects unexplored leaf concepts in `rule_graph` during idle intervals and fetches relevant Wikipedia articles automatically.

3. **Sleep, Calligraphy & Evolutionary Swarm**
   * **Autonomous REM Dreaming (`dream_engine.py`):** During quiet periods (or `[D]`), replays stored memories through the cortex, prunes weak synapses, and compresses knowledge into non-volatile **QSPI Flash** (`.npz` + human-readable `_rules.json`).
   * **Calligraphic Ink Scroll & Journal (`vpl_writer.py`):** Draws phase-modulated vector ideograms onto the HUD scroll and logs every cognitive event to `vpl_journal_node*.md`.
   * **Multi-Node Swarm & Darwinian Mitosis (`vpl_swarm.py`, `vpl_mitosis.py`):** Phase-locks multiple nodes over UDP (`127.0.0.1:50501..50508`), shares memories and rules, spawns mutated `Gen N+1` children (`[G]` / `MITOSIS`), and promotes superior genomes across the Swarm.

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib opencv-python sounddevice pypdf
```
*(Optional on Linux for clipboard & PDF support: `sudo apt install xclip poppler-utils`)*

### 2. Launch Swarm Node 1
```bash
python -m spatial_computer.sim.main --node 1
```

### 3. Launch Additional Swarm Nodes (Optional)
Open a second terminal (or press **`G`** inside Node 1's HUD) to spawn a `GEN-2` child node:
```bash
python -m spatial_computer.sim.main --node 2
```

---

## HUD Keyboard Hotkeys (Focus the Matplotlib HUD Window)

| Key | Action |
| :--- | :--- |
| **`SPACE`** | Reinforce & ground current sensory/text state into BRAM + Working Memory |
| **`N`** | Manual Structural Neurogenesis (**`+4,000` neurons** up to `80,000N`) |
| **`G`** | **Darwinian Mitosis** — clone, mutate, and spawn a `Gen N+1` child Swarm node |
| **`D`** | Force an immediate **REM Dream Consolidation** cycle |
| **`1` / `2` / `3`** | Hot-swap Worker 3 persona (`VOICE_FORMANT` / `ADAPTIVE_DENOISE` / `PHASOR_SYNTH`) |
| **`A`** | Toggle autonomous Hebbian & structural self-adaptation (`ON` / `OFF`) |
| **`C`** | Recalibrate ambient microphone and camera noise floor |
| **`M`** | Mute / unmute audio lexicom speech |
| **`H`** | Inject a synthetic `"HELLO"` sensory burst |
| **`X`** | Erase non-volatile QSPI Flash, BRAM keys, and learned rules |
| **`Q` / `ESC`** | Save checkpoint and exit cleanly |

---

## CLI Commands (Type in Terminal & Press `Enter`)

| Command | Description |
| :--- | :--- |
| **`A -> B`** | Teach a symbolic inference rule (e.g., `STORM -> DANGER`), auto-synced across Swarm |
| **`<QUERY>`** | Query a concept (e.g., `STORM`) to trigger multi-hop inference (`A => B => C`) |
| **`BIND <WORD>`** | Bind live webcam gesture / audio state to `<WORD>` for cross-modal recognition |
| **`FETCH <url>`** | Read up to `50` clean `<p>` prose sentences from a webpage & auto-extract rules |
| **`DEEP <url>`** | Deep-read up to `120` sentences from an article at high speed (`0.25s` pace) |
| **`READ <file>`** | Stream up to `50` sentences from a local `.pdf`, `.txt`, `.md`, or `.py` file |
| **`LEARN_CODE <file.py>`** | Parse a Python file and extract class, inheritance, function, & import grammar rules |
| **`CURIOSITY`** / **`CURIOSITY OFF`** | Trigger or pause the autonomous Wikipedia curiosity loop |
| **`RULES`** | Print all learned rules in the live knowledge graph |
| **`SAVE`** | Immediately flush weights, BRAM keys, and rules to `.npz` Flash & `_rules.json` |
| **`MITOSIS`** | Trigger evolutionary mitosis (`Gen N+1`) directly from the terminal |

---

## Project Structure

```text
spatial_computer/
├── sim/
│   ├── main.py                 # Real-time 16-tick master loop & multimodal orchestrator
│   ├── hub_router.py           # 80,000N rank-128 cortex, Working Memory, Kalman & BRAM
│   ├── hud_display.py          # Zero-lag Matplotlib HDMI HUD & Calligraphic Ink Scroll
│   ├── vision_io.py            # 8-zone webcam motion intake & multimodal text overlay
│   ├── voice_synth.py          # VPL harmonic formant & state-vector lexicom synthesizer
│   ├── vpl_text_io.py          # Non-blocking CLI/inbox reader & multi-hop inference engine
│   ├── vpl_desktop_reader.py   # Clipboard, PDF, Web, Python grammar, & Curiosity forager
│   ├── vpl_binder.py           # Cross-modal Text <-> Audio <-> Video concept binder
│   ├── vpl_mitosis.py          # Darwinian fitness evaluator, mitosis & genome promotion
│   ├── vpl_swarm.py            # Multi-node UDP Kuramoto phase-locking & rule/memory mesh
│   ├── dream_engine.py         # Idle REM memory replay & synaptic pruning
│   ├── flash_storage.py        # Non-volatile QSPI Flash (.npz) & JSON rule persistence
│   └── vpl_writer.py           # Calligraphic ideogram generator & Markdown journaler
└── rtl/                        # Hardware Verilog modules for FPGA synthesis
```

