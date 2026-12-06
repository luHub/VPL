# Virtual Phase Logic (VPL) Spatial Computer & Embodied Swarm

A two-stage **Virtual Phase Logic (VPL) Spatial Computer** combining **time-multiplexed phase-folded hardware acceleration** with a **self-evolving, multimodal neuromorphic Swarm**:
* **Stage 1 (Real-Time Multimodal & Embodied Swarm Simulator):** An 80,000-neuron phase-folded recurrent cortex (`320,000` virtual states) featuring real-time mic/webcam perception, dual Wikipedia/Wiktionary curiosity, an emergent 3-formant stereo proto-language, an autonomous Rule-to-AST Python Code Forge, and a 3-node Embodied Robotics Swarm (`--node 1/2/3`).
* **Stage 2 (Synthesizable FPGA Hardware RTL):** Bit-accurate **Q8.8 fixed-point** Verilog modules targeting low-cost FPGAs (Artix-7 / Lattice ECP5 / Tang Nano 20K) with zero-overhead Dynamic Function Exchange (DFX) and Kalman state estimation.

---

## Core VPL Architecture

### 1. Hub-and-Spoke Spatial Topology & Master Phasor Clock
* **16-Subtick Phase Folding (`0..15`):** Folds physical DSPs, BRAMs, and synaptic connections across 16 orthogonal phase slices (`320,000` virtual neuron states from `80,000` active neurons) with deterministic sub-millisecond timing.
* **Control-Vector Collapse (\(c_T = 0\)):** Guarantees clean, zero-hang hardware state transitions and graceful shutdown across both simulation and FPGA fabric.
* **Star-Topology Workers:**
  * **Worker 1 (`80,000N` Recurrent Cortex):** Online Hebbian/Oja plasticity, neurogenesis (`+4,000N` steps), and REM sleep synaptic pruning.
  * **Worker 2 (`AssociativeMemoryBRAM`):** 512-slot orthogonal key-value attractor memory backed by non-volatile QSPI Flash.
  * **Worker 3 (DFX Hot-Swappable Co-Processor):** Dynamically reconfigures between `VOICE_FORMANT`, `ADAPTIVE_DENOISE`, `PHASOR_SYNTH`, and `CODE_FORGE` personas on `x_0` phase boundaries.

### 2. Emergent Stereo Proto-Language & Calligraphic Memory (`--node 1`)
* **3-Formant Stereo Vocal Synthesizer (`voice_synth.py`):** Articulates 40 distinct Consonant-Vowel (CV) syllables across 8 consonant onsets (`K, T, N, S, R, M, L, V`) and 5 resonant vowel formants (`/a/, /e/, /i/, /o/, /u/`) with spatial stereo panning (Node 1 Left, Node 2 Right, Node 3 Center) and Kalman surprise (\(e_t\)) pitch glides.
* **Self-Grounded Vocabulary & Recursive Thinking (`vpl_rule_feedback.py`):** Automatically binds coined proto-words (`NA-KU-SO`, `KI-VO-MI`) back into `vpl_swarm_rules.json` and `VPLConceptBinder` (`NA-KU-SO => KI-VO-MI => PATTERN_183`), while inking vector ideograms onto a live Calligraphic Scroll and Markdown journal.
* **Dual Wikipedia + Wiktionary Curiosity (`vpl_desktop_reader.py`):** Explores unexplored concepts during quiet periods—extracting encyclopedic prose from Wikipedia and dictionary definitions from Wiktionary, alongside local PDF (`READ`) and Python grammar (`LEARN_CODE`) ingestion.

### 3. Worker 3 Autonomous Rule-to-AST Code Forge (`vpl_code_forge.py`)
* **Trial-and-Error Python Synthesis:** Translates multi-hop rule chains directly into Python Abstract Syntax Tree (`ast`) expressions, executes up to 4 mutation trials in a sandboxed subprocess, persists verified skills in `spatial_computer/sim/learned_skills/`, or deletes broken scripts while recording `AVOID_<ERROR>` lessons.
* **Hot-Swappable Execution:** Any Swarm node can dynamically import and run verified skills (`RUN <TOPIC>`) on live 8D sensory vectors.

### 4. Multi-Node Darwinian Swarm & Embodied Robotics (`--node 2` & `--node 3`)
* **Autonomous Post-REM Mitosis (`vpl_mitosis.py`, `vpl_swarm.py`):** Clones and mutates `Gen N+1` child nodes (`--node 2`) over UDP (`127.0.0.1:50501..50504`) after REM dream cycles and promotes higher-fitness genomes across restarts (`vpl_swarm_gen.json`).
* **Self-Learning 2D Robotic Arm & Rover (`--node 3`, `vpl_robotics_sim.py`):** Acts as the Swarm's physical body—hot-loading Worker 3's top-scoring Python AST skills, driving a 2-link analytical Inverse Kinematics (IK) arm and autonomous rover toward target beacons, improving motor precision (`15% -> 98%`) via online reward learning (`vpl_node3_motor_memory.json`), and sending tactile capture feedback back to Node 1.

---

## Quick Start

### 1. Launch the 3-Node Embodied Swarm (Stage 1)
From the repository root:

```bash
# Terminal 1: Start Primary Sensory & Cognitive Brain (Node 1)
python -m spatial_computer.sim.main --node 1

# Terminal 2: Start Embodied 2D Robotic Arm & Rover Body (Node 3)
python -m spatial_computer.sim.main --node 3

# Optional: Run in bit-accurate Q8.8 fixed-point FPGA emulation mode
python -m spatial_computer.sim.main --node 1 --quantize q8.8
```

### 2. Interactive HUD Hotkeys & Terminal Commands

| Control / Command | Action |
| :--- | :--- |
| **`[SPACE]`** | Reinforce current sensory/text pattern into associative BRAM & boost vocal mastery |
| **`[D]`** | Enter forced REM Dream consolidation cycle |
| **`[G]`** or **`MITOSIS`** | Spawn mutated `Gen N+1` Swarm child node |
| **`[1]` / `[2]` / `[3]` / `[4]`** | Hot-swap Worker 3 persona (`VOICE_FORMANT`, `DENOISE`, `PHASOR_SYNTH`, `CODE_FORGE`) |
| **`CODE <TOPIC>`** / **`RUN <TOPIC>`** | Synthesize via 4 AST trials or execute a verified skill from `learned_skills/` |
| **`BIND <WORD>`** / **`A -> B`** | Bind webcam gesture/sound to `<WORD>` / teach symbolic inference rule |
| **`CURIOSITY`** / **`DEEP <url>`** | Trigger immediate Wikipedia/Wiktionary exploration or deep article ingestion |
| **`READ <file.pdf>`** / **`LEARN_CODE <file.py>`** | Stream sentences from PDF/text or extract Python AST grammar rules |
| **`RULES`** / **`SAVE`** / **`[X]`** | List learned rules / flush QSPI Flash checkpoint / erase Flash & reset to `GEN-1` |
| **Click on Node 3 Arena** | Place a new red `BEACON` target for Node 1's arm and rover to pursue |

---

## Repository Layout

```text
spatial_computer/
├── sim/                         # Stage 1 Real-Time Multimodal & Robotics Swarm Simulator
│   ├── main.py                  # Master 16-tick loop, HUD, camera & Swarm orchestrator
│   ├── hub_router.py            # 80,000N phase-folded cortex, BRAM, Q8.8 & Kalman observer
│   ├── voice_synth.py           # 3-formant stereo CV proto-language synthesizer
│   ├── vpl_code_forge.py        # Rule-to-AST trial-and-error Python synthesizer & sandbox
│   ├── vpl_robotics_sim.py      # Node 3 self-learning 2-link IK arm & rover simulator
│   ├── vpl_swarm.py             # Multi-node UDP Kuramoto phase-locking & genome promotion
│   ├── vpl_mitosis.py           # Autonomous post-REM cell division & Darwinian selection
│   ├── vpl_desktop_reader.py    # Dual Wikipedia/Wiktionary curiosity, PDF & code reader
│   ├── vpl_rule_feedback.py     # Multi-hop harmonic composition & recursive self-reflection
│   ├── vpl_binder.py            # Cross-modal Audio/Video/Text concept binder
│   ├── vpl_writer.py            # Calligraphic vector ideogram & Markdown journal writer
│   ├── flash_storage.py         # Crash-proof QSPI Flash, shared rules & GEN-N persistence
│   └── learned_skills/          # Persisted, sandbox-verified Python AST skills
└── rtl/                         # Stage 2 Synthesizable Q8.8 FPGA Verilog RTL
```

