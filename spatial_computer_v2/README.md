# Virtual Phase Logic (VPL) Spatial Computer v2

A coupled **System 1 + System 2** neuromorphic simulator, model-free reinforcement-learning robotics testbed, and FPGA hardware design combining fast phase-folded fixed-point reflexes with slow symbolic reasoning, live English Q&A, and self-rewriting Python AST code synthesis.

## System Architecture

### Layer 1: Fast Reflexive Cortex (Sub-Millisecond / Q8.8)
* **16-Subtick Phase Folding:** Time-multiplexes 80,000 spiking neurons across 16 orthogonal phase slices (320,000 virtual states) with deterministic control-vector collapse (`c_T = 0`).
* **Associative BRAM & Flash:** 512-slot attractor memory backed by persistent local checkpoints (`vpl_qspi_flash_node*.npz`).
* **Stereo Proto-Speech (`voice_synth.py`):** 3-formant vocal synthesizer generating 40 consonant-vowel syllables (`MI-NE-RA`, `KE-VA-MA`) with Kalman surprise (`e_t`) pitch glides and zero-silence fallback.

### Layer 2: Deliberative Reasoning & Q&A (`vpl_layer2.py`)
* **Natural Language Q&A (`ASK <QUESTION>`) & Beam Search (`THINK <TOPIC>`):** Traverses 8-hop causal paths in the episodic knowledge graph and synthesizes English answers via an online 3-gram + Hebbian skip-weight model (`vpl_layer2_corpus.json`) with epistemic unknown-concept detection.
* **Offline Neural Voice (`Piper TTS`):** Speaks System 2 responses out loud using local neural ONNX voice models (`en_US-lessac-medium.onnx`) with `espeak-ng` fallback.
* **REM Policy Distillation (`[D]`):** Compresses slow multi-hop chains into 1-hop `Q8.8` fast rules (`vpl_layer2_q8_policy.json`) coupled directly into `HubStarRouter` on `x_0` phase boundaries.

### Meta-Evolving AST Code Forge (`vpl_code_forge.py`)
* **Self-Rewriting System 2 Policies:** Evolving `L2_SURPRISE_GATE` or `L2_GRAPH_SCORER` allows Worker 3 to dynamically govern System 2's attention threshold and beam-search scoring (`invoke_l2_policy`).
* **Hierarchical Reuse & Counterfactual Repair:** Composes verified skills in `learned_skills/`, diagnoses AST/runtime failures (`AVOID_<ERROR>`), and enforces fitness elitism.

### Embodied REINFORCE Robotics (`--node 3`, `vpl_robotics_sim.py`)
* **Model-Free Online Learning:** Drives a 2-link articulated arm and rover using Perturbation Policy Gradient (`REINFORCE` + eligibility traces) without hard-coded inverse kinematics, persisting learned motor weights in `vpl_node3_motor_memory.json`.

## Quick Start

From the repository root:

```bash
# Launch both Node 1 (Brain + System 2) and Node 3 (REINFORCE Robotics Arena)
./start_ep2_swarm.sh

# Or run Node 1 standalone in fixed-point Q8.8 FPGA emulation mode
python -m spatial_computer_v2.sim.main --node 1 --quantize q8.8
```

## Controls & Commands

* **`ASK <QUESTION>`**: Query the episodic graph and online English language model.
* **`THINK <TOPIC>`**: Run an 8-hop beam search and speak a generated English summary.
* **`CODE <TOPIC>` / `RUN <TOPIC>`**: Evolve a compositional AST skill (or `L2_*` meta-policy) and run verified skills.
* **`BIND <WORD>` / `A -> B`**: Link live sensory patterns to labels or teach causal edges.
* **`READ <FILE>` / `CURIOSITY`**: Ingest prose into the episodic graph and online language model.
* **`[SPACE]` / `[D]` / `[G]` / `[C]`**: Reinforce active pattern / Trigger REM distillation / Spawn mutated child node / Recalibrate mic noise floor.
* **`[1]–[4]`**: Hot-swap Worker 3 personas (`VOICE_FORMANT`, `ADAPTIVE_DENOISE`, `PHASOR_SYNTH`, `CODE_FORGE`).

## Project Files (`spatial_computer_v2/sim/`)

* `main.py` & `hub_router.py`: Master 16-subtick phase loop, Kalman observer, and System 2 `x_0` boundary router.
* `vpl_layer2.py`: System 2 beam search, online 3-gram/Hebbian Q&A, Piper TTS, and REM policy compiler.
* `vpl_code_forge.py`: Error-guided compositional AST synthesizer and sandbox runner.
* `vpl_robotics_sim.py`: Node 3 model-free REINFORCE 2-link arm and rover embodiment.
* `voice_synth.py`, `vpl_binder.py`, & `vpl_writer.py`: Stereo vocalizer, concept binder, and calligraphic scroll.
* `flash_storage.py` & `dream_engine.py`: Non-volatile state checkpoints and sleep pruning.

