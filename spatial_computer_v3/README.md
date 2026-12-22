# Virtual Phase Logic (VPL) Spatial Computer v3 — Neuro-Symbolic & Self-Crystallizing Organism

A coupled **System 1 + System 2** neuromorphic simulator, model-free reinforcement-learning robotics testbed, and FPGA hardware design. Version 3 bridges **free-associative intuition** with **formal symbolic logic**, auditioning associative drafts against an episodic knowledge graph and automatically crystallizing high-scoring insights into permanent `A -> B` rules and `Q8.8` hardware reflexes.

## System Architecture

### Layer 1: Fast Reflexive Cortex (Sub-Millisecond / Q8.8)
* **16-Subtick Phase Folding:** Time-multiplexes 80,000 spiking neurons across 16 orthogonal phase slices (320,000 virtual states) with deterministic control-vector collapse (`c_T = 0`).
* **Associative BRAM & Flash:** 512-slot attractor memory backed by persistent local checkpoints (`vpl_qspi_flash_node*.npz`).
* **Stereo Proto-Speech (`voice_synth.py`):** 3-formant vocal synthesizer generating 40 consonant-vowel syllables (`TO-LI-LU`, `SE-SO-TO-VI`) with Kalman surprise (`e_t`) pitch glides and zero-silence fallback.

### Layer 2: Neuro-Symbolic Reasoner & Q&A (`vpl_layer2.py`)
* **4-Candidate Neuro-Symbolic Critic (`ASK <QUESTION>`):** Uses free association (online 3-gram + Hebbian skip-weights in `vpl_layer2_corpus.json`) as a creative scout to draft 4 candidate answers, then scores them against the symbolic knowledge graph to filter out drift before speaking.
* **Automatic Rule Crystallization:** High-scoring `ASK` answers (`fit >= 4.0`) automatically extract strong associative links and promote them into permanent `SEED -> CONCEPT` rules in the live knowledge graph (`[CRYSTALLIZED: A -> B]`).
* **Offline Neural Voice (`Piper TTS`):** Speaks System 2 responses out loud using local ONNX neural voice models (`en_US-lessac-medium.onnx`) with automatic `espeak-ng` fallback.
* **REM Sleep Policy Compiler (`[D]`):** Compresses multi-hop causal chains into 1-hop `Q8.8` fast rules (`vpl_layer2_q8_policy.json`) coupled directly into `HubStarRouter` on `x_0` phase boundaries.

### Meta-Evolving AST Code Forge (`vpl_code_forge.py`)
* **Self-Rewriting System 2 Policies:** Evolving `L2_SURPRISE_GATE` or `L2_GRAPH_SCORER` allows Worker 3 to dynamically govern System 2's attention threshold and beam-search scoring (`invoke_l2_policy`).
* **Hierarchical Reuse & Counterfactual Repair:** Composes verified skills in `learned_skills/`, diagnoses AST/runtime failures (`AVOID_<ERROR>`), and enforces fitness elitism.

### Embodied REINFORCE Robotics (`--node 3`, `vpl_robotics_sim.py`)
* **Model-Free Online Learning:** Drives a 2-link articulated arm and rover via Perturbation Policy Gradient (`REINFORCE` + eligibility traces) with zero hard-coded inverse kinematics, persisting learned motor weights in `vpl_node3_motor_memory.json`.

## Quick Start

From the repository root:

```bash
# Run primary cognitive node (System 1 + Neuro-Symbolic System 2)
python -m spatial_computer_v3.sim.main --node 1

# Run Node 3 embodied REINFORCE robotic arm & rover in a second terminal
python -m spatial_computer_v3.sim.main --node 3

# Run Node 1 in fixed-point Q8.8 FPGA emulation mode
python -m spatial_computer_v3.sim.main --node 1 --quantize q8.8
```

## Controls & Commands

* **`ASK <QUESTION>`**: Audition 4 neuro-symbolic answers, speak the winner via Piper TTS, and crystallize high-scoring `A -> B` rules.
* **`THINK <TOPIC>`**: Run an 8-hop beam search and speak a generated English summary.
* **`CODE <TOPIC>` / `RUN <TOPIC>`**: Evolve a compositional AST skill (or `L2_*` meta-policy) and run verified skills.
* **`READ <FILE>` / `CURIOSITY`**: Stream clean prose (`neuromorphic_mind.txt`, `bell_labs_song.txt`) into both Layer 1 and System 2.
* **`BIND <WORD>` / `A -> B`**: Link live sensory patterns to labels or teach explicit causal edges.
* **`[SPACE]` / `[D]` / `[G]` / `[C]`**: Reinforce active pattern / Trigger REM `Q8.8` distillation / Spawn mutated child node / Recalibrate mic noise floor.
* **`[1]–[4]`**: Hot-swap Worker 3 personas (`VOICE_FORMANT`, `ADAPTIVE_DENOISE`, `PHASOR_SYNTH`, `CODE_FORGE`).

## Project Files (`spatial_computer_v3/sim/`)

* `main.py` & `hub_router.py`: Master 16-subtick phase loop, Kalman observer, and System 2 `x_0` boundary router.
* `vpl_layer2.py`: Neuro-symbolic critic, automatic rule crystallizer, Piper TTS, and REM `Q8.8` policy compiler.
* `vpl_code_forge.py`: Error-guided compositional AST synthesizer and sandbox runner.
* `vpl_robotics_sim.py`: Node 3 model-free REINFORCE 2-link arm and rover embodiment.
* `voice_synth.py`, `vpl_binder.py`, & `vpl_writer.py`: Stereo vocalizer, concept binder, and calligraphic scroll.
* `flash_storage.py` & `dream_engine.py`: Non-volatile state checkpoints and sleep pruning.

