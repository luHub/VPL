# VPL Spatial Computer: Self-Modeling Multi-FPGA Non-Von Neumann Architecture

An experimental, bio-inspired **Non-Von Neumann Spatial Computer** built on top of the [VPL (Vectorial Programming Language)](https://github.com) state-space formalism $P = (M, C, D, c_0, x_0)$.

Instead of fetching instructions sequentially from memory over a Program Counter (PC), this architecture compiles signal processing, control laws, associative memory, and neural networks directly into **counter-less physical circuits** synchronized by complex-plane **phasor clocks** ($\phi_{t+1} = e^{j 2\pi / N}\phi_t$)—and **dynamically rewires its own silicon** in milliseconds via a learned Neural Communicator.

---

## Core Architectural Philosophy

Traditional computers (Von Neumann CPUs/GPUs) keep hardware fixed and shuttle instructions and data through memory hierarchies. **VPL Spatial Computer** flips this paradigm:

1. **Zero Instruction Overhead:** Execution is governed by static wiring topology ($M$), piecewise-linear hyperplane guards ($C(x_t)$), and parallel block-diagonal datapaths ($D = \bigoplus_k D_k$).
2. **Morphing Silicon (Rolling Adaptation):** A central **Neural Communicator Hub** monitors environmental surprise and hot-swaps pre-compiled VPL bitstreams into worker FPGAs via ICAP or Slave SPI without dropping real-time I/O.
3. **Two-Speed Biological Plasticity:**
   * **Fast Learning ($\mu\text{s}$):** An **Actor $\leftrightarrow$ Learner** FPGA feedback loop continuously updates shadow weights ($\Delta W$) in real time.
   * **Structural Rewiring ($\text{ms}$):** The Hub Router flashes entirely new circuit topologies (`M, C, D`) into a rolling adaptive FPGA slot when regime shifts exceed local weight capacity.
4. **Control-Theoretic Self-Modeling:** A dedicated **State Observer FPGA** (Kalman/Luenberger) estimates both external world states and internal proprioceptive telemetry ($x_{\text{self}}$: die temperature, voltage rails, prediction residuals), quantifying "surprise" ($e_t = y_t - \hat{y}_t$) to drive autonomous agency.

---

## System Organs & Hardware Topology

The computer is organized into specialized hardware organs connected over a standardized **64-bit VPL Latent Socket ABI**:

| Organ | Biological Parallel | Hardware Role & VPL Mechanism |
| :--- | :--- | :--- |
| **Analog SPICE Front-End** | Retina & Cochlea | Continuous-time resistor crossbars ($G_{ij} = \lvert W_{ij} \rvert / R_{\text{ref}}$) and diode ReLU clamps filtering raw signals pre-ADC. |
| **Hub FPGA (Static Shell)** | Thalamus & Brainstem | Houses the **Global Gating MLP** $C(x_t)$, **Master Phasor Clock**, **Observability Surprise Gate**, **State Handover Buffer ($x_0$)**, and **Constant-Time Crypto (NTT/ChaCha20)**. |
| **Worker FPGA 1 (Actor)** | Sensory / Motor Cortex | Runs active VPL DSP + neural inference (`M, C, D`) with mutable Shadow Weight Banks. |
| **Worker FPGA 2 (Learner)** | Synaptic Plasticity Engine | Executes VPL backward passes / Hebbian updates ($\Delta W$) and streams weight deltas back to Worker 1. |
| **Worker FPGA 3 (Rolling Slot)** | Behavioral Mode Switcher | Hot-swappable silicon partition reflashed on the fly (e.g., noise suppression, terrain gait, wavelet zoom, or Mamba/SSM blocks). |
| **BRAM Memory Fabric FPGA** | Hippocampus | Phasor-indexed circular ring buffers (short-term temporal windows) and hyperplane associative key-value lookup (long-term recall). |
| **State Observer & MPC FPGAs** | Insular & Prefrontal Cortex | Kalman state estimation ($\hat{x}_t$), surprise detection ($e_t$), and fast-forward Model Predictive Control (MPC) horizon rollouts. |
| **Zero-Lag I/O Peripherals** | Senses & Actuators | PS/2 / Key-Matrix scanner, I2S microphone array & speaker DAC, MIPI camera, PWM motor actuators, and "racing-the-beam" HDMI HUD. |

---

## Real-Time Reflex Cascade (What Happens When You Say "Hello")

Unlike cloud voice assistants that buffer audio and wait for server round-trips, the VPL Spatial Computer responds in a continuous, sub-millisecond physical cascade:

1. **Phase 1 — Microsecond Wake-Up & Orienting ($< 1\text{ ms}$):**
   * Sound waves cross the Analog Front-End threshold ($\gamma_i = 1$), waking the Hub Router.
   * The State Observer's surprise residual ($e_t$) spikes on the zero-lag HDMI HUD while servo actuators orient toward the sound source.
2. **Phase 2 — Echo & Attention Adaptation ($1\text{–}10\text{ ms}$):**
   * Worker 1 extracts vocal pitch and formants via a multiplier-less VPL FFT.
   * The Phasor Oscillator emits a soft harmonic confirmation chime via the I2S speaker. If background noise is high, the Hub initiates a ~15 ms bitstream hot-swap on Worker 3 to load an adaptive noise filter.
3. **Phase 3 — Memory Recall or Curiosity Reflex ($10\text{–}50\text{ ms}$):**
   * **Recognized Pattern:** The BRAM Memory Fabric matches the latent voiceprint and triggers a learned greeting, visual glyph, or Mamba/SSM spoken response.
   * **Unfamiliar Pattern:** High surprise triggers Learner plasticity mode—emitting a rising two-tone questioning chime and prompting you on the HDMI HUD to ground the new pattern via keyboard reinforcement.

---

## Hardware Bill of Materials (BOM) Options

### Tier 1: Pure Non-Von Neumann Open-Source Cluster (~€175–€210)
*Zero CPUs anywhere on the board; 100% open-source toolchain (`Yosys` + `nextpnr`).*
* **1× Sipeed Tang Nano 20K (GW2AR-18):** Hub Router + BRAM Memory Fabric + Zero-Lag HDMI HUD + I2S Audio DAC (~€40–€50)
* **3× Sipeed Tang Nano 20K:** Reprogrammable Worker Cortex Nodes flashed over 4-wire Slave SPI in ~15 ms (~€90–€120)
* **Peripherals:** PS/2 Keyboard Adapter + INMP441 I2S MEMS Microphone + Dupont interconnects (~€35)

### Tier 2: Multimodal + Mamba/SSM Language Hybrid (~€465–€510)
*Adds 4 GB DDR4 for quantized Mamba/RWKV state-space language blocks, MIPI vision, and sub-3 ms DFX partial reconfiguration.*
* **1× AMD Kria KV260 Vision AI Starter Kit** + 12V 3A PSU (~€300)
* **3× Sipeed Tang Nano 20K** external Pmod worker nodes (~€105)
* **Digilent Pmod I2S2** audio interface + **IMX219 MIPI Camera** + Analog SPICE breadboard front-end (~€75)

---

## Repository & Simulator Roadmap

Before flashing physical FPGA hardware, the architecture is validated in three stages:

* [ ] **Stage 1 — Interactive Python Behavioral Simulator (`vpl_spatial_sim/`):**
  Cycle-accurate emulation using your laptop's real microphone, keyboard, speakers, and screen. Models `M, C, D` state evolution, Kalman Observer surprise ($e_t$), Actor $\leftrightarrow$ Learner $\Delta W$ updates, and 15 ms Worker 3 bitstream flashing.
* [ ] **Stage 2 — Synthesizable Verilog RTL & Verilator Emulation:**
  Counter-less Verilog for the Hub Star Router, serialized 64-bit VPL Latent Socket, Master Phasor Clock, Slave SPI Bitstream Programmer, and virtual HDMI scanline generator.
* [ ] **Stage 3 — Physical Multi-FPGA Bring-Up:**
  Incremental hardware deployment starting with Hub + HDMI + Keyboard + 1 Worker, scaling to the full 3-Worker self-modeling cluster.

---

## References
* Base Compiler & State-Space IR: [luHub/VPL](https://github.com)

