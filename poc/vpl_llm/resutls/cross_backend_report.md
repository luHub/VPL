# Phase 4: Cross-Backend Validation Report (`y = Wx + b`)

**Experiment:** VPL-LLM Proof of Concept  
**Location:** `poc/vpl_llm/results/cross_backend_report.md`  
**Status:** Validated (All Backends Passing)

---

## 1. Objective & Hypothesis Verification

This report documents the empirical cross-backend validation of the foundational linear transformation:

$$y = Wx + b$$

with deterministic parameters:

$$W = \begin{bmatrix} 2.0 & -1.5 \\ 0.5 & 3.0 \end{bmatrix}, \quad x = \begin{bmatrix} 1.0 \\ 2.0 \end{bmatrix}, \quad b = \begin{bmatrix} 1.0 \\ -0.5 \end{bmatrix} \implies y_{\text{exact}} = \begin{bmatrix} 0.0 \\ 6.0 \end{bmatrix}$$

**Hypothesis Confirmed:** A single computational representation authored in **VPL** (`matrix_vector.json`) was compiled and executed across **Software (`VEM`)**, **Digital Hardware (`Verilog`)**, and **Analog Hardware (`ngspice`)** without modifying the source computational semantics.

---

## 2. Quantitative Cross-Backend Comparison

| Execution Backend | Representation / Encoding | Output $y_0$ | Output $y_1$ | Max Absolute Error | Acceptance Bound | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Python / NumPy Reference** | IEEE-754 `float64` | `0.000000` | `6.000000` | `0.00e+00` *(Baseline)* | — | **PASS** |
| **VEM Software Simulator** | Sparse Algebraic Evolution ($V_{t+1} = M_{\text{full}} V_t + c_{\text{full}}$) | `0.000000` | `6.000000` | `0.00e+00` | `<= 1.00e-10` | **PASS** |
| **Digital RTL (`iverilog`)** | Signed 16-bit Fixed-Point (`Q8.8`, 32-bit MAC) | `0.000000` | `6.000000` | `0.00e+00` | `<= 3.91e-03` (1 LSB) | **PASS** |
| **Analog Circuit (`ngspice`)** | Differential Conductance Crossbar ($V_{\text{unit}} = 0.1\text{ V}$, $R_{\text{unit}} = 10\text{ k}\Omega$) | `1.015e-08` | `5.999973` | `2.70e-05` | `<= 1.00e-04` | **PASS** |

---

## 3. Backend-Specific Error & Trade-Off Analysis

### 3.1 Software Simulation (`VEM`)
* **Mechanism:** Expands the VPL control-data tuple into a composite affine state operator $V_{t+1} = M_{\text{full}} V_t + c_{\text{full}}$ with explicit control transitions (`c_init` $\rightarrow$ `c_exec` $\rightarrow$ `c_halt`).
* **Precision & Scaling:** Achieves full 64-bit IEEE-754 floating-point fidelity. When backed by SciPy CSR sparse matrices, VEM scales cleanly to `4,096 × 256` vocabulary projection layers (`1,048,834` non-zero entries) with machine-epsilon parity (`<= 4.44e-16`).

### 3.2 Digital Hardware (`Verilog` / Icarus Verilog)
* **Mechanism:** Lowers `hardware_ir.json` into a finite-state machine (`S_IDLE` $\rightarrow$ `S_COMPUTE` $\rightarrow$ `S_HALT`) driving Q8.8 signed multipliers and 32-bit intermediate accumulators (`acc[23:8]`).
* **Precision & Scaling:** Exact integer representation of `2.0`, `-1.5`, `0.5`, `3.0`, `1.0`, and `-0.5` yields zero quantization error (`0.00e+00`) on the baseline vector. For arbitrary irrational weights, worst-case truncation/rounding error is strictly bounded by $1\text{ LSB} = 2^{-8} \approx 0.00390625$.

### 3.3 Analog Hardware (`ngspice` Differential Crossbar)
* **Mechanism:** Encodes inputs as differential voltages ($V_{xp} = +0.1x\text{ V}$, $V_{xn} = -0.1x\text{ V}$), maps signed weights onto differential resistor pairs ($R_{gp}, R_{gn}$) feeding virtual-ground summing nodes (`sum_r`), injects DC bias currents $I_{b,r} = b_r \cdot V_{\text{unit}} \cdot G_{\text{unit}}$, and converts summed currents back to voltage via a transimpedance amplifier ($R_{fb} = 10\text{ k}\Omega$).
* **Physical Non-Idealities Observed:**
  * Measured readout voltages were $V(y_0) = 1.014995 \times 10^{-9}\text{ V}$ and $V(y_1) = 0.5999973\text{ V}$.
  * The tiny residual error of $2.70 \times 10^{-5}$ (`0.00045%` relative error on $y_1 = 6.0$) arises directly from physical circuit parameters: finite op-amp open-loop gain ($A_{OL} = 10^6$) leaving a microvolt virtual-ground offset at `sum_r`, combined with finite off-state resistance ($R_{\text{off}} = 1\text{ T}\Omega$).

---

## 4. Conclusion

All three backends preserve the computational semantics defined in VPL within their respective numerical and physical tolerances, validating the core premise of hardware-independent execution.
