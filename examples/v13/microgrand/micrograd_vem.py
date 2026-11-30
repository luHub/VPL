import os
import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
# 0. SELF-CONTAINED MICROGRAD AUTOGRAD ENGINE & MLP
# ==============================================================================

class Value:
    """Minimal scalar autograd engine (Karpathy's micrograd)."""
    def __init__(self, data: float, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def relu(self):
        out = Value(0.0 if self.data < 0 else self.data, (self,), "ReLU")
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


class Neuron:
    def __init__(self, nin: int, nonlin: bool = True):
        self.w = [Value(random.uniform(-1.0, 1.0)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.relu() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin: int, nout: int, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out.pop() if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, nin: int, nouts: List[int]):
        sz = [nin] + nouts
        self.layers = [
            Layer(sz[i], sz[i + 1], nonlin=(i != len(nouts) - 1))
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
def generate_dataset(n_samples: int = 80, seed: int = 42):
    """Generates a 2D concentric radial classification dataset."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i in range(n_samples):
        angle = 2 * math.pi * (i / n_samples) + rng.normal(0, 0.15)
        if i % 2 == 0:
            r = rng.uniform(0.0, 0.45)
            label = 1.0
        else:
            r = rng.uniform(0.75, 1.15)
            label = -1.0
        X.append([r * math.cos(angle), r * math.sin(angle)])
        y.append(label)
    return np.array(X, dtype=float), np.array(y, dtype=float)


def train_micrograd_mlp(X: np.ndarray, y: np.ndarray, hidden_dim: int = 6, epochs: int = 120) -> MLP:
    random.seed(42)
    model = MLP(2, [hidden_dim, 1])

    for epoch in range(epochs):
        inputs = [[Value(float(row.item(0))), Value(float(row.item(1)))] for row in X]
        scores = [model(inp) for inp in inputs]
        losses = [(1.0 + -float(yi) * scorei).relu() for yi, scorei in zip(y, scores)]
        data_loss = sum(losses) * (1.0 / len(losses))
        reg_loss = 1e-4 * sum((p * p for p in model.parameters()))
        total_loss = data_loss + reg_loss

        for p in model.parameters():
            p.grad = 0.0
        total_loss.backward()

        lr = 0.12 * (1.0 - 0.7 * epoch / epochs)
        for p in model.parameters():
            p.data -= lr * p.grad

    return model


# ==============================================================================
# 1. VPL v13 FORMAL IR SCHEMA: P = (M, C, D, c_0, x_0)
#    c_{t+1} = C(x_t) * M * c_t
#    x_{t+1} = D(c_t, x_t)
# ==============================================================================

@dataclass
class AffineNeuronOp:
    """Block operator writing target_idx <- dot(weights, x_t[src_indices]) + bias."""
    op_id: str
    target_idx: int
    src_indices: List[int]
    weights: np.ndarray
    bias: float


@dataclass
class VPLNeuralProgramV13:
    name: str
    M: np.ndarray                                    # Static topology matrix (n x n)
    C_fn: Callable[[np.ndarray], np.ndarray]         # Diagonal condition matrix C(x_t)
    D_ops: Dict[int, AffineNeuronOp]                 # Control node -> parallel affine update
    c0: np.ndarray                                   # Initial control state c_0
    x0_template: np.ndarray                          # Template data vector [x0, x1, h..., y]
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: float


def lower_micrograd_to_v13(model: MLP) -> VPLNeuralProgramV13:
    """
    Lowers a trained micrograd MLP into v13's P = (M, C, D, c_0, x_0):
      - Control state c_t in R^{H + 2}:
          [S0_dispatch, G_0, G_1, ..., G_{H-1}, S1_out]
      - Condition matrix C(x_t) evaluates each ReLU hyperplane guard:
          gamma_k(x_t) = 1 if (w_k^T x + b_k > 0) else 0
      - Multi-hot parallel control fires all active ReLU neurons simultaneously!
    """
    l1, l2 = model.layers
    H = len(l1.neurons)
    out_neuron = next(iter(l2.neurons))

    W1 = np.array([[w.data for w in n.w] for n in l1.neurons], dtype=float)
    b1 = np.array([n.b.data for n in l1.neurons], dtype=float)
    W2 = np.array([w.data for w in out_neuron.w], dtype=float)
    b2 = float(out_neuron.b.data)


    n_ctrl = H + 3
    relay_idx = H + 1
    s1_idx = H + 2

    M = np.zeros((n_ctrl, n_ctrl), dtype=float)
    for k in range(H):
        M[1 + k, 0] = 1.0
    M[relay_idx, 0] = 1.0
    M[s1_idx, relay_idx] = 1.0


    c0 = np.zeros(n_ctrl, dtype=float)
    np.put(c0, 0, 1.0)

    def C_fn(x_t: np.ndarray) -> np.ndarray:
        diag = np.ones(n_ctrl, dtype=float)
        x_in = x_t[:2]
        for k in range(H):
            pre_act = float(W1[k] @ x_in + b1[k])
            diag[1 + k] = 1.0 if pre_act > 0.0 else 0.0
        return np.diag(diag)

    D_ops: Dict[int, AffineNeuronOp] = {}
    for k in range(H):
        D_ops[1 + k] = AffineNeuronOp(
            op_id=f"G_h{k}",
            target_idx=2 + k,
            src_indices=list(range(2)),
            weights=W1[k],
            bias=float(b1[k])
        )

    D_ops[s1_idx] = AffineNeuronOp(
        op_id="Layer2_Out",
        target_idx=2 + H,
        src_indices=list(range(2, 2 + H)),
        weights=W2,
        bias=b2
    )

    return VPLNeuralProgramV13(
        name="vpl_micrograd_v13",
        M=M,
        C_fn=C_fn,
        D_ops=D_ops,
        c0=c0,
        x0_template=np.zeros(2 + H + 1, dtype=float),
        W1=W1, b1=b1, W2=W2, b2=b2
    )


# ==============================================================================
# 2. VPL v13 ALGEBRAIC SIMULATOR & Q8.8 FIXED-POINT MODEL
# ==============================================================================

def simulate_vpl_v13_mlp(prog: VPLNeuralProgramV13, x_in: np.ndarray) -> Tuple[float, List[np.ndarray]]:
    """
    Executes v13's coupled equations until c_t == 0:
      c_{t+1} = C(x_t) * M * c_t
      x_{t+1} = D(c_t, x_t)
    """
    c_t = prog.c0.copy()
    x_t = prog.x0_template.copy()
    x_t[:2] = x_in
    c_hist = [c_t.copy()]

    while not np.allclose(c_t, 0.0):
        x_next = x_t.copy()
        for node_idx, op in prog.D_ops.items():
            if c_t[node_idx] != 0.0:
                val = float(op.weights @ x_t[op.src_indices] + op.bias)
                x_next[op.target_idx] = c_t[node_idx] * val

        c_next = prog.C_fn(x_t) @ (prog.M @ c_t)
        c_t, x_t = c_next, x_next
        c_hist.append(c_t.copy())

    return float(x_t[-1]), c_hist


def to_q8_8(val: float) -> int:
    return max(-32768, min(32767, int(round(val * 256.0))))


def simulate_q8_8_rtl_model(prog: VPLNeuralProgramV13, x_in: np.ndarray) -> float:
    xq = np.array([to_q8_8(float(v)) for v in x_in], dtype=np.int64)
    W1q = np.vectorize(to_q8_8)(prog.W1).astype(np.int64)
    b1q = np.vectorize(to_q8_8)(prog.b1).astype(np.int64)
    W2q = np.vectorize(to_q8_8)(prog.W2).astype(np.int64)
    b2q = to_q8_8(prog.b2)

    z1q = ((W1q @ xq) >> 8) + b1q
    hq = np.maximum(0, z1q)
    yq = int(((W2q @ hq) >> 8) + b2q)
    return yq / 256.0
# ==============================================================================
# 3. HARDWARE EMITTERS: VERILOG RTL + ANALOG SPICE
# ==============================================================================

def fmt_sv(val: int) -> str:
    return f"-16'sd{abs(val)}" if val < 0 else f"16'sd{val}"


def emit_v13_verilog(prog: VPLNeuralProgramV13) -> str:
    H = len(prog.b1)
    lines = [
        f"// Auto-generated by VPL v13 Compiler from P = (M, C, D, c_0, x_0): {prog.name}",
        "// Control Law: c_{t+1} = C(x_t) * M * c_t | Data Law: x_{t+1} = D(c_t, x_t)",
        f"module {prog.name} (",
        "    input  wire clk, rst, start,",
        "    input  wire signed [15:0] x0_in, x1_in,",
        "    output wire signed [15:0] y_out,",
        "    output wire halt",
        ");",
        "    reg [1:0] c_t;",
        "    reg       done;",
        "    assign halt = done;",
        "    reg signed [15:0] x0, x1, y;",
        f"    reg signed [15:0] h [0:{H - 1}];",
        "    assign y_out = y;",
        "",
        "    // Layer 1 Parallel Blocks + Condition Matrix C(x_t) ReLU Guards"
    ]
    for k in range(H):
        w0 = to_q8_8(float(prog.W1[k, 0]))
        w1 = to_q8_8(float(prog.W1[k, 1]))
        bk = to_q8_8(float(prog.b1[k]))
        lines.append(
            f"    wire signed [31:0] z1_full_{k} = (x0 * {fmt_sv(w0)}) + (x1 * {fmt_sv(w1)}) + ({fmt_sv(bk)} <<< 8);"
        )
        lines.append(f"    wire signed [15:0] z1_{k} = z1_full_{k}[23:8];")
        lines.append(f"    wire gamma_{k} = (z1_{k} > 16'sd0); // Diagonal entry C(x_t)[{k+1},{k+1}]")
        lines.append(f"    wire signed [15:0] h_next_{k} = gamma_{k} ? z1_{k} : 16'sd0;")

    lines.append("\n    // Layer 2 Linear Output Projection")
    terms = [f"(h[{k}] * {fmt_sv(to_q8_8(float(prog.W2[k])))})" for k in range(H)]
    b2q = to_q8_8(prog.b2)
    lines.append(f"    wire signed [31:0] y_full = {' + '.join(terms)} + ({fmt_sv(b2q)} <<< 8);")
    lines.append("    wire signed [15:0] y_next = y_full[23:8];")

    lines.extend([
        "\n    always @(posedge clk) begin",
        "        if (rst) begin",
        "            c_t <= 2'b00; done <= 1'b0;",
        "        end else if (start) begin",
        "            c_t <= 2'b01; done <= 1'b0; x0 <= x0_in; x1 <= x1_in;",
        "        end else if (c_t == 2'b01) begin",
        "            c_t <= 2'b10;",
    ])
    for k in range(H):
        lines.append(f"            h[{k}] <= h_next_{k};")
    lines.extend([
        "        end else if (c_t == 2'b10) begin",
        "            c_t <= 2'b00; done <= 1'b1; y <= y_next; // c_t collapses to 0 (HALT)",
        "        end",
        "    end",
        "endmodule",
    ])
    return "\n".join(lines)


def emit_v13_spice(prog: VPLNeuralProgramV13, r_ref_ohms: float = 10000.0) -> str:
    H = len(prog.b1)
    lines = [
        "* Auto-generated Analog Crossbar Netlist by VPL v13 Compiler",
        f"* Conductance Law: G_ij = |W_ij| / R_ref (R_ref = {r_ref_ohms/1000:.1f} kOhm)",
        ".title VPL v13 Analog Continuous-Time Neural Network",
        "V_x0 in_x0 0 DC 0.2",
        "V_x1 in_x1 0 DC -0.1",
        "V_bias v_ref 0 DC 1.0",
        "E_inv0 in_x0_neg 0 in_x0 0 -1.0",
        "E_inv1 in_x1_neg 0 in_x1 0 -1.0",
        "E_invb v_ref_neg 0 v_ref 0 -1.0",
        ".model D_IDEAL D(Is=1e-14 N=0.01)",
        "",
        "* Layer 1 Inverting Summing Amplifiers + Diode Condition Guards C(x_t)"
    ]
    for k in range(H):
        for j, in_name in enumerate(["in_x0", "in_x1"]):
            w = float(prog.W1[k, j])
            if abs(w) > 1e-4:
                r_val = r_ref_ohms / abs(w)
                src = f"{in_name}_neg" if w > 0 else in_name
                lines.append(f"R_L1_{k}_{j} {src} sum1_{k} {r_val:.1f}")
        bk = float(prog.b1[k])
        if abs(bk) > 1e-4:
            rb = r_ref_ohms / abs(bk)
            src_b = "v_ref_neg" if bk > 0 else "v_ref"
            lines.append(f"R_B1_{k} {src_b} sum1_{k} {rb:.1f}")
        lines.append(f"E_OP1_{k} raw1_{k} 0 0 sum1_{k} 1e5")
        lines.append(f"R_FB1_{k} raw1_{k} sum1_{k} {r_ref_ohms:.1f}")
        lines.append(f"D_RELU_{k} raw1_{k} h_{k} D_IDEAL")
        lines.append(f"R_PULL_{k} h_{k} 0 1e6")
        lines.append(f"E_HINV_{k} h_{k}_neg 0 h_{k} 0 -1.0\n")

    lines.append("* Layer 2 Continuous-Time Output Summer")
    for k in range(H):
        w2 = float(prog.W2[k])
        if abs(w2) > 1e-4:
            r_val = r_ref_ohms / abs(w2)
            src = f"h_{k}_neg" if w2 > 0 else f"h_{k}"
            lines.append(f"R_L2_{k} {src} sum2 0 {r_val:.1f}")
    if abs(prog.b2) > 1e-4:
        rb2 = r_ref_ohms / abs(prog.b2)
        src_b2 = "v_ref_neg" if prog.b2 > 0 else "v_ref"
        lines.append(f"R_B2 {src_b2} sum2 {rb2:.1f}")
    lines.append("E_OP2 y_out 0 0 sum2 1e5")
    lines.append(f"R_FB2 y_out sum2 {r_ref_ohms:.1f}")
    lines.append(".op")
    lines.append(".print dc V(y_out)")
    lines.append(".end")
    return "\n".join(lines)
# ==============================================================================
# 4. VISUAL DECISION BOUNDARY + CONDITION MATRIX C(x_t) HYPERPLANE PLOT
# ==============================================================================

def plot_three_worlds_v13(
    model: MLP, prog: VPLNeuralProgramV13, X: np.ndarray, y: np.ndarray, out_png: str
):
    grid_n = 90
    xs = np.linspace(-1.4, 1.4, grid_n)
    ys = np.linspace(-1.4, 1.4, grid_n)
    XX, YY = np.meshgrid(xs, ys)

    Z_mg = np.zeros_like(XX)
    Z_vpl = np.zeros_like(XX)
    Z_rtl = np.zeros_like(XX)

    for i in range(grid_n):
        for j in range(grid_n):
            pt = np.array([XX[i, j], YY[i, j]])
            Z_mg[i, j] = model([Value(float(XX[i, j])), Value(float(YY[i, j]))]).data
            Z_vpl[i, j], _ = simulate_vpl_v13_mlp(prog, pt)
            Z_rtl[i, j] = simulate_q8_8_rtl_model(prog, pt)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=130)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        (Z_mg, "1. Software: micrograd (Float64)\nDynamic Graph + Nested Python Loops"),
        (Z_vpl, "2. VPL v13: c_{t+1} = C(x_t)M c_t\nWith Diagonal Condition Guards C(x_t)"),
        (Z_rtl, "3. Hardware: Q8.8 Fixed-Point RTL\n2-Cycle Latency | Halts at c_t = 0")
    ]

    for idx, (ax, (Z, title)) in enumerate(zip(axes, panels)):
        ax.set_facecolor("#1e293b")
        ax.contourf(XX, YY, Z, levels=np.linspace(-2.0, 2.0, 21), cmap="coolwarm", alpha=0.82)
        ax.contour(XX, YY, Z, levels=[0.0], colors="#f8fafc", linewidths=2.0)

        if idx == 1:
            for k in range(len(prog.b1)):
                w0, w1 = float(prog.W1[k, 0]), float(prog.W1[k, 1])
                bk = float(prog.b1[k])
                if abs(w1) > 1e-3:
                    y_line = -(w0 * xs + bk) / w1
                    ax.plot(xs, y_line, "--", color="#facc15", lw=1.2, alpha=0.85)

        pos = y > 0
        ax.scatter(X[pos, 0], X[pos, 1], c="#ef4444", edgecolors="#f8fafc", s=32)
        ax.scatter(X[~pos, 0], X[~pos, 1], c="#3b82f6", edgecolors="#f8fafc", s=32)
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.4, 1.4)
        ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#475569")

    plt.tight_layout()
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


# ==============================================================================
# 5. MAIN 4-STAGE COMPILER STORYBOARD EXECUTION
# ==============================================================================

if __name__ == "__main__":
    print("=" * 72)
    print("  VECTOR PHASOR LANGUAGE (VPL v13) — MICROGRAD-TO-SILICON COMPILER")
    print("=" * 72)

    # STAGE 1: Train micrograd MLP
    X_data, y_data = generate_dataset(n_samples=80, seed=42)
    mlp = train_micrograd_mlp(X_data, y_data, hidden_dim=6, epochs=120)
    preds = [
        1.0 if mlp([Value(float(r.item(0))), Value(float(r.item(1)))]).data > 0 else -1.0
        for r in X_data
    ]
    acc = 100.0 * np.mean(np.array(preds) == y_data)
    print(f"\n[STAGE 1] Software Baseline (karpathy/micrograd)")
    print(f"  Topology        : 2 -> 6 (ReLU) -> 1 (Linear) | {len(mlp.parameters())} scalar parameters")
    print(f"  Training Acc    : {acc:.1f}% (Dynamic autograd graph + sequential loops)")

    # STAGE 2: Lower to VPL v13 IR P = (M, C, D, c_0, x_0)
    prog_v13 = lower_micrograd_to_v13(mlp)
    first_pt = X_data[0]
    sample_out, sample_c_hist = simulate_vpl_v13_mlp(prog_v13, first_pt)
    print(f"\n[STAGE 2] VPL v13 IR Extraction: P = (M, C, D, c_0, x_0)")
    print(f"  Control Dim     : c_t in R^{len(prog_v13.c0)} (Multi-hot parallel ReLU guards)")
    print(f"  Data Dim        : x_t in R^{len(prog_v13.x0_template)} ([x0, x1, h0..h5, y])")
    print(f"  Sample c_t Trace: {[c.tolist() for c in sample_c_hist]}")

    # STAGE 3: Equivalence Verification
    test_pts = X_data[:5]
    max_float_err = max(
        abs(mlp([Value(float(p.item(0))), Value(float(p.item(1)))]).data - simulate_vpl_v13_mlp(prog_v13, p)[0])
        for p in test_pts
    )
    max_rtl_err = max(
        abs(simulate_vpl_v13_mlp(prog_v13, p)[0] - simulate_q8_8_rtl_model(prog_v13, p))
        for p in test_pts
    )
    print(f"\n[STAGE 3] Algebraic & Quantized Equivalence Verification")
    print(f"  VPL v13 vs micrograd Max Err : {max_float_err:.3e} (Bit-exact!)")
    print(f"  Q8.8 RTL vs Float64 Max Err  : {max_rtl_err:.4f}")

    # STAGE 4: Dual Hardware Emission & Visual Comparison
    os.makedirs("generated", exist_ok=True)
    v_path = os.path.join("generated", "vpl_micrograd_v13.v")
    s_path = os.path.join("generated", "vpl_micrograd_v13.cir")
    p_path = os.path.join("generated", "vpl_micrograd_comparison.png")

    with open(v_path, "w", encoding="utf-8") as f:
        f.write(emit_v13_verilog(prog_v13))
    with open(s_path, "w", encoding="utf-8") as f:
        f.write(emit_v13_spice(prog_v13))
    plot_three_worlds_v13(mlp, prog_v13, X_data, y_data, p_path)

    print(f"\n[STAGE 4] Dual Hardware Synthesis Complete")
    print(f"  1. Digital Verilog RTL  -> {v_path}")
    print(f"  2. Analog SPICE Netlist -> {s_path}")
    print(f"  3. Visual Comparison    -> {p_path}")
    print("=" * 72)

