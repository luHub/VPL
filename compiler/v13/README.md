# VPL `v13` Python AST Compiler Frontend (`@vpl_kernel`)

A dependency-free proof-of-concept compiler frontend (`python_ast_v13.py`) that transforms standard Python functions (`while` loops, `if/else` conditionals, and variable assignments) directly into **VPL `v13` state-space IR** and synthesizable **Verilog RTL**.

---

## How It Works

Instead of inventing a standalone programming language with a custom lexer and parser, `@vpl_kernel` inspects Python's built-in Abstract Syntax Tree (`ast`) and maps imperative control flow into the formal `v13` 5-tuple:

$$ \[P = (M,\, C,\, D,\, c_0,\, x_0)\] $$

| Python AST Construct | VPL `v13` State-Space Mapping | Synthesized Hardware Equivalent |
| :--- | :--- | :--- |
| **Function arguments & local variables** | Orthogonal registers in data vector \(x_t \in \mathbb{R}^m\) | Signed 32-bit flip-flop registers (`reg signed [31:0]`) |
| **Control flow graph (`ENTRY` → `HALT`)** | Static binary adjacency matrix \(M \in \{0,1\}^{n \times n}\) | One-hot state transition wiring (`c_t`) |
| **`if (cond)` / `while (cond)` predicates** | Diagonal condition matrix \(C(x_t) = \operatorname{diag}(\gamma_0(x_t), \dots, \gamma_{n-1}(x_t))\) | Combinational comparator wires (`wire gamma_k`) gating state transitions |
| **Variable assignments (`x = expr`)** | Data evolution rules \(x_{t+1} = D(c_t, x_t)\) | Synchronous datapath updates enabled by active control bits |
| **`return val`** | Writes `__return__` register and transitions to `HALT` (\(c_T = \mathbf{0}\)) | Asserts `halt = 1` when `c_t == 0` |

---

## Quickstart

Run the included Euclidean GCD (`gcd_euclid(a, b)`) compilation and hardware emission demo:

```bash
python compiler/v13/python_ast_v13.py
```

### Expected Output
```text
==========================================================================
  VPL v13 PYTHON AST FRONTEND COMPILER (@vpl_kernel -> IR -> VERILOG)
==========================================================================
Compiled Function    : gcd_euclid(a, b)
State Registers      : ['a', 'b', '__return__']
Extracted FSM Nodes  : ['ENTRY', 'WHILE_LOOP(a != b)', 'WHILE_EXIT(!(a != b))', 'IF_TRUE(a > b)', 'IF_FALSE(!(a > b))', 'a = a - b', 'b = b - a', 'RETURN a', 'HALT']

VPL v13 Execution    : Halted at c_T = 0 in 15 ticks
Result               : gcd(48, 18) = 6
[OK] Emitted Verilog RTL -> generated/vpl_gcd_euclid_v13.v
==========================================================================
```

---

## Supported Subset & Current PoC Limitations

* **Currently Supported:**
  * Scalar integer/float arguments and local variable assignments (`ast.Assign`).
  * Conditional branching (`ast.If` with `if` / `else`).
  * Data-dependent loops (`ast.While`).
  * Single `return` statement (`ast.Return`).
* **Planned Extensions:**
  * **Fixed-size arrays & `for` loops:** Lowering static `for i in range(N)` loops into unit-circle phasor rotations ($\phi_{t+1} = e^{j 2\pi / N}\phi_t$) and block-diagonal parallel datapaths ($D = \bigoplus_k D_k$).
  * **Multi-hot parallel blocks:** Automatically detecting independent assignments across disjoint variables and merging them into single-cycle concurrent transitions ($\Vert c_t \Vert_0 > 1$).
  * **Restricted-C frontend:** Connecting `pycparser` / Clang AST to lower embedded C kernels using the exact same `VPLProgramV13` backend.

