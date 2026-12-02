import ast
import inspect
import os
import textwrap
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np


# ==============================================================================
# 1. VPL v13 CORE IR: P = (M, C, D, c_0, x_0)
# ==============================================================================

@dataclass
class DataRule:
    node_id: int
    label: str
    target_var: str
    expr_ast: ast.expr
    expr_str: str


@dataclass
class VPLProgramV13:
    name: str
    var_names: List[str]
    node_labels: List[str]
    guard_strs: Dict[int, str]
    M: np.ndarray
    C_fn: Callable[[np.ndarray], np.ndarray]
    D_rules: Dict[int, DataRule]
    c0: np.ndarray
    x0_fn: Callable[..., np.ndarray]


# ==============================================================================
# 2. PYTHON AST -> VPL v13 COMPILER FRONTEND (@vpl_kernel)
# ==============================================================================

class PythonASTToVPLCompiler:
    """
    Lowers a restricted Python function (assignments, if/else, while loops)
    directly from Python's native `ast` module into VPL v13: P = (M, C, D, c_0, x_0).
    """
    def __init__(self, func: Callable):
        self.func = func
        self.name = f"vpl_{func.__name__}_v13"
        self.var_names: List[str] = []
        self.node_labels: List[str] = []
        self.edges: List[Tuple[int, int]] = []
        self.guards: Dict[int, ast.expr] = {}
        self.guard_strs: Dict[int, str] = {}
        self.D_rules: Dict[int, DataRule] = {}

    def _new_node(self, label: str, cond_ast: ast.expr = None, cond_str: str = "1") -> int:
        idx = len(self.node_labels)
        self.node_labels.append(label)
        self.guards[idx] = cond_ast
        self.guard_strs[idx] = cond_str
        return idx

    def _reg_var(self, var: str):
        if var not in self.var_names:
            self.var_names.append(var)

    def _negate_ast(self, test_node: ast.expr) -> ast.expr:
        return ast.UnaryOp(op=ast.Not(), operand=test_node)

    def compile(self) -> VPLProgramV13:
        src = textwrap.dedent(inspect.getsource(self.func))
        tree = ast.parse(src)
        fn_def = next(n for n in tree.body if isinstance(n, ast.FunctionDef))

        arg_names = [arg.arg for arg in fn_def.args.args]
        for a in arg_names:
            self._reg_var(a)

        entry = self._new_node("ENTRY", None, "1")
        tails = self._compile_stmts(fn_def.body, [entry])

        halt = self._new_node("HALT", ast.Constant(value=False), "0")
        for t in tails:
            self.edges.append((t, halt))

        n_ctrl = len(self.node_labels)
        M = np.zeros((n_ctrl, n_ctrl), dtype=float)
        for src_id, dst_id in self.edges:
            np.put(M, dst_id * n_ctrl + src_id, 1.0)

        c0 = np.zeros(n_ctrl, dtype=float)
        np.put(c0, entry, 1.0)

        compiled_guards: Dict[int, Callable[[dict], bool]] = {}
        for idx, g_ast in self.guards.items():
            if g_ast is None:
                compiled_guards[idx] = lambda _env: True
            else:
                expr_wrapped = ast.Expression(body=g_ast)
                ast.fix_missing_locations(expr_wrapped)
                code_obj = compile(expr_wrapped, "<vpl_guard>", "eval")
                compiled_guards[idx] = lambda env, co=code_obj: bool(eval(co, {"__builtins__": {}}, env))

        def C_fn(x_t: np.ndarray) -> np.ndarray:
            env = {v: float(x_t.item(i)) for i, v in enumerate(self.var_names)}
            diag = np.zeros(n_ctrl, dtype=float)
            for idx, fn in compiled_guards.items():
                np.put(diag, idx, 1.0 if fn(env) else 0.0)
            return np.diag(diag)

        def x0_fn(*args) -> np.ndarray:
            x0 = np.zeros(len(self.var_names), dtype=float)
            for i, val in enumerate(args):
                np.put(x0, i, float(val))
            return x0

        return VPLProgramV13(
            name=self.name,
            var_names=self.var_names,
            node_labels=self.node_labels,
            guard_strs=self.guard_strs,
            M=M,
            C_fn=C_fn,
            D_rules=self.D_rules,
            c0=c0,
            x0_fn=x0_fn
        )

    def _compile_stmts(self, stmts: List[ast.stmt], incoming: List[int]) -> List[int]:
        curr = list(incoming)
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                target = next(iter(stmt.targets))
                assert isinstance(target, ast.Name), "Only simple variable assignments supported"
                var = target.id
                self._reg_var(var)
                expr_str = ast.unparse(stmt.value)
                node = self._new_node(f"{var} = {expr_str}")
                self.D_rules[node] = DataRule(node, f"{var}={expr_str}", var, stmt.value, expr_str)
                for p in curr:
                    self.edges.append((p, node))
                curr = [node]

            elif isinstance(stmt, ast.If):
                cond_str = ast.unparse(stmt.test)
                t_node = self._new_node(f"IF_TRUE({cond_str})", stmt.test, cond_str)
                f_node = self._new_node(f"IF_FALSE(!({cond_str}))", self._negate_ast(stmt.test), f"!({cond_str})")
                for p in curr:
                    self.edges.append((p, t_node))
                    self.edges.append((p, f_node))

                t_tails = self._compile_stmts(stmt.body, [t_node])
                f_tails = self._compile_stmts(stmt.orelse, [f_node]) if stmt.orelse else [f_node]
                curr = t_tails + f_tails

            elif isinstance(stmt, ast.While):
                cond_str = ast.unparse(stmt.test)
                w_true = self._new_node(f"WHILE_LOOP({cond_str})", stmt.test, cond_str)
                w_exit = self._new_node(f"WHILE_EXIT(!({cond_str}))", self._negate_ast(stmt.test), f"!({cond_str})")
                for p in curr:
                    self.edges.append((p, w_true))
                    self.edges.append((p, w_exit))

                body_tails = self._compile_stmts(stmt.body, [w_true])
                for bt in body_tails:
                    self.edges.append((bt, w_true))
                    self.edges.append((bt, w_exit))
                curr = [w_exit]

            elif isinstance(stmt, ast.Return):
                ret_str = ast.unparse(stmt.value)
                self._reg_var("__return__")
                node = self._new_node(f"RETURN {ret_str}")
                self.D_rules[node] = DataRule(node, f"ret={ret_str}", "__return__", stmt.value, ret_str)
                for p in curr:
                    self.edges.append((p, node))
                curr = [node]

        return curr


def vpl_kernel(func: Callable) -> VPLProgramV13:
    """Decorator that compiles a Python function directly into VPL v13 IR."""
    return PythonASTToVPLCompiler(func).compile()
# ==============================================================================
# 3. VPL v13 SIMULATOR & VERILOG RTL EMITTER
# ==============================================================================

def simulate_vpl_kernel(prog: VPLProgramV13, *args, max_steps: int = 500) -> Tuple[Dict[str, float], int]:
    c_t = prog.c0.copy()
    x_t = prog.x0_fn(*args)
    ticks = 0

    compiled_exprs = {}
    for nid, rule in prog.D_rules.items():
        ew = ast.Expression(body=rule.expr_ast)
        ast.fix_missing_locations(ew)
        compiled_exprs[nid] = compile(ew, "<vpl_expr>", "eval")

    while not np.allclose(c_t, 0.0) and ticks < max_steps:
        x_next = x_t.copy()
        env = {v: float(x_t.item(i)) for i, v in enumerate(prog.var_names)}

        for nid, rule in prog.D_rules.items():
            if c_t.item(nid) != 0.0:
                val = float(eval(compiled_exprs[nid], {"__builtins__": {}}, env))
                v_idx = prog.var_names.index(rule.target_var)
                np.put(x_next, v_idx, val)

        c_next = prog.C_fn(x_next) @ (prog.M @ c_t)
        c_t, x_t = c_next, x_next
        ticks += 1

    out_env = {v: float(x_t.item(i)) for i, v in enumerate(prog.var_names)}
    return out_env, ticks


def emit_ast_verilog(prog: VPLProgramV13) -> str:
    n_ctrl = len(prog.node_labels)
    lines = [
        "// ============================================================================",
        f"// Auto-generated by VPL v13 Python AST Compiler: {prog.name}",
        f"// Control States: {n_ctrl} | State Registers: {prog.var_names}",
        "// ============================================================================",
        f"module {prog.name} (",
        "    input  wire clk, rst, start,",
    ]
    for v in prog.var_names:
        if not v.startswith("__"):
            lines.append(f"    input  wire signed [31:0] in_{v},")
    lines.append("    output wire signed [31:0] out_result,")
    lines.append("    output wire halt")
    lines.append(");")
    lines.append(f"    reg [{n_ctrl - 1}:0] c_t;")
    lines.append("    assign halt = (c_t == 0);")
    for v in prog.var_names:
        lines.append(f"    reg signed [31:0] {v};")
    lines.append("    assign out_result = __return__;")

    lines.append("\n    // Condition Matrix C(x_t) Predicates")
    for idx, g_str in prog.guard_strs.items():
        v_cond = g_str.replace("!=", "!==").replace("not ", "!")
        lines.append(f"    wire gamma_{idx} = ({v_cond}) ? 1'b1 : 1'b0; // {prog.node_labels[idx]}")

    lines.append("\n    always @(posedge clk) begin")
    lines.append("        if (rst) begin")
    lines.append(f"            c_t <= {n_ctrl}'d0;")
    lines.append("        end else if (start) begin")
    lines.append(f"            c_t <= {n_ctrl}'d1;")
    for v in prog.var_names:
        if v.startswith("__"):
            lines.append(f"            {v} <= 32'sd0;")
        else:
            lines.append(f"            {v} <= in_{v};")
    lines.append("        end else if (c_t != 0) begin")

    for nid, rule in prog.D_rules.items():
        lines.append(f"            if (c_t[{nid}]) {rule.target_var} <= {rule.expr_str}; // {rule.label}")

    for dst in range(n_ctrl):
        srcs = [src for (src, d) in enumerate(prog.M[dst]) if d != 0.0]
        if srcs:
            fan = " | ".join([f"c_t[{s}]" for s in srcs])
            lines.append(f"            c_t[{dst}] <= ({fan}) & gamma_{dst};")
        else:
            lines.append(f"            c_t[{dst}] <= 1'b0;")

    lines.append("        end")
    lines.append("    end")
    lines.append("endmodule")
    return "\n".join(lines)


# ==============================================================================
# 4. DEMO: DECORATING A STANDARD PYTHON FUNCTION WITH @vpl_kernel
# ==============================================================================

@vpl_kernel
def gcd_euclid(a, b):
    while a != b:
        if a > b:
            a = a - b
        else:
            b = b - a
    return a


if __name__ == "__main__":
    print("=" * 74)
    print("  VPL v13 PYTHON AST FRONTEND COMPILER (@vpl_kernel -> IR -> VERILOG)")
    print("=" * 74)
    print("Compiled Function    : gcd_euclid(a, b)")
    print(f"State Registers      : {gcd_euclid.var_names}")
    print(f"Extracted FSM Nodes  : {gcd_euclid.node_labels}")

    state, ticks = simulate_vpl_kernel(gcd_euclid, 48, 18)
    print(f"\nVPL v13 Execution    : Halted at c_T = 0 in {ticks} ticks")
    print(f"Result               : gcd(48, 18) = {int(state['__return__'])}")
    assert int(state["__return__"]) == 6

    os.makedirs("generated", exist_ok=True)
    v_path = os.path.join("generated", f"{gcd_euclid.name}.v")
    with open(v_path, "w", encoding="utf-8") as f:
        f.write(emit_ast_verilog(gcd_euclid))

    print(f"[OK] Emitted Verilog RTL -> {v_path}")
    print("=" * 74)

