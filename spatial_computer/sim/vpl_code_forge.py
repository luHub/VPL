import ast
import importlib.util
import math
import os
import random
import re
import subprocess
import sys
import numpy as np

SKILLS_DIR = os.path.join(os.path.dirname(__file__), "learned_skills")

# Maps symbolic rule words -> elementary Python AST expression builders over variable `x` & `sig`
PRIMITIVE_OPS: list[tuple[str, str]] = [
    ("SCALE", "x * 0.85"),
    ("OFFSET", "x + 0.12"),
    ("SQUARE", "x * x"),
    ("HARMONIC", "math.sin(x * 3.14159)"),
    ("CLAMP", "max(-1.5, min(1.5, x))"),
    ("DAMP", "x / (1.0 + abs(x))"),
    ("INV_SAFE", "1.0 / (abs(x) + 0.25)"),
    ("UNSAFE_DIV", "1.0 / x"),  # Deliberately risky primitive so trial-and-error learns to avoid ZeroDivisionError!
]


class Worker3CodeForge:
    """Pure Rule-to-AST Experimental Synthesizer: builds Python from rules, tests via trial & error, persists winners."""
    def __init__(self, node_id: int = 1):
        self.node_id = node_id
        os.makedirs(SKILLS_DIR, exist_ok=True)
        self.avoid_patterns: set[str] = set()
        self.verified_skills: list[str] = sorted(
            f for f in os.listdir(SKILLS_DIR) if f.endswith(".py")
        )

    def _rule_chain_to_ops(self, topic: str, text_reader=None, mutate_step: int = 0) -> list[tuple[str, str]]:
        """Translates a multi-hop rule chain (A -> B -> C) into elementary math/logic AST expressions."""
        tokens = [topic.upper()]
        if text_reader is not None:
            chain_str = text_reader.infer_chain(topic)
            if chain_str:
                tokens.extend(
                    t.strip().upper() for t in chain_str.replace("->", "=>").split("=>") if t.strip()
                )

        # Filter out primitives that caused past errors
        safe_pool = [
            (name, expr)
            for name, expr in PRIMITIVE_OPS
            if not (name == "UNSAFE_DIV" and "AVOID_ZERODIVISIONERROR" in self.avoid_patterns)
        ]

        chosen_ops: list[tuple[str, str]] = []
        for idx, tok in enumerate(tokens[:5]):
            # Deterministically map each rule word to an AST primitive, shifted by trial mutation
            h = sum(ord(ch) for ch in tok) + idx + mutate_step
            op_name, op_expr = safe_pool[h % len(safe_pool)]
            chosen_ops.append((f"{tok}:{op_name}", op_expr))

        # On mutation retries, inject a stabilizing clamp/damping stage
        if mutate_step > 0:
            chosen_ops.append(("MUTATION_STABILIZER:DAMP", "x / (1.0 + abs(x))"))

        return chosen_ops

    def _build_ast_program(self, topic: str, ops: list[tuple[str, str]], state_vec: np.ndarray) -> str:
        """Constructs a Python AST module dynamically from rule-derived expressions and unparses it."""
        safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", topic.lower()).strip("_") or "exp_skill"
        vec_list = [round(float(v), 4) for v in state_vec[:8]]
        op_labels = [lbl for lbl, _ in ops]

        # Build nested AST expression for `x` across every rule hop
        expr_str = "x"
        for _, stage_expr in ops:
            expr_str = stage_expr.replace("x", f"({expr_str})")

        # Parse the composed expression into a real Python AST node to verify syntax structure
        composed_ast = ast.parse(expr_str, mode="eval").body
        unparsed_expr = ast.unparse(composed_ast)

        source = (
            f'"""Autonomous VPL Rule-to-AST Experiment: {topic.upper()}"""\n'
            f"import math\n\n"
            f"VPL_SIGNATURE = {vec_list}\n"
            f"RULE_PIPELINE = {op_labels}\n\n"
            f"def transform_element(x: float) -> float:\n"
            f"    return {unparsed_expr}\n\n"
            f"def run_skill(signal=VPL_SIGNATURE):\n"
            f"    out = [round(float(transform_element(float(x))), 5) for x in signal]\n"
            f"    energy = round(math.sqrt(sum(v * v for v in out)), 4)\n"
            f"    spread = round(max(out) - min(out), 4) if out else 0.0\n"
            f"    return {{'skill': '{safe_name}', 'output': out, 'energy': energy, 'spread': spread}}\n\n"
            f"if __name__ == '__main__':\n"
            f"    res = run_skill()\n"
            f"    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'\n"
            f"    assert res['spread'] > 1e-4, 'Collapsed constant output'\n"
            f"    print('VPL_EXP_OK:', res)\n"
        )
        # Full-module AST parse verification before touching disk
        ast.parse(source)
        return source
    def _run_sandbox(self, filepath: str) -> tuple[bool, str, str]:
        try:
            proc = subprocess.run(
                [sys.executable, filepath],
                capture_output=True,
                text=True,
                timeout=2.5,
            )
            if proc.returncode == 0:
                out_line = (proc.stdout.strip().splitlines() or ["OK"])[-1][:55]
                return True, out_line, ""
            err_lines = [ln.strip() for ln in proc.stderr.strip().splitlines() if ln.strip()]
            last_err = err_lines[-1] if err_lines else "RuntimeError"
            err_type = last_err.split(":")[0].strip().upper()
            return False, last_err, err_type
        except Exception as exc:
            return False, str(exc), type(exc).__name__.upper()

    def synthesize_execute_and_learn(
        self,
        topic: str,
        state_vec: np.ndarray,
        text_reader=None,
    ) -> tuple[bool, str, str]:
        """Runs up to 4 AST mutation trials from rules; persists first winner or deletes & learns."""
        clean_topic = re.sub(r"[^A-Za-z0-9_-]", "_", topic.strip().upper()).strip("_") or "EXP"
        filename = f"vpl_skill_{clean_topic.lower()}.py"
        filepath = os.path.join(SKILLS_DIR, filename)

        last_err_type = "RUNTIMEERROR"
        for trial in range(4):
            ops = self._rule_chain_to_ops(clean_topic, text_reader=text_reader, mutate_step=trial)
            try:
                source = self._build_ast_program(clean_topic, ops, state_vec)
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(source)

                ok, detail, err_type = self._run_sandbox(filepath)
                if ok:
                    if filename not in self.verified_skills:
                        self.verified_skills.append(filename)
                    learned_rule = f"{clean_topic} -> VERIFIED_PYTHON_SKILL"
                    if text_reader is not None:
                        with text_reader.lock:
                            text_reader.pending_lines.append(learned_rule)
                    return True, f"EXP WON[TRIAL {trial+1}/4]: {filename} ({detail})", learned_rule

                last_err_type = err_type or "RUNTIMEERROR"
                self.avoid_patterns.add(f"AVOID_{last_err_type}")
            except Exception as exc:
                last_err_type = type(exc).__name__.upper()
                self.avoid_patterns.add(f"AVOID_{last_err_type}")

        # All 4 trials failed -> Drop file completely & learn mistake rule
        if os.path.exists(filepath):
            os.remove(filepath)
        mistake_rule = f"{clean_topic} -> AVOID_{last_err_type}"
        if text_reader is not None:
            with text_reader.lock:
                text_reader.pending_lines.append(mistake_rule)
        return False, f"EXP DROPPED AFTER 4 TRIALS ({last_err_type}): {mistake_rule}", mistake_rule

    def run_autonomous_experiment(self, state_vec: np.ndarray, text_reader=None) -> tuple[bool, str, str] | None:
        """Picks a random rule subject from rule_graph and runs a trial-and-error AST experiment."""
        if text_reader is None or not text_reader.rule_graph:
            return None
        candidates = [
            k for k, v in text_reader.rule_graph.items()
            if "VERIFIED_PYTHON_SKILL" not in v and "AVOID_" not in v
        ]
        if not candidates:
            return None
        topic = random.choice(candidates)
        return self.synthesize_execute_and_learn(topic, state_vec, text_reader=text_reader)

    def invoke_skill(self, topic: str, state_vec: np.ndarray) -> tuple[bool, str, dict | None]:
        """Dynamically imports and executes a persisted AST skill on live 8D sensor data."""
        clean_topic = re.sub(r"[^A-Za-z0-9_-]", "_", topic.strip().upper()).strip("_") or "EXP"
        filename = f"vpl_skill_{clean_topic.lower()}.py"
        filepath = os.path.join(SKILLS_DIR, filename)
        if not os.path.exists(filepath):
            return False, f"SKILL NOT FOUND: {filename}", None
        try:
            spec = importlib.util.spec_from_file_location(f"vpl_dyn_{clean_topic.lower()}", filepath)
            if spec is None or spec.loader is None:
                return False, f"IMPORT ERROR: {filename}", None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            out = mod.run_skill([round(float(x), 4) for x in state_vec[:8]])
            return True, f"RAN {filename}: {str(out)[:46]}", out
        except Exception as exc:
            return False, f"SKILL EXEC ERROR: {type(exc).__name__}", None

