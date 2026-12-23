"""
vpl_code_forge.py — Evolutionary Compositional Rule-to-AST Code Forge (v2)
Upgrades over v1:
  1. Cross-channel spatial primitives over (x, idx, sig, mean_sig)
  2. Hierarchical skill composition (imports & reuses verified skills in learned_skills/)
  3. Counterfactual error-directed AST mutations (fixes ZeroDivision, Unbounded, & Collapse)
  4. Fitness-based elitism (only overwrites an existing skill if the new AST scores higher)
"""

import ast
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import numpy as np

SKILLS_DIR = os.path.join(os.path.dirname(__file__), "learned_skills")
META_PATH = os.path.join(SKILLS_DIR, "_forge_registry.json")

# Expanded spatial + harmonic AST primitives over (x, idx, sig, mean_sig)
PRIMITIVE_OPS: list[tuple[str, str]] = [
    ("SCALE", "x * 0.85"),
    ("OFFSET", "x + 0.12"),
    ("SQUARE", "x * x"),
    ("HARMONIC", "math.sin(x * 3.14159 + idx * 0.3927)"),
    ("CLAMP", "max(-1.5, min(1.5, x))"),
    ("DAMP", "x / (1.0 + abs(x))"),
    ("INV_SAFE", "1.0 / (abs(x) + 0.25)"),
    ("NEIGHBOR_DIFF", "x - 0.5 * sig[(idx - 1) % len(sig)]"),
    ("NEIGHBOR_AVG", "0.5 * (x + sig[(idx + 1) % len(sig)])"),
    ("CONTRAST", "x - mean_sig"),
    ("PHASE_FOLD", "math.atan2(x, sig[(idx + 2) % len(sig)] + 0.15)"),
    ("GATE", "x if abs(x) > 0.18 else x * 0.15"),
    ("UNSAFE_DIV", "1.0 / x"),  # Deliberately risky primitive to test counterfactual repair
]


class Worker3CodeForge:
    """Evolutionary Rule-to-AST Synthesizer with Error-Guided Mutation & Skill Composition."""

    def __init__(self, node_id: int = 1):
        self.node_id = node_id
        os.makedirs(SKILLS_DIR, exist_ok=True)
        self.avoid_patterns: set[str] = set()
        self.skill_scores: dict[str, float] = {}
        self._load_registry()
        self.verified_skills: list[str] = sorted(
            f for f in os.listdir(SKILLS_DIR) if f.startswith("vpl_skill_") and f.endswith(".py")
        )

    def _load_registry(self) -> None:
        if os.path.exists(META_PATH):
            try:
                with open(META_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.avoid_patterns = set(data.get("avoid_patterns", []))
                self.skill_scores = dict(data.get("skill_scores", {}))
            except Exception:
                pass

    def _save_registry(self) -> None:
        try:
            with open(META_PATH, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "avoid_patterns": sorted(self.avoid_patterns),
                        "skill_scores": self.skill_scores,
                    },
                    f,
                    indent=2,
                )
        except Exception:
            pass

    def _pick_parent_skill(self, exclude_filename: str) -> str | None:
        """Selects a previously verified skill to compose into the new AST program."""
        candidates = [f for f in self.verified_skills if f != exclude_filename]
        if not candidates:
            return None
        # Prefer higher-scoring parent skills
        candidates.sort(key=lambda fn: self.skill_scores.get(fn, 0.5), reverse=True)
        return candidates[0]

    def _rule_chain_to_ops(
        self,
        topic: str,
        text_reader=None,
        mutate_step: int = 0,
        last_error: str = "",
    ) -> list[tuple[str, str]]:
        """Translates rule chains into spatial AST ops, guided by counterfactual error repair."""
        tokens = [topic.upper()]
        if text_reader is not None:
            chain_str = text_reader.infer_chain(topic)
            if chain_str:
                tokens.extend(
                    t.strip().upper()
                    for t in chain_str.replace("->", "=>").split("=>")
                    if t.strip()
                )

        # Filter out primitives that caused past ZeroDivisionError
        safe_pool = [
            (name, expr)
            for name, expr in PRIMITIVE_OPS
            if not (name == "UNSAFE_DIV" and "AVOID_ZERODIVISIONERROR" in self.avoid_patterns)
        ]

        chosen_ops: list[tuple[str, str]] = []
        for idx, tok in enumerate(tokens[:5]):
            h = sum(ord(ch) for ch in tok) + idx * 3 + mutate_step * 5
            op_name, op_expr = safe_pool[h % len(safe_pool)]
            chosen_ops.append((f"{tok}:{op_name}", op_expr))

        # Counterfactual Error-Directed AST Repairs
        err_upper = last_error.upper()
        if "ZERODIVISION" in err_upper:
            chosen_ops = [
                (lbl.replace("UNSAFE_DIV", "INV_SAFE"), "1.0 / (abs(x) + 0.25)" if "UNSAFE_DIV" in lbl else expr)
                for lbl, expr in chosen_ops
            ]
        elif "UNBOUNDED" in err_upper or "OVERFLOW" in err_upper:
            chosen_ops.append(("REPAIR_BOUND:CLAMP", "max(-1.5, min(1.5, x))"))
            chosen_ops.append(("REPAIR_DAMP:DAMP", "x / (1.0 + abs(x))"))
        elif "COLLAPSED" in err_upper or "CONSTANT" in err_upper:
            # Break constant collapse by injecting spatial neighbor contrast + harmonic phase
            chosen_ops.append(("REPAIR_SPREAD:NEIGHBOR_DIFF", "x - 0.5 * sig[(idx - 1) % len(sig)]"))
            chosen_ops.append(("REPAIR_PHASE:HARMONIC", "math.sin(x * 3.14159 + idx * 0.3927)"))
        elif mutate_step > 0:
            chosen_ops.append(("MUTATION_FOLD:PHASE_FOLD", "math.atan2(x, sig[(idx + 2) % len(sig)] + 0.15)"))

        return chosen_ops

    def _build_ast_program(
        self,
        topic: str,
        ops: list[tuple[str, str]],
        state_vec: np.ndarray,
        parent_skill_file: str | None = None,
    ) -> str:
        """Constructs and AST-verifies a compositional Python skill module."""
        safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", topic.lower()).strip("_") or "exp_skill"
        vec_list = [round(float(v), 4) for v in state_vec[:8]]
        op_labels = [lbl for lbl, _ in ops]

        expr_str = "x"
        for _, stage_expr in ops:
            expr_str = stage_expr.replace("x", f"({expr_str})")

        composed_ast = ast.parse(expr_str, mode="eval").body
        unparsed_expr = ast.unparse(composed_ast)

        # Optional hierarchical composition with an existing verified skill
        if parent_skill_file:
            parent_mod = parent_skill_file[:-3]
            compose_header = (
                f"try:\n"
                f"    from spatial_computer.sim.learned_skills.{parent_mod} import run_skill as _parent_run\n"
                f"except Exception:\n"
                f"    _parent_run = None\n\n"
            )
            parent_prepass = (
                "    base_sig = [float(v) for v in signal]\n"
                "    if _parent_run is not None:\n"
                "        p_res = _parent_run(base_sig)\n"
                "        p_out = p_res.get('output', base_sig)\n"
                "        sig = [0.65 * a + 0.35 * b for a, b in zip(base_sig, p_out)]\n"
                "    else:\n"
                "        sig = base_sig\n"
            )
            parent_label = f"COMPOSED_WITH:{parent_mod}"
        else:
            compose_header = ""
            parent_prepass = "    sig = [float(v) for v in signal]\n"
            parent_label = "STANDALONE_ROOT"

        source = (
            f'"""Autonomous VPL Compositional AST Skill: {topic.upper()} ({parent_label})"""\n'
            f"import math\n"
            f"{compose_header}\n"
            f"VPL_SIGNATURE = {vec_list}\n"
            f"RULE_PIPELINE = {op_labels}\n"
            f"PARENT_SKILL = '{parent_label}'\n\n"
            f"def transform_element(x: float, idx: int, sig: list[float], mean_sig: float) -> float:\n"
            f"    return {unparsed_expr}\n\n"
            f"def run_skill(signal=VPL_SIGNATURE):\n"
            f"{parent_prepass}"
            f"    mean_sig = (sum(sig) / len(sig)) if sig else 0.0\n"
            f"    out = [\n"
            f"        round(float(transform_element(float(x), idx, sig, mean_sig)), 5)\n"
            f"        for idx, x in enumerate(sig)\n"
            f"    ]\n"
            f"    energy = round(math.sqrt(sum(v * v for v in out)), 4)\n"
            f"    spread = round(max(out) - min(out), 4) if out else 0.0\n"
            f"    fitness = round(min(2.0, energy * 0.45 + spread * 0.85) / (1.0 + 0.08 * len(RULE_PIPELINE)), 4)\n"
            f"    return {{'skill': '{safe_name}', 'parent': PARENT_SKILL, 'output': out, 'energy': energy, 'spread': spread, 'fitness': fitness}}\n\n"
            f"if __name__ == '__main__':\n"
            f"    res = run_skill()\n"
            f"    assert all(math.isfinite(v) and abs(v) < 50.0 for v in res['output']), 'Unbounded output'\n"
            f"    assert res['spread'] > 1e-4, 'Collapsed constant output'\n"
            f"    print('VPL_EXP_OK:', res)\n"
        )
        ast.parse(source)
        return source

    def _run_sandbox(self, filepath: str) -> tuple[bool, str, str, float]:
        try:
            env = os.environ.copy()
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(
                [sys.executable, filepath],
                capture_output=True,
                text=True,
                timeout=2.5,
                env=env,
            )
            if proc.returncode == 0:
                out_line = (proc.stdout.strip().splitlines() or ["OK"])[-1]
                fit_match = re.search(r"'fitness':\s*([0-9.]+)", out_line)
                fitness = float(fit_match.group(1)) if fit_match else 0.5
                return True, out_line[:58], "", fitness
            err_lines = [ln.strip() for ln in proc.stderr.strip().splitlines() if ln.strip()]
            last_err = err_lines[-1] if err_lines else "RuntimeError"
            err_type = last_err.split(":")[0].strip().upper()
            return False, last_err, err_type, 0.0
        except Exception as exc:
            return False, str(exc), type(exc).__name__.upper(), 0.0

    def synthesize_execute_and_learn(
        self,
        topic: str,
        state_vec: np.ndarray,
        text_reader=None,
    ) -> tuple[bool, str, str]:
        """Runs up to 4 error-guided compositional AST trials; promotes highest-fitness winner."""
        clean_topic = re.sub(r"[^A-Za-z0-9_-]", "_", topic.strip().upper()).strip("_") or "EXP"
        filename = f"vpl_skill_{clean_topic.lower()}.py"
        filepath = os.path.join(SKILLS_DIR, filename)
        tmp_path = os.path.join(SKILLS_DIR, f".tmp_{filename}")

        prev_best_fitness = self.skill_scores.get(filename, -1.0)
        best_source: str | None = None
        best_fitness = -1.0
        best_detail = ""
        best_trial = 0

        last_err_detail = ""
        last_err_type = "RUNTIMEERROR"

        for trial in range(4):
            ops = self._rule_chain_to_ops(
                clean_topic,
                text_reader=text_reader,
                mutate_step=trial,
                last_error=last_err_detail,
            )
            # Try composing with an existing verified skill on trials 1 & 3
            parent_file = self._pick_parent_skill(filename) if (trial % 2 == 1) else None
            try:
                source = self._build_ast_program(clean_topic, ops, state_vec, parent_skill_file=parent_file)
                with open(tmp_path, "w", encoding="utf-8") as f:
                    f.write(source)

                ok, detail, err_type, fitness = self._run_sandbox(tmp_path)
                if ok:
                    if fitness > best_fitness:
                        best_fitness = fitness
                        best_source = source
                        best_detail = detail
                        best_trial = trial + 1
                else:
                    last_err_detail = detail
                    last_err_type = err_type or "RUNTIMEERROR"
                    self.avoid_patterns.add(f"AVOID_{last_err_type}")
            except Exception as exc:
                last_err_detail = str(exc)
                last_err_type = type(exc).__name__.upper()
                self.avoid_patterns.add(f"AVOID_{last_err_type}")

        if os.path.exists(tmp_path):
            os.remove(tmp_path)

        if best_source is not None:
            if best_fitness >= prev_best_fitness or not os.path.exists(filepath):
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(best_source)
                self.skill_scores[filename] = best_fitness
                if filename not in self.verified_skills:
                    self.verified_skills.append(filename)
                self._save_registry()
                learned_rule = f"{clean_topic} -> VERIFIED_PYTHON_SKILL"
                if text_reader is not None:
                    with text_reader.lock:
                        text_reader.pending_lines.append(learned_rule)
                return (
                    True,
                    f"EXP WON[T{best_trial}/4 FIT={best_fitness:.2f}]: {filename} ({best_detail})",
                    learned_rule,
                )
            else:
                return (
                    True,
                    f"KEPT ELITE SKILL (FIT {prev_best_fitness:.2f} > {best_fitness:.2f}): {filename}",
                    f"{clean_topic} -> VERIFIED_PYTHON_SKILL",
                )

        # All 4 trials failed -> Record mistake rule without clobbering any prior elite skill
        self._save_registry()
        mistake_rule = f"{clean_topic} -> AVOID_{last_err_type}"
        if text_reader is not None:
            with text_reader.lock:
                text_reader.pending_lines.append(mistake_rule)
        return False, f"EXP DROPPED AFTER 4 TRIALS ({last_err_type}): {mistake_rule}", mistake_rule

    def run_autonomous_experiment(self, state_vec: np.ndarray, text_reader=None) -> tuple[bool, str, str] | None:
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

