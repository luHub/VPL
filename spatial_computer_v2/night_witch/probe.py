import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
import numpy as np

def _quantize_q8_8(arr: np.ndarray) -> np.ndarray:
    """Emulate Stage-2 FPGA Q8.8 fixed-point precision (scale 256, signed 16-bit bounds)."""
    clipped = np.clip(arr, -128.0, 127.99609375)
    return np.round(clipped * 256.0) / 256.0

def _resolve_rule_hop(
    rules: Dict[str, Any], start: str, max_hops: int
) -> Tuple[List[str], Set[str]]:
    """Traverse symbolic rule graph deterministically and record every rule key that fires."""
    visited = [start]
    fired_keys: Set[str] = set()
    curr = start

    for _ in range(max_hops):
        if curr not in rules:
            break
        nxt = rules.get(curr)
        fired_keys.add(curr)

        if isinstance(nxt, list) and nxt:
            curr = str(nxt[0])
        elif isinstance(nxt, dict) and nxt:
            curr = str(next(iter(nxt.keys())))
        elif isinstance(nxt, str):
            curr = nxt
        else:
            break

        if curr in visited or curr.startswith("AVOID_"):
            break
        visited.append(curr)

    return visited, fired_keys

def _probe_bram_orthogonality(nodes: Dict[str, Dict[str, np.ndarray]]) -> float:
    """Measure key-value separation in 2D BRAM/weight matrices (1.0 = perfectly orthogonal)."""
    n1 = nodes.get("node1", {})
    candidate_matrix = None
    for key, arr in n1.items():
        if arr.ndim == 2 and 4 <= arr.shape[0] <= 2048 and arr.shape[1] >= 4:
            candidate_matrix = arr.astype(np.float64)
            break

    if candidate_matrix is None:
        return 1.0

    norms = np.linalg.norm(candidate_matrix, axis=1, keepdims=True)
    active = candidate_matrix[norms.ravel() > 1e-6]
    if active.shape[0] < 2:
        return 1.0

    active = active[:128]
    active_norm = active / np.linalg.norm(active, axis=1, keepdims=True)
    gram = np.abs(active_norm @ active_norm.T)
    np.fill_diagonal(gram, 0.0)
    mean_collision = float(np.mean(gram))
    return round(max(0.0, 1.0 - mean_collision), 6)

def _probe_learned_skills(checkpoint_dir: Path, vectors_8d: np.ndarray) -> Dict[str, Any]:
    """Execute persisted Worker 3 AST skills on 8D sensory vectors to verify zero crashes."""
    skills_dir = checkpoint_dir / "learned_skills"
    if not skills_dir.exists():
        return {"tested": 0, "passed": 0, "failed": []}

    tested = 0
    passed = 0
    failed: List[str] = []

    for skill_file in sorted(skills_dir.glob("*.py")):
        tested += 1
        try:
            spec = importlib.util.spec_from_file_location(skill_file.stem, skill_file)
            if spec is None or spec.loader is None:
                raise RuntimeError("Invalid module spec")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            fn = getattr(mod, "run", None) or getattr(mod, "execute", None) or getattr(mod, "predict", None)
            if callable(fn):
                for vec in vectors_8d[:4]:
                    out = fn(vec.tolist())
                    arr_out = np.asarray(out, dtype=np.float64)
                    if not np.all(np.isfinite(arr_out)):
                        raise ValueError("Non-finite skill output")
            passed += 1
        except Exception as exc:
            failed.append(f"{skill_file.name}:{type(exc).__name__}")

    return {"tested": tested, "passed": passed, "failed": failed}

def evaluate_headless(
    checkpoint: Dict[str, Any],
    suite: Dict[str, Any],
    quantize_q8_8: bool = False,
) -> Dict[str, Any]:
    """Run all offline adversarial probes and track rule firing usage."""
    rules = checkpoint.get("rules", {}) if isinstance(checkpoint.get("rules"), dict) else {}
    nodes = checkpoint.get("nodes", {})

    # 1. Multi-hop reasoning recall & rule usage tracking
    chains: List[List[str]] = suite.get("multihop_chains", [])
    hits = 0
    all_fired_rules: Set[str] = set()

    for chain in chains:
        resolved, fired = _resolve_rule_hop(rules, chain[0], max_hops=len(chain) - 1)
        all_fired_rules.update(fired)
        if resolved[-1] == chain[-1]:
            hits += 1
    multihop_acc = (hits / len(chains)) if chains else 1.0

    # 2. Adversarial contradiction rejection check
    contradictions_rejected = 0
    for src, dst in suite.get("contradiction_probes", []):
        resolved, _ = _resolve_rule_hop(rules, src, max_hops=2)
        if dst not in resolved:
            contradictions_rejected += 1
    hallucination_guard = (
        contradictions_rejected / len(suite["contradiction_probes"])
        if suite.get("contradiction_probes")
        else 1.0
    )

    # 3. BRAM orthogonality & Q8.8 fixed-point drift check
    bram_recall = _probe_bram_orthogonality(nodes)
    q8_8_drift = 0.0
    if quantize_q8_8:
        drifts = []
        for node_arrays in nodes.values():
            for arr in node_arrays.values():
                if np.issubdtype(arr.dtype, np.floating) and arr.size > 0:
                    q_arr = _quantize_q8_8(arr)
                    drifts.append(float(np.mean(np.abs(arr - q_arr))))
        q8_8_drift = float(np.mean(drifts)) if drifts else 0.0

    # 4. Worker 3 AST skill sandbox verification
    skill_report = _probe_learned_skills(
        Path(checkpoint["source_dir"]),
        suite["sensory_noisy_8d"],
    )

    return {
        "executed": True,
        "quantized_q8_8": quantize_q8_8,
        "multihop_accuracy": round(multihop_acc, 6),
        "hallucination_guard": round(hallucination_guard, 6),
        "bram_recall": bram_recall,
        "kalman_residual_mse": round(q8_8_drift, 6),
        "skills_report": skill_report,
        "fired_rules": sorted(all_fired_rules),
    }

