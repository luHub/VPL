from collections import Counter
import math
from typing import Any, Dict
import numpy as np

# Q8.8 signed fixed-point representable bounds [-128.0, 127.99609375]
Q8_8_MIN = -128.0
Q8_8_MAX = 127.0 + (255.0 / 256.0)

def inspect_node_arrays(arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Compute structural health, sparsity, and Q8.8 fixed-point safety for one node's .npz."""
    total_params = 0
    zero_params = 0
    non_finite_count = 0
    q8_8_overflows = 0
    max_abs_val = 0.0
    l2_norm_sq = 0.0

    for name, arr in arrays.items():
        if not np.issubdtype(arr.dtype, np.number) or arr.size == 0:
            continue

        flat = arr.astype(np.float64, copy=False).ravel()
        total_params += flat.size

        finite_mask = np.isfinite(flat)
        non_finite_count += int(np.size(flat) - np.count_nonzero(finite_mask))

        valid = flat[finite_mask]
        if valid.size == 0:
            continue

        zero_params += int(np.count_nonzero(np.abs(valid) < 1e-6))
        q8_8_overflows += int(np.count_nonzero((valid < Q8_8_MIN) | (valid > Q8_8_MAX)))
        max_abs_val = max(max_abs_val, float(np.max(np.abs(valid))))
        l2_norm_sq += float(np.dot(valid, valid))

    sparsity = (zero_params / total_params) if total_params > 0 else 0.0
    return {
        "total_params": total_params,
        "sparsity": round(sparsity, 6),
        "non_finite_count": non_finite_count,
        "q8_8_overflows": q8_8_overflows,
        "max_abs_val": round(max_abs_val, 6),
        "l2_norm": round(math.sqrt(l2_norm_sq), 6),
        "array_keys": sorted(arrays.keys()),
    }

def inspect_rules(rules: Any, concentration_threshold: float = 0.35) -> Dict[str, Any]:
    """Measure symbolic rule stocks, AVOID guardrails, and EEF target hub concentration."""
    if not isinstance(rules, dict):
        return {
            "total_rules": 0,
            "avoid_lessons": 0,
            "unique_targets": 0,
            "branching_factor": 0.0,
            "top_target": None,
            "top_target_share": 0.0,
            "semantic_diversity": 1.0,
            "hub_concentration_warning": False,
        }

    avoid_keys = [k for k in rules.keys() if str(k).startswith("AVOID_")]
    active_keys = [k for k in rules.keys() if not str(k).startswith("AVOID_")]

    target_counts: Counter[str] = Counter()
    edge_count = 0
    for k in active_keys:
        v = rules[k]
        if isinstance(v, list):
            for x in v:
                edge_count += 1
                target_counts[str(x).strip().upper()] += 1
        elif isinstance(v, dict):
            for x in v.keys():
                edge_count += 1
                target_counts[str(x).strip().upper()] += 1
        elif v is not None:
            edge_count += 1
            target_counts[str(v).strip().upper()] += 1

    branching = (edge_count / len(active_keys)) if active_keys else 0.0
    if target_counts and edge_count > 0:
        top_target, top_count = target_counts.most_common(1)[0]
        top_share = top_count / edge_count
    else:
        top_target, top_share = None, 0.0

    return {
        "total_rules": len(active_keys),
        "avoid_lessons": len(avoid_keys),
        "unique_targets": len(target_counts),
        "branching_factor": round(branching, 4),
        "top_target": top_target,
        "top_target_share": round(top_share, 6),
        "semantic_diversity": round(max(0.0, 1.0 - top_share), 6),
        "hub_concentration_warning": (edge_count >= 10 and top_share > concentration_threshold),
    }

def inspect_motor_memory(motor_mem: Any) -> Dict[str, Any]:
    """Extract Node 3 2-link IK arm & rover precision stocks from vpl_node3_motor_memory.json."""
    if not isinstance(motor_mem, dict) or not motor_mem:
        return {"present": False, "precision": 0.0, "trials": 0}

    precision = float(
        motor_mem.get("precision", motor_mem.get("motor_precision", motor_mem.get("accuracy", 0.0)))
    )
    trials = int(motor_mem.get("trials", motor_mem.get("episodes", len(motor_mem))))
    return {
        "present": True,
        "precision": round(precision, 6),
        "trials": trials,
    }

def compute_all(checkpoint: Dict[str, Any], probe_results: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Aggregate static EEF stocks and dynamic probe telemetry into a single audit vector."""
    node_stats = {
        node_id: inspect_node_arrays(arrays)
        for node_id, arrays in checkpoint.get("nodes", {}).items()
    }

    total_swarm_params = sum(n["total_params"] for n in node_stats.values())
    total_non_finite = sum(n["non_finite_count"] for n in node_stats.values())
    total_q8_8_overflows = sum(n["q8_8_overflows"] for n in node_stats.values())
    mean_sparsity = (
        sum(n["sparsity"] for n in node_stats.values()) / len(node_stats)
        if node_stats
        else 0.0
    )

    rule_stats = inspect_rules(checkpoint.get("rules", {}))
    motor_stats = inspect_motor_memory(checkpoint.get("motor_memory", {}))
    skills_count = len(checkpoint.get("skills", []))

    probe_results = probe_results or {}
    multihop_acc = float(probe_results.get("multihop_accuracy", 0.0))
    bram_recall = float(probe_results.get("bram_recall", 0.0))
    kalman_mse = float(probe_results.get("kalman_residual_mse", 0.0))
    probe_executed = bool(probe_results.get("executed", False))

    return {
        "generation": checkpoint.get("generation", 0),
        "fingerprint": checkpoint.get("fingerprint", "unknown"),
        "hard_constraints_ok": (total_non_finite == 0 and total_q8_8_overflows == 0),
        "stocks": {
            "total_swarm_params": total_swarm_params,
            "mean_sparsity": round(mean_sparsity, 6),
            "non_finite_count": total_non_finite,
            "q8_8_overflows": total_q8_8_overflows,
            "active_rules": rule_stats["total_rules"],
            "avoid_lessons": rule_stats["avoid_lessons"],
            "verified_skills": skills_count,
            "node3_motor_precision": motor_stats["precision"],
            "top_target": rule_stats["top_target"],
            "top_target_share": rule_stats["top_target_share"],
            "semantic_diversity": rule_stats["semantic_diversity"],
        },
        "nodes": node_stats,
        "rules": rule_stats,
        "motor": motor_stats,
        "probe": {
            "executed": probe_executed,
            "multihop_accuracy": round(multihop_acc, 6),
            "bram_recall": round(bram_recall, 6),
            "kalman_residual_mse": round(kalman_mse, 6),
        },
    }

