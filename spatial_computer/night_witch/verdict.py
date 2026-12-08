from typing import Any, Dict

def evaluate_eef_value(
    candidate_metrics: Dict[str, Any],
    oracle_diff: Dict[str, Any],
) -> Dict[str, float]:
    """Compute Entropy Engine Framework V(a) = B(a) - C(a) - R(a) - O(a)."""
    stocks = candidate_metrics["stocks"]
    probe = candidate_metrics["probe"]

    if not oracle_diff.get("has_baseline", False):
        # Genesis baseline: value comes from valid probe accuracy, motor precision & diversity
        benefit = (
            0.45 * probe["multihop_accuracy"]
            + 0.25 * probe["bram_recall"]
            + 0.20 * min(1.0, stocks["node3_motor_precision"])
            + 0.10 * stocks.get("semantic_diversity", 1.0)
        )
        cost = 0.05 * (1.0 - stocks["mean_sparsity"])
        risk = 0.0 if candidate_metrics["hard_constraints_ok"] else 1.0
        opp_cost = 0.0
    else:
        deltas = oracle_diff["deltas"]
        regressions = oracle_diff.get("regressions", [])

        # B(a): Measured gains in reasoning, motor precision, sparsity, skills, rules & diversity
        rule_gain = (max(0, deltas["active_rules"]) * 0.004) if not regressions else 0.0
        diversity_gain = max(0.0, deltas.get("semantic_diversity", 0.0)) * 0.5
        benefit = (
            max(0.0, deltas["multihop_accuracy"]) * 2.0
            + max(0.0, deltas["node3_motor_precision"]) * 1.5
            + max(0.0, deltas["bram_recall"]) * 1.0
            + max(0.0, deltas["sparsity"]) * 0.4
            + max(0, deltas["verified_skills"]) * 0.05
            + min(0.25, rule_gain)
            + diversity_gain
        )
        # C(a): Complexity & compute bloat penalty (EEF Sufficient Complexity)
        cost = max(0.0, deltas["param_growth_ratio"]) * 0.5
        # R(a): Downside risk penalty from detected regressions
        risk = len(regressions) * 0.35
        # O(a): Opportunity cost from lower sparsity or increased hub concentration
        opp_cost = (
            max(0.0, -deltas["sparsity"]) * 0.25
            + max(0.0, deltas.get("top_target_share", 0.0)) * 0.20
        )

    net_value = round(benefit - cost - risk - opp_cost, 6)
    return {
        "B_benefit": round(benefit, 6),
        "C_cost": round(cost, 6),
        "R_risk": round(risk, 6),
        "O_opportunity_cost": round(opp_cost, 6),
        "V_net": net_value,
    }

def decide(
    candidate_metrics: Dict[str, Any],
    oracle_diff: Dict[str, Any],
    damping_threshold: float = 0.0,
) -> Dict[str, Any]:
    """Issue final PROMOTED or REJECTED verdict enforcing EEF hard constraints & damping."""
    # EEF Rule 01: Protect hard constraints (NaN/Inf or Q8.8 fixed-point overflow = instant veto)
    if not candidate_metrics.get("hard_constraints_ok", False):
        return {
            "status": "REJECTED",
            "reason": "EEF Rule 01 Violation: Non-finite values or Q8.8 fixed-point overflow detected.",
            "eef_economics": {"V_net": -1.0},
            "regressions": oracle_diff.get("regressions", []),
        }

    econ = evaluate_eef_value(candidate_metrics, oracle_diff)
    regressions = oracle_diff.get("regressions", [])

    # Genesis admission (no prior champion)
    if not oracle_diff.get("has_baseline", False):
        promoted = econ["V_net"] > 0.0
        reason = (
            "Genesis baseline validated and admitted as initial champion."
            if promoted
            else "Genesis candidate failed minimum viability score."
        )
        return {
            "status": "PROMOTED" if promoted else "REJECTED",
            "reason": reason,
            "eef_economics": econ,
            "regressions": regressions,
        }

    # EEF Damping & Regression Guard: reject if regressions exist or V(a) < damping_threshold
    if regressions:
        return {
            "status": "REJECTED",
            "reason": f"Regression detected: {'; '.join(regressions)}",
            "eef_economics": econ,
            "regressions": regressions,
        }

    if econ["V_net"] < damping_threshold:
        return {
            "status": "REJECTED",
            "reason": f"Insufficient net EEF value V(a)={econ['V_net']} < {damping_threshold} (damping).",
            "eef_economics": econ,
            "regressions": regressions,
        }

    return {
        "status": "PROMOTED",
        "reason": f"Candidate passed all EEF checks with net value V(a)={econ['V_net']}.",
        "eef_economics": econ,
        "regressions": [],
    }

