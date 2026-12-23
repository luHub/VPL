from typing import Any, Dict, List

def compare_generations(
    champion_metrics: Dict[str, Any],
    candidate_metrics: Dict[str, Any],
    max_recall_drop: float = 0.03,
    max_motor_drop: float = 0.02,
    max_concentration_spike: float = 0.05,
) -> Dict[str, Any]:
    """Compare Gen N (champion) vs Gen N+1 (candidate) to expose silent forgetting, bloat & hub collapse."""
    champ_stocks = champion_metrics["stocks"]
    cand_stocks = candidate_metrics["stocks"]
    champ_probe = champion_metrics["probe"]
    cand_probe = candidate_metrics["probe"]

    regressions: List[str] = []

    # 1. Multi-hop inference regression (e.g., post-REM pruning erased bridge rules)
    acc_delta = round(cand_probe["multihop_accuracy"] - champ_probe["multihop_accuracy"], 6)
    if acc_delta < -max_recall_drop:
        regressions.append(
            f"multihop_accuracy dropped by {abs(acc_delta):.2%} "
            f"({champ_probe['multihop_accuracy']:.2%} -> {cand_probe['multihop_accuracy']:.2%})"
        )

    # 2. BRAM orthogonality collision regression
    bram_delta = round(cand_probe["bram_recall"] - champ_probe["bram_recall"], 6)
    if bram_delta < -max_recall_drop:
        regressions.append(
            f"bram_orthogonality dropped by {abs(bram_delta):.2%}"
        )

    # 3. Node 3 embodied IK/rover motor precision regression
    motor_delta = round(
        cand_stocks["node3_motor_precision"] - champ_stocks["node3_motor_precision"], 6
    )
    if champ_stocks["node3_motor_precision"] > 0.0 and motor_delta < -max_motor_drop:
        regressions.append(
            f"node3_motor_precision dropped by {abs(motor_delta):.2%}"
        )

    # 4. Grounded rule loss check (EEF Stock depletion)
    rule_delta = cand_stocks["active_rules"] - champ_stocks["active_rules"]
    if champ_stocks["active_rules"] >= 5 and rule_delta < -int(0.15 * champ_stocks["active_rules"]):
        regressions.append(
            f"active_rules depleted ({champ_stocks['active_rules']} -> {cand_stocks['active_rules']})"
        )

    # 5. EEF Pillar 06 Rebalancing: detect worsening hub concentration (e.g., JUMP collapse)
    champ_share = float(champ_stocks.get("top_target_share", 0.0))
    cand_share = float(cand_stocks.get("top_target_share", 0.0))
    concentration_delta = round(cand_share - champ_share, 6)
    diversity_delta = round(-concentration_delta, 6)

    if cand_share > 0.45 and concentration_delta > max_concentration_spike:
        regressions.append(
            f"hub_concentration spiked on '{cand_stocks.get('top_target')}' "
            f"({champ_share:.1%} -> {cand_share:.1%})"
        )

    # 6. Parameter/Neuron bloat ratio (EEF Sufficient Complexity check)
    champ_params = max(1, champ_stocks["total_swarm_params"])
    param_growth_ratio = round((cand_stocks["total_swarm_params"] - champ_params) / champ_params, 6)

    return {
        "has_baseline": True,
        "regressions": regressions,
        "deltas": {
            "multihop_accuracy": acc_delta,
            "bram_recall": bram_delta,
            "node3_motor_precision": motor_delta,
            "active_rules": rule_delta,
            "verified_skills": cand_stocks["verified_skills"] - champ_stocks["verified_skills"],
            "sparsity": round(cand_stocks["mean_sparsity"] - champ_stocks["mean_sparsity"], 6),
            "semantic_diversity": diversity_delta,
            "top_target_share": concentration_delta,
            "param_growth_ratio": param_growth_ratio,
        },
    }

