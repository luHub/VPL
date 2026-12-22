import random
from typing import Any, Dict, List, Tuple
import numpy as np


def extract_multihop_chains(rules: Any, max_depth: int = 3) -> List[List[str]]:
    """Walk vpl_swarm_rules.json to build real multi-hop inference chains (A => B => C)."""
    if not isinstance(rules, dict):
        return []

    adj: Dict[str, List[str]] = {}
    for k, v in rules.items():
        if str(k).startswith("AVOID_"):
            continue
        if isinstance(v, list):
            adj[str(k)] = [str(x) for x in v if not str(x).startswith("AVOID_")]
        elif isinstance(v, dict):
            adj[str(k)] = [str(x) for x in v.keys() if not str(x).startswith("AVOID_")]
        elif v is not None:
            adj[str(k)] = [str(v)]

    chains: List[List[str]] = []
    for start in sorted(adj.keys()):
        stack: List[Tuple[str, List[str]]] = [(start, [start])]
        while stack:
            node, path = stack.pop()
            if len(path) >= 2:
                chains.append(path)
            if len(path) >= max_depth:
                continue
            for nxt in adj.get(node, []):
                if nxt not in path:  # prevent cycles
                    stack.append((nxt, path + [nxt]))
    return chains


def build_test_suite(checkpoint: Dict[str, Any], seed: int | None = None) -> Dict[str, Any]:
    """Generate procedural validation batteries so VPL cannot memorize static tests."""
    gen = int(checkpoint.get("generation", 0))
    resolved_seed = seed if seed is not None else (1337 + gen * 31)
    rng = random.Random(resolved_seed)
    np_rng = np.random.default_rng(resolved_seed)

    # 1. Held-out multi-hop inference chains (sampled up to 100 chains for broad rule coverage)
    all_chains = extract_multihop_chains(checkpoint.get("rules", {}), max_depth=3)
    rng.shuffle(all_chains)
    eval_chains = all_chains[: min(2500, len(all_chains))]

    # 2. Adversarial contradiction probes (EEF: quarantine circular/broken curiosity)
    contradiction_probes = [
        ("FALSE_PREMISE_ALPHA", "NON_EXISTENT_OMEGA"),
        ("AVOID_ZERO_DIVISION", "INVALID_TRANSITION"),
    ]

    # 3. Synthetic 8D sensory vectors for Worker 3 learned_skills/ & Kalman noise stability
    clean_vectors = np_rng.uniform(-1.0, 1.0, size=(16, 8)).astype(np.float32)
    noise = np_rng.normal(0.0, 0.08, size=(16, 8)).astype(np.float32)
    noisy_vectors = np.clip(clean_vectors + noise, -1.0, 1.0)

    return {
        "seed": resolved_seed,
        "generation": gen,
        "multihop_chains": eval_chains,
        "contradiction_probes": contradiction_probes,
        "sensory_clean_8d": clean_vectors,
        "sensory_noisy_8d": noisy_vectors,
    }

