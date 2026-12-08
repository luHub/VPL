import shutil
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
import numpy as np

from spatial_computer.night_witch import archive

# High-frequency function words that create false semantic hubs in Wikipedia ingestion
STOPWORDS = {
    "THE", "AND", "OF", "TO", "IN", "A", "IS", "FOR", "ON", "WITH",
    "AS", "BY", "AT", "OR", "AN", "BE", "THIS", "THAT", "IT", "FROM",
    "ARE", "WAS", "WERE", "HAVE", "HAS", "HAD", "NOT", "BUT", "WHICH",
}

# Explicit Python & pseudocode syntax markers (keeps encyclopedic parentheticals like '(ALU)' safe)
CODE_MARKERS = (
    "WITH OPEN(", "JSON.DUMP(", "JSON.LOAD(", "SELF.", "NP.",
    "DEF ", "RETURN ", "IMPORT ", "LAMBDA ", "WHILE ", "ARRAY[",
    "==", "!=", "*=", "+=", "-=", "{", "}",
)

def _is_noisy_token(text: str, max_token_len: int) -> str | None:
    """Return a rejection tag if a rule key or target is malformed, code, stopword, or bloated."""
    s = text.strip()
    if not s:
        return "empty"
    if s.startswith('"') or '": "' in s or s.endswith('",') or s.endswith('"'):
        return "malformed_syntax"
    if len(s) > max_token_len:
        return f"oversized_{len(s)}c"

    upper = s.upper()
    if upper in STOPWORDS:
        return "stopword_hub"
    if any(marker in upper for marker in CODE_MARKERS):
        return "python_code_leak"
    return None

def find_useless_rules(
    rules: Dict[str, Any],
    usage_ledger: Dict[str, Dict[str, int]] | None = None,
    max_idle_cycles: int = 10,
    max_token_len: int = 180,
) -> Tuple[Dict[str, Any], List[str]]:
    """Strip stopwords, Python code leaks, malformed syntax, self-loops, and unreferenced stale rules."""
    if not isinstance(rules, dict):
        return {}, []

    usage_ledger = usage_ledger or {}
    cleaned: Dict[str, Any] = {}
    removed: List[str] = []

    # Collect all nodes referenced as targets so terminal sink concepts (like JUMP) never decay
    referenced_targets: Set[str] = set()
    for v in rules.values():
        if isinstance(v, str):
            referenced_targets.add(v.strip().upper())
        elif isinstance(v, list):
            referenced_targets.update(str(x).strip().upper() for x in v)

    # 1. Preserve all AVOID_<ERROR> guardrails first (EEF: protect hard constraints)
    for k, v in rules.items():
        if str(k).startswith("AVOID_"):
            cleaned[k] = v

    # 2. Filter active symbolic rules
    for k, v in rules.items():
        key_str = str(k)
        if key_str.startswith("AVOID_"):
            continue

        key_issue = _is_noisy_token(key_str, max_token_len=max_token_len)
        if key_issue is not None:
            removed.append(f"{key_str[:28]}:{key_issue}")
            continue

        stats = usage_ledger.get(key_str)
        if (
            stats is not None
            and stats.get("idle_cycles", 0) >= max_idle_cycles
            and key_str.strip().upper() not in referenced_targets
        ):
            removed.append(f"{key_str}:stale_idle_{stats['idle_cycles']}c")
            continue

        if v is None or (isinstance(v, (list, dict, str)) and len(v) == 0):
            removed.append(f"{key_str}:empty")
            continue

        if isinstance(v, str):
            val_str = v.strip()
            if val_str == key_str.strip():
                removed.append(f"{key_str}:self_loop")
                continue
            val_issue = _is_noisy_token(val_str, max_token_len=max_token_len)
            if val_issue is not None:
                removed.append(f"{key_str}:target_{val_issue}")
                continue
            cleaned[k] = v

        elif isinstance(v, list):
            deduped = []
            seen: Set[str] = set()
            for item in v:
                s = str(item).strip()
                if s and s != key_str.strip() and s not in seen:
                    if _is_noisy_token(s, max_token_len=max_token_len) is None:
                        seen.add(s)
                        deduped.append(item)
            if not deduped:
                removed.append(f"{key_str}:no_valid_targets")
                continue
            cleaned[k] = deduped
        else:
            cleaned[k] = v

    return cleaned, removed

def prune_npz_arrays(
    arrays: Dict[str, np.ndarray],
    zero_threshold: float = 1e-4,
    dedup_cosine_threshold: float = 0.995,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Zero out sub-threshold synaptic noise and deduplicate near-identical 2D BRAM rows."""
    pruned_arrays: Dict[str, np.ndarray] = {}
    stats = {"weights_zeroed": 0, "bram_slots_freed": 0}

    for name, arr in arrays.items():
        arr_copy = arr.copy()

        if np.issubdtype(arr_copy.dtype, np.floating) and arr_copy.size > 0:
            tiny_mask = (np.abs(arr_copy) > 0.0) & (np.abs(arr_copy) < zero_threshold)
            stats["weights_zeroed"] += int(np.count_nonzero(tiny_mask))
            arr_copy[tiny_mask] = 0.0

            if arr_copy.ndim == 2 and 4 <= arr_copy.shape[0] <= 2048 and arr_copy.shape[1] >= 4:
                norms = np.linalg.norm(arr_copy, axis=1)
                active_idx = np.where(norms > 1e-6)[0]
                if active_idx.size > 1:
                    normed = arr_copy[active_idx] / norms[active_idx, None]
                    sim = normed @ normed.T
                    for i in range(len(active_idx)):
                        if norms[active_idx[i]] == 0.0:
                            continue
                        for j in range(i + 1, len(active_idx)):
                            if sim[i, j] >= dedup_cosine_threshold:
                                arr_copy[active_idx[j]] = 0.0
                                norms[active_idx[j]] = 0.0
                                stats["bram_slots_freed"] += 1

        pruned_arrays[name] = arr_copy

    return pruned_arrays, stats

def create_pruned_candidate(
    source_dir: Path,
    tag: str = "pruned_candidate",
    zero_threshold: float = 1e-4,
    max_idle_cycles: int = 10,
    max_token_len: int = 180,
) -> Tuple[Path, Dict[str, Any]]:
    """Build a pruned staging checkpoint from source_dir ready for NIGHTWITCH verification."""
    state = archive.load_checkpoint(source_dir)
    dest_dir = archive.STAGING_DIR / tag
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(source_dir, dest_dir)

    usage_ledger = archive._load_json(archive.RULE_USAGE_PATH, {})
    cleaned_rules, removed_rules = find_useless_rules(
        state["rules"],
        usage_ledger=usage_ledger,
        max_idle_cycles=max_idle_cycles,
        max_token_len=max_token_len,
    )
    archive.write_checkpoint_rules(dest_dir, cleaned_rules)

    total_weights_zeroed = 0
    total_bram_freed = 0
    for node_id, filename in archive.NODE_FILES.items():
        if node_id in state["nodes"]:
            pruned_arrays, p_stats = prune_npz_arrays(
                state["nodes"][node_id],
                zero_threshold=zero_threshold,
            )
            total_weights_zeroed += p_stats["weights_zeroed"]
            total_bram_freed += p_stats["bram_slots_freed"]
            np.savez(dest_dir / filename, **pruned_arrays)

    summary = {
        "rules_removed": len(removed_rules),
        "removed_rule_details": removed_rules[:30],
        "weights_zeroed": total_weights_zeroed,
        "bram_slots_freed": total_bram_freed,
    }
    return dest_dir, summary

