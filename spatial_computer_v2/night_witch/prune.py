import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
import numpy as np

from spatial_computer_v2.night_witch import archive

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

# Matches VPL coined Consonant-Vowel proto-words like 'VI-KE-LE' or 'VO-ME-NO'
PROTO_WORD_RE = re.compile(r"^[A-Z]{2}(?:-[A-Z]{2}){1,4}$")


def _normalize_rule_key(text: str) -> str:
    """Canonicalize rule keys (uppercase, collapse whitespace, strip trailing punctuation)."""
    s = re.sub(r"\s+", " ", text.strip().upper())
    return s.strip(".,;:!?")


def _is_proto_word(canon_key: str) -> bool:
    return bool(PROTO_WORD_RE.match(canon_key))


def _dedupe_arrow_chain(chain_str: str, source_key_norm: str) -> str:
    """Remove repeated hops and self-loops inside 'A -> B -> C' target chains."""
    parts = [p.strip() for p in chain_str.split("->")]
    seen: Set[str] = {source_key_norm}
    unique_parts: List[str] = []
    for p in parts:
        norm_p = _normalize_rule_key(p)
        if norm_p and norm_p not in seen:
            seen.add(norm_p)
            unique_parts.append(p)
    return " -> ".join(unique_parts)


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
    max_proto_aliases: int = 3,
) -> Tuple[Dict[str, Any], List[str]]:
    """Strip repeated rules, excess proto-word synonyms, stopwords, code leaks, and stale rules."""
    if not isinstance(rules, dict):
        return {}, []

    usage_ledger = usage_ledger or {}
    cleaned: Dict[str, Any] = {}
    removed: List[str] = []
    seen_canonical_keys: Set[str] = set()
    proto_target_counts: Dict[str, int] = {}

    # Collect all nodes referenced as targets so terminal sink concepts (like JUMP) never decay
    referenced_targets: Set[str] = set()
    for v in rules.values():
        if isinstance(v, str):
            for part in v.split("->"):
                referenced_targets.add(_normalize_rule_key(part))
        elif isinstance(v, list):
            for x in v:
                for part in str(x).split("->"):
                    referenced_targets.add(_normalize_rule_key(part))

    # 1. Preserve all AVOID_<ERROR> guardrails first
    for k, v in rules.items():
        if str(k).startswith("AVOID_"):
            canon = _normalize_rule_key(str(k))
            if canon not in seen_canonical_keys:
                seen_canonical_keys.add(canon)
                cleaned[k] = v
            else:
                removed.append(f"{str(k)[:28]}:duplicate_avoid")

    # Sort active keys so highest-hit rules are evaluated first when capping proto-word synonyms
    sorted_items = sorted(
        ((k, v) for k, v in rules.items() if not str(k).startswith("AVOID_")),
        key=lambda kv: usage_ledger.get(str(kv[0]), {}).get("hits", 0),
        reverse=True,
    )

    # 2. Filter and deduplicate active symbolic rules
    for k, v in sorted_items:
        key_str = str(k)

        key_issue = _is_noisy_token(key_str, max_token_len=max_token_len)
        if key_issue is not None:
            removed.append(f"{key_str[:28]}:{key_issue}")
            continue

        canon_key = _normalize_rule_key(key_str)
        if canon_key in seen_canonical_keys:
            removed.append(f"{key_str[:28]}:duplicate_rule")
            continue

        stats = usage_ledger.get(key_str)
        if (
            stats is not None
            and stats.get("idle_cycles", 0) >= max_idle_cycles
            and canon_key not in referenced_targets
        ):
            removed.append(f"{key_str}:stale_idle_{stats['idle_cycles']}c")
            continue

        if v is None or (isinstance(v, (list, dict, str)) and len(v) == 0):
            removed.append(f"{key_str}:empty")
            continue

        if isinstance(v, str):
            val_str = _dedupe_arrow_chain(v.strip(), canon_key) if "->" in v else v.strip()
            canon_val = _normalize_rule_key(val_str)
            if not val_str or canon_val == canon_key:
                removed.append(f"{key_str}:self_loop")
                continue
            val_issue = _is_noisy_token(val_str, max_token_len=max_token_len)
            if val_issue is not None:
                removed.append(f"{key_str}:target_{val_issue}")
                continue

            # Cap redundant coined proto-words pointing to the exact same target (e.g. 'CONSIST')
            if _is_proto_word(canon_key):
                count = proto_target_counts.get(canon_val, 0)
                if count >= max_proto_aliases:
                    removed.append(f"{key_str}:redundant_proto_alias->{canon_val[:20]}")
                    continue
                proto_target_counts[canon_val] = count + 1

            seen_canonical_keys.add(canon_key)
            cleaned[k] = val_str

        elif isinstance(v, list):
            deduped = []
            seen_targets: Set[str] = {canon_key}
            for item in v:
                s = str(item).strip()
                if "->" in s:
                    s = _dedupe_arrow_chain(s, canon_key)
                norm_s = _normalize_rule_key(s)
                if s and norm_s not in seen_targets:
                    if _is_noisy_token(s, max_token_len=max_token_len) is None:
                        seen_targets.add(norm_s)
                        deduped.append(s)
            if not deduped:
                removed.append(f"{key_str}:no_valid_targets")
                continue
            seen_canonical_keys.add(canon_key)
            cleaned[k] = deduped
        else:
            seen_canonical_keys.add(canon_key)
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
            # 1. Zero out tiny synaptic drift below FPGA Q8.8 resolution (~0.0039)
            tiny_mask = (np.abs(arr_copy) > 0.0) & (np.abs(arr_copy) < zero_threshold)
            stats["weights_zeroed"] += int(np.count_nonzero(tiny_mask))
            arr_copy[tiny_mask] = 0.0

            # 2. Deduplicate near-identical rows in 2D BRAM/prototype tables (<= 2048 slots)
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


def _compact_swarm_gen(gen_path: Path, max_history: int = 50) -> bool:
    """Keep vpl_swarm_gen.json clean by preserving active generation & capping old history."""
    if not gen_path.exists():
        return False
    try:
        data = json.loads(gen_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False
        changed = False
        for list_key in ("history", "genomes", "lineage"):
            if isinstance(data.get(list_key), list) and len(data[list_key]) > max_history:
                data[list_key] = data[list_key][-max_history:]
                changed = True
        if changed:
            gen_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        return changed
    except Exception:
        return False


def create_pruned_candidate(
    source_dir: Path,
    tag: str = "pruned_candidate",
    zero_threshold: float = 1e-4,
    max_idle_cycles: int = 10,
    max_token_len: int = 180,
) -> Tuple[Path, Dict[str, Any]]:
    """Build a pruned staging checkpoint syncing vpl_swarm_rules.json, vpl_swarm_gen.json, & .npz."""
    state = archive.load_checkpoint(source_dir)
    dest_dir = archive.STAGING_DIR / tag
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(source_dir, dest_dir)

    # 1. Prune repeated/noisy/decayed rules & write to vpl_swarm_rules.json + node rule files
    usage_ledger = archive._load_json(archive.RULE_USAGE_PATH, {})
    cleaned_rules, removed_rules = find_useless_rules(
        state["rules"],
        usage_ledger=usage_ledger,
        max_idle_cycles=max_idle_cycles,
        max_token_len=max_token_len,
    )
    archive.write_checkpoint_rules(dest_dir, cleaned_rules)

    # 2. Compact vpl_swarm_gen.json history if bloated
    gen_compacted = _compact_swarm_gen(dest_dir / "vpl_swarm_gen.json")

    # 3. Prune synaptic noise, deduplicate BRAM rows, & sync embedded 'rules_json' inside .npz
    cleaned_rules_serialized = json.dumps(cleaned_rules, sort_keys=True)
    total_weights_zeroed = 0
    total_bram_freed = 0
    for node_id, filename in archive.NODE_FILES.items():
        if node_id in state["nodes"]:
            pruned_arrays, p_stats = prune_npz_arrays(
                state["nodes"][node_id],
                zero_threshold=zero_threshold,
            )
            if "rules_json" in pruned_arrays:
                pruned_arrays["rules_json"] = np.array(cleaned_rules_serialized)
            total_weights_zeroed += p_stats["weights_zeroed"]
            total_bram_freed += p_stats["bram_slots_freed"]
            np.savez(dest_dir / filename, **pruned_arrays)

    summary = {
        "rules_removed": len(removed_rules),
        "removed_rule_details": removed_rules[:30],
        "weights_zeroed": total_weights_zeroed,
        "bram_slots_freed": total_bram_freed,
        "gen_json_compacted": gen_compacted,
    }
    return dest_dir, summary

