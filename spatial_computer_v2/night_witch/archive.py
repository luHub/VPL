import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

# Anchor all paths relative to spatial_computer/night_witch/archive.py
NW_ROOT = Path(__file__).resolve().parent          # spatial_computer/night_witch
SPATIAL_ROOT = NW_ROOT.parent                      # spatial_computer
REPO_ROOT = SPATIAL_ROOT.parent                    # VPL/
SIM_DIR = SPATIAL_ROOT / "sim"                     # spatial_computer/sim

# NIGHTWITCH isolated archive directories
STORE_DIR = NW_ROOT / "store"
CHAMPION_DIR = STORE_DIR / "champion"
STAGING_DIR = STORE_DIR / "staging"
REJECTED_DIR = STORE_DIR / "rejected"
JOURNAL_PATH = STORE_DIR / "audit_journal.md"
RULE_USAGE_PATH = STORE_DIR / "rule_usage.json"

NODE_FILES = {
    "node1": "vpl_qspi_flash_node1.npz",
    "node2": "vpl_qspi_flash_node2.npz",
    "node3": "vpl_qspi_flash_node3.npz",
}

NODE_RULE_FILES = {
    "node1": "vpl_qspi_flash_node1_rules.json",
    "node2": "vpl_qspi_flash_node2_rules.json",
    "node3": "vpl_qspi_flash_node3_rules.json",
}

SHARED_FILES = [
    "vpl_swarm_rules.json",
    "vpl_swarm_gen.json",
    "vpl_node3_motor_memory.json",
    *NODE_RULE_FILES.values(),
]

def _hash_files(paths: List[Path]) -> str:
    """Compute a deterministic SHA-256 short fingerprint across all present .npz files."""
    h = hashlib.sha256()
    for p in sorted(paths):
        if p.exists():
            h.update(p.name.encode("utf-8"))
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
    return h.hexdigest()[:16]

def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))

def resolve_live_flash_dir() -> Path:
    """Locate where VPL currently writes vpl_qspi_flash_node*.npz (sim/ or repo root)."""
    for candidate_dir in (SIM_DIR, REPO_ROOT):
        if any((candidate_dir / fname).exists() for fname in NODE_FILES.values()):
            return candidate_dir
    raise FileNotFoundError(
        f"Could not find vpl_qspi_flash_node*.npz in {SIM_DIR} or {REPO_ROOT}"
    )

def snapshot_live_to_staging(tag: str = "candidate") -> Path:
    """Copy live VPL .npz flash files, per-node rule files, JSON state, and skills into staging/."""
    live_dir = resolve_live_flash_dir()
    dest_dir = STAGING_DIR / tag
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    for fname in (*NODE_FILES.values(), *SHARED_FILES):
        src = live_dir / fname
        if src.exists():
            shutil.copy2(src, dest_dir / fname)

    skills_src = SIM_DIR / "learned_skills"
    if not skills_src.exists():
        skills_src = live_dir / "learned_skills"
    if skills_src.exists():
        shutil.copytree(skills_src, dest_dir / "learned_skills")

    return dest_dir

def _merge_checkpoint_rules(checkpoint_dir: Path) -> Dict[str, Any]:
    """Merge shared vpl_swarm_rules.json and per-node vpl_qspi_flash_node*_rules.json graphs."""
    merged: Dict[str, Any] = {}
    rule_sources = [checkpoint_dir / "vpl_swarm_rules.json"] + [
        checkpoint_dir / fname for fname in NODE_RULE_FILES.values()
    ]
    for rpath in rule_sources:
        data = _load_json(rpath, {})
        if isinstance(data, dict):
            for k, v in data.items():
                if k not in merged:
                    merged[k] = v
                elif isinstance(merged[k], list) and isinstance(v, list):
                    seen = set(str(x) for x in merged[k])
                    merged[k] = merged[k] + [x for x in v if str(x) not in seen]
    return merged

def write_checkpoint_rules(checkpoint_dir: Path, cleaned_rules: Dict[str, Any]) -> None:
    """Write pruned/updated rules back to all present rule JSON files in checkpoint_dir."""
    rule_targets = [checkpoint_dir / "vpl_swarm_rules.json"] + [
        checkpoint_dir / fname for fname in NODE_RULE_FILES.values()
    ]
    wrote_any = False
    for rpath in rule_targets:
        if rpath.exists():
            rpath.write_text(json.dumps(cleaned_rules, indent=2, sort_keys=True), encoding="utf-8")
            wrote_any = True
    if not wrote_any:
        (checkpoint_dir / "vpl_qspi_flash_node1_rules.json").write_text(
            json.dumps(cleaned_rules, indent=2, sort_keys=True), encoding="utf-8"
        )

def load_checkpoint(checkpoint_dir: Path) -> Dict[str, Any]:
    """Safely load a 3-node VPL Swarm snapshot (.npz flash images + per-node rules + JSON state)."""
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    nodes: Dict[str, Dict[str, np.ndarray]] = {}
    found_npz: List[Path] = []

    for node_id, filename in NODE_FILES.items():
        npz_path = checkpoint_dir / filename
        if npz_path.exists():
            found_npz.append(npz_path)
            with np.load(npz_path, allow_pickle=False) as data:
                nodes[node_id] = {k: data[k].copy() for k in data.files}

    if not nodes:
        raise FileNotFoundError(
            f"No QSPI flash images ({', '.join(NODE_FILES.values())}) found in {checkpoint_dir}"
        )

    rules = _merge_checkpoint_rules(checkpoint_dir)
    gen_meta = _load_json(checkpoint_dir / "vpl_swarm_gen.json", {"generation": 0})
    motor_mem = _load_json(checkpoint_dir / "vpl_node3_motor_memory.json", {})

    # Resolve true Swarm generation across vpl_swarm_gen.json and node .npz generation arrays
    npz_gens = [
        int(np.max(arr_dict["generation"]))
        for arr_dict in nodes.values()
        if "generation" in arr_dict and arr_dict["generation"].size > 0
    ]
    resolved_gen = max([int(gen_meta.get("generation", 0)), *npz_gens])

    skills_dir = checkpoint_dir / "learned_skills"
    skills = sorted(p.name for p in skills_dir.glob("*.py")) if skills_dir.exists() else []

    return {
        "source_dir": str(checkpoint_dir),
        "fingerprint": _hash_files(found_npz),
        "active_nodes": sorted(nodes.keys()),
        "generation": resolved_gen,
        "gen_meta": gen_meta,
        "nodes": nodes,
        "rules": rules,
        "motor_memory": motor_mem,
        "skills": skills,
    }
def update_rule_usage(
    active_rules: Dict[str, Any],
    fired_rules: List[str],
    usage_path: Path = RULE_USAGE_PATH,
) -> Dict[str, Dict[str, int]]:
    """Update hit counts and idle decay counters for all rules across the Swarm."""
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    ledger: Dict[str, Dict[str, int]] = _load_json(usage_path, {})
    fired_set = set(fired_rules)

    ledger = {k: v for k, v in ledger.items() if k in active_rules}

    for key in active_rules.keys():
        key_str = str(key)
        if key_str.startswith("AVOID_"):
            continue
        entry = ledger.setdefault(key_str, {"hits": 0, "idle_cycles": 0})
        if key_str in fired_set:
            entry["hits"] += 1
            entry["idle_cycles"] = 0
        else:
            entry["idle_cycles"] += 1

    usage_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return ledger

def promote_champion(candidate_dir: Path, champion_dir: Path = CHAMPION_DIR) -> None:
    """Atomically promote a verified 3-node Swarm snapshot to champion/."""
    champion_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = champion_dir.parent / f".tmp_{champion_dir.name}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shutil.copytree(candidate_dir, tmp_dir)
    if champion_dir.exists():
        shutil.rmtree(champion_dir)
    tmp_dir.rename(champion_dir)

def quarantine_rejected(candidate_dir: Path, tag: str) -> Path:
    """Move a rejected candidate checkpoint into rejected/<tag>/ for post-mortem & repurposing."""
    REJECTED_DIR.mkdir(parents=True, exist_ok=True)
    dest_dir = REJECTED_DIR / tag
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(candidate_dir, dest_dir)
    return dest_dir

def restore_champion_to_live(champion_dir: Path = CHAMPION_DIR) -> Path:
    """Rollback/Sync: write verified champion flash & rule files back to live VPL directory."""
    if not champion_dir.exists():
        raise FileNotFoundError(f"No champion snapshot available to restore at {champion_dir}")

    live_dir = resolve_live_flash_dir()
    for fname in (*NODE_FILES.values(), *SHARED_FILES):
        src = champion_dir / fname
        if src.exists():
            shutil.copy2(src, live_dir / fname)

    champ_skills = champion_dir / "learned_skills"
    live_skills = SIM_DIR / "learned_skills"
    if champ_skills.exists():
        if live_skills.exists():
            shutil.rmtree(live_skills)
        shutil.copytree(champ_skills, live_skills)

    return live_dir

def repurpose_artifacts(rejected_dir: Path, champion_dir: Path = CHAMPION_DIR) -> List[str]:
    """EEF Survival Rule: Harvest verified AST skills & AVOID lessons before retiring a failed branch."""
    repurposed: List[str] = []

    rej_skills = rejected_dir / "learned_skills"
    champ_skills = champion_dir / "learned_skills"
    if rej_skills.exists() and champion_dir.exists():
        champ_skills.mkdir(parents=True, exist_ok=True)
        for skill_file in rej_skills.glob("*.py"):
            target = champ_skills / skill_file.name
            if not target.exists():
                shutil.copy2(skill_file, target)
                repurposed.append(f"skill:{skill_file.name}")

    rej_rules = _merge_checkpoint_rules(rejected_dir)
    if rej_rules and champion_dir.exists():
        champ_rules = _merge_checkpoint_rules(champion_dir)
        updated = False
        for key, val in rej_rules.items():
            if str(key).startswith("AVOID_") and key not in champ_rules:
                champ_rules[key] = val
                repurposed.append(f"lesson:{key}")
                updated = True
        if updated:
            write_checkpoint_rules(champion_dir, champ_rules)

    return repurposed

def append_journal(entry: Dict[str, Any], journal_path: Path = JOURNAL_PATH) -> None:
    """Append a structured Markdown flight-recorder entry to audit_journal.md."""
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    status = entry.get("status", "UNKNOWN")
    gen = entry.get("generation", "?")
    active = ", ".join(entry.get("active_nodes", [])) or "none"
    summary = entry.get("summary", "No summary provided.")
    repurposed = entry.get("repurposed", [])

    block = (
        f"## [{ts}] Gen {gen} — **{status}**\n"
        f"- **Swarm Fingerprint:** `{entry.get('fingerprint', 'n/a')}` (Nodes: `{active}`)\n"
        f"- **Summary:** {summary}\n"
        f"- **Repurposed Potential:** {', '.join(repurposed) if repurposed else 'None'}\n\n"
    )
    with journal_path.open("a", encoding="utf-8") as f:
        f.write(block)

