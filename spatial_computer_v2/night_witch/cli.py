import argparse
import json
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from spatial_computer_v2.night_witch import archive, lab, metrics, oracle, probe, prune, verdict

_RUNNING = True

def _handle_stop_signal(signum: int, frame: Any) -> None:
    global _RUNNING
    _RUNNING = False

def _live_files_mtime() -> float:
    """Return the latest modification timestamp across all live VPL flash & rule files."""
    try:
        live_dir = archive.resolve_live_flash_dir()
    except FileNotFoundError:
        return 0.0

    latest = 0.0
    for fname in (*archive.NODE_FILES.values(), *archive.SHARED_FILES):
        fpath = live_dir / fname
        if fpath.exists():
            latest = max(latest, fpath.stat().st_mtime)
    return latest

def run_audit(
    candidate_dir: Optional[Path] = None,
    champion_dir: Path = archive.CHAMPION_DIR,
    quantize_q8_8: bool = False,
    auto_snapshot: bool = False,
    rollback_on_reject: bool = False,
    run_prune: bool = False,
    max_idle_cycles: int = 10,
    sync_live: bool = False,
) -> Dict[str, Any]:
    """Execute a complete offline NIGHTWITCH audit, usage tracking, and pruning cycle."""
    if auto_snapshot or (candidate_dir is None and not run_prune):
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        candidate_dir = archive.snapshot_live_to_staging(tag=f"audit_{ts_tag}")
    elif candidate_dir is None and run_prune:
        if not champion_dir.exists():
            raise FileNotFoundError(
                f"No champion found at {champion_dir}. Run with --snapshot-live first."
            )
        candidate_dir = champion_dir

    prune_summary: Optional[Dict[str, Any]] = None
    if run_prune:
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        candidate_dir, prune_summary = prune.create_pruned_candidate(
            source_dir=candidate_dir,
            tag=f"pruned_{ts_tag}",
            max_idle_cycles=max_idle_cycles,
        )

    cand_state = archive.load_checkpoint(candidate_dir)
    champ_state = archive.load_checkpoint(champion_dir) if champion_dir.exists() else None

    baseline_for_lab = champ_state if champ_state is not None else cand_state
    suite = lab.build_test_suite(baseline_for_lab)

    cand_probe = probe.evaluate_headless(cand_state, suite, quantize_q8_8=quantize_q8_8)

    if not run_prune and isinstance(cand_state.get("rules"), dict):
        archive.update_rule_usage(
            active_rules=cand_state["rules"],
            fired_rules=cand_probe.get("fired_rules", []),
        )

    cand_metrics = metrics.compute_all(cand_state, cand_probe)

    unchanged_against_champion = (
        champ_state is not None
        and cand_state["fingerprint"] == champ_state["fingerprint"]
        and cand_state["rules"] == champ_state["rules"]
        and not run_prune
    )

    if unchanged_against_champion:
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "generation": cand_state["generation"],
            "fingerprint": cand_state["fingerprint"],
            "active_nodes": cand_state["active_nodes"],
            "prune_summary": None,
            "synced_live_dir": None,
            "verdict": {
                "status": "NO_CHANGE",
                "reason": "Swarm state identical to current champion; usage ledger updated.",
                "eef_economics": {"V_net": 0.0},
                "regressions": [],
            },
            "metrics": cand_metrics,
            "oracle_diff": {"has_baseline": True, "regressions": [], "deltas": {}},
            "repurposed": [],
        }

    if champ_state is not None:
        champ_probe = probe.evaluate_headless(champ_state, suite, quantize_q8_8=quantize_q8_8)
        champ_metrics = metrics.compute_all(champ_state, champ_probe)
        diff = oracle.compare_generations(champ_metrics, cand_metrics)
    else:
        diff = {"has_baseline": False, "regressions": [], "deltas": {}}

    decision = verdict.decide(cand_metrics, diff)
    gen = cand_state["generation"]
    repurposed: list[str] = []
    synced_to: Optional[str] = None

    if decision["status"] == "PROMOTED":
        archive.promote_champion(candidate_dir, champion_dir)
        if sync_live:
            synced_to = str(archive.restore_champion_to_live(champion_dir))
    else:
        rej_tag = f"gen_{gen}_{cand_state['fingerprint']}"
        rej_path = archive.quarantine_rejected(candidate_dir, tag=rej_tag)
        if champion_dir.exists():
            repurposed = archive.repurpose_artifacts(rej_path, champion_dir)
            if rollback_on_reject:
                synced_to = str(archive.restore_champion_to_live(champion_dir))

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "generation": gen,
        "fingerprint": cand_state["fingerprint"],
        "active_nodes": cand_state["active_nodes"],
        "prune_summary": prune_summary,
        "synced_live_dir": synced_to,
        "verdict": decision,
        "metrics": cand_metrics,
        "oracle_diff": diff,
        "repurposed": repurposed,
    }

    audit_run_dir = archive.STORE_DIR / "audits" / f"gen_{gen}_{cand_state['fingerprint']}"
    audit_run_dir.mkdir(parents=True, exist_ok=True)
    (audit_run_dir / "verdict.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_text = decision["reason"]
    if prune_summary:
        summary_text += (
            f" | Pruned {prune_summary['rules_removed']} rules, "
            f"{prune_summary['weights_zeroed']} weights, "
            f"{prune_summary['bram_slots_freed']} BRAM slots."
        )

    archive.append_journal(
        {
            "status": decision["status"],
            "generation": gen,
            "fingerprint": cand_state["fingerprint"],
            "active_nodes": cand_state["active_nodes"],
            "summary": summary_text,
            "repurposed": repurposed,
        }
    )

    return report
def watch_loop(args: argparse.Namespace) -> None:
    """Continuously watch live VPL flash files and audit whenever new checkpoints land."""
    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    last_seen_mtime = 0.0
    print(f"[NIGHTWITCH DAEMON] Watching VPL flash files every {args.interval}s (Ctrl+C to stop)...", flush=True)

    while _RUNNING:
        current_mtime = _live_files_mtime()
        if current_mtime > last_seen_mtime:
            # Debounce 1.0s so VPL finishes writing all .npz + JSON files before snapshotting
            time.sleep(1.0)
            current_mtime = _live_files_mtime()
            try:
                report = run_audit(
                    candidate_dir=None,
                    champion_dir=args.champion,
                    quantize_q8_8=(args.quantize == "q8.8"),
                    auto_snapshot=True,
                    rollback_on_reject=args.rollback_on_reject,
                    run_prune=args.prune,
                    max_idle_cycles=args.max_idle_cycles,
                    sync_live=args.sync_live,
                )
                v = report["verdict"]
                print(
                    f"[NIGHTWITCH] Gen {report['generation']} -> {v['status']} "
                    f"(V={v['eef_economics'].get('V_net', 0.0):+.4f})",
                    flush=True,
                )
                last_seen_mtime = _live_files_mtime()
            except Exception as exc:
                print(f"[NIGHTWITCH ERROR] Audit failed: {exc}", flush=True)
                last_seen_mtime = current_mtime

        time.sleep(args.interval)

    print("[NIGHTWITCH DAEMON] Stopped cleanly.", flush=True)

def main() -> None:
    lock_file = archive.STORE_DIR / ".audit.lock"
    try:
        parser = argparse.ArgumentParser(description="NIGHTWITCH // VPL Offline Performance Auditor")
        parser.add_argument("--candidate", type=Path, default=None, help="Path to candidate checkpoint directory")
        parser.add_argument("--snapshot-live", action="store_true", help="Snapshot live vpl_qspi_flash_node*.npz")
        parser.add_argument("--watch", action="store_true", help="Run continuously as a background daemon")
        parser.add_argument("--interval", type=float, default=5.0, help="Polling interval in seconds for --watch")
        parser.add_argument("--prune", action="store_true", help="Prune noisy/decayed rules & duplicate BRAM slots")
        parser.add_argument("--max-idle-cycles", type=int, default=10, help="Audits without firing before rule decay")
        parser.add_argument("--sync-live", action="store_true", help="Write promoted champion back to live VPL dir")
        parser.add_argument("--champion", type=Path, default=archive.CHAMPION_DIR, help="Path to champion directory")
        parser.add_argument("--quantize", choices=["none", "q8.8"], default="none", help="Run Q8.8 FPGA check")
        parser.add_argument("--rollback-on-reject", action="store_true", help="Restore champion on rejection")
        args = parser.parse_args()

        if args.watch:
            watch_loop(args)
            return

        report = run_audit(
            candidate_dir=args.candidate,
            champion_dir=args.champion,
            quantize_q8_8=(args.quantize == "q8.8"),
            auto_snapshot=args.snapshot_live,
            rollback_on_reject=args.rollback_on_reject,
            run_prune=args.prune,
            max_idle_cycles=args.max_idle_cycles,
            sync_live=args.sync_live,
        )
        output: Dict[str, Any] = {"verdict": report["verdict"]}
        if report["prune_summary"] is not None:
            output["prune_summary"] = report["prune_summary"]
        if report["synced_live_dir"] is not None:
            output["synced_live_dir"] = report["synced_live_dir"]
        print(json.dumps(output, indent=2))
    finally:
        if lock_file.exists():
            lock_file.unlink()

if __name__ == "__main__":
    main()

