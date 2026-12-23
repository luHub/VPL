import json
import os
import subprocess
import sys
from pathlib import Path

NW_ROOT = Path(__file__).resolve().parent
REPO_ROOT = NW_ROOT.parent.parent
STORE_DIR = NW_ROOT / "store"
AUDITS_DIR = STORE_DIR / "audits"
LOCK_FILE = STORE_DIR / ".audit.lock"
LOG_FILE = STORE_DIR / "nightwitch.log"

def trigger_background_audit(
    quantize_q8_8: bool = True,
    rollback_on_reject: bool = False,
    auto_prune: bool = False,
) -> bool:
    """Spawn an asynchronous offline NIGHTWITCH audit without stalling VPL's 16-tick loop."""
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists():
        return False

    LOCK_FILE.write_text(str(os.getpid()), encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "spatial_computer_v2.night_witch.cli",
        "--snapshot-live",
        "--quantize",
        "q8.8" if quantize_q8_8 else "none",
    ]
    if rollback_on_reject:
        cmd.append("--rollback-on-reject")
    if auto_prune:
        cmd.extend(["--prune", "--max-idle-cycles", "10"])

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)

    try:
        log_handle = LOG_FILE.open("a", encoding="utf-8")
        subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return True
    except Exception:
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()
        return False

def read_latest_verdict_badge() -> tuple[str, str]:
    """Return (badge_text, hex_color) from NIGHTWITCH's latest audit verdict for VPL HUD."""
    if LOCK_FILE.exists():
        return ("NW: AUDITING...", "#e3b341")

    if not AUDITS_DIR.exists():
        return ("NW: STANDBY", "#8b949e")

    verdict_files = sorted(AUDITS_DIR.glob("*/verdict.json"), key=lambda p: p.stat().st_mtime)
    if not verdict_files:
        return ("NW: STANDBY", "#8b949e")

    try:
        data = json.loads(verdict_files[-1].read_text(encoding="utf-8"))
        v = data.get("verdict", {})
        status = v.get("status", "UNKNOWN")
        v_net = v.get("eef_economics", {}).get("V_net", 0.0)
        gen = data.get("generation", "?")

        if status == "PROMOTED":
            return (f"NW [G{gen}]: PROMOTED (V={v_net:+.3f})", "#3fb950")
        if status == "REJECTED":
            return (f"NW [G{gen}]: REJECTED (V={v_net:+.3f})", "#f85149")
        return (f"NW [G{gen}]: {status}", "#79c0ff")
    except Exception:
        return ("NW: STANDBY", "#8b949e")

