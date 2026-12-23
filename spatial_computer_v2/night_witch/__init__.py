"""NIGHTWITCH // VPL Autonomous Performance Auditor & Survival Gatekeeper."""

from typing import Any

__version__ = "0.1.0"

__all__ = [
    "archive",
    "lab",
    "metrics",
    "oracle",
    "probe",
    "verdict",
    "run_audit",
]


def run_audit(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Lazy entry point to avoid circular imports when loading night_witch submodules."""
    from spatial_computer.night_witch.cli import run_audit as _run_audit

    return _run_audit(*args, **kwargs)

