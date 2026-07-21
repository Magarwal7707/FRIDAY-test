#!/usr/bin/env python3
"""
run.py – One-command launcher for FRIDAY
========================================
Runs the bootstrap (Python + system deps + project venv + model warmup)
and then launches the assistant through main.py.

Usage
-----
    python run.py              # text mode (no wake word, no mic)
    python run.py --voice      # voice mode (wake-word triggered)
    python run.py --no-wake     # voice mode, push-to-talk (press Enter)
    python run.py --check       # only run bootstrap, don't start Friday

All arguments except --check are forwarded to main.py, so anything
main.py accepts also works here:

    python run.py --voice --config /path/to/.env
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
VENV_PYTHON = (
    PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if os.name == "nt"
    else PROJECT_ROOT / ".venv" / "bin" / "python"
)


def _c(code: str, msg: str) -> str:
    return f"\033[{code}m{msg}\033[0m"


def run_step(label: str, cmd: list[str], **kw) -> int:
    """Run a step, surfacing failures with a coloured label."""
    print(_c("35", f"\n▶ {label}"))
    print(_c("90", "  $ " + " ".join(str(c) for c in cmd)))
    try:
        return subprocess.call(cmd, cwd=str(PROJECT_ROOT), **kw)
    except OSError as exc:
        print(_c("31", f"  ! {label} failed to start: {exc}"))
        return 1


def main() -> int:
    args = sys.argv[1:]
    check_only = "--check" in args
    if check_only:
        args = [a for a in args if a != "--check"]

    # ── Step 1: bootstrap ──────────────────────────────────────────────
    # Bootstrap runs in the *system* Python because the venv may not exist yet.
    print(_c("35", "\n┌─ FRIDAY launcher ─────────────────────────────┐"))
    print(_c("35", "│  Step 1/2: bootstrap (deps + venv + models) │"))
    print(_c("35", "└──────────────────────────────────────────────┘"))

    bootstrap_args = []
    if check_only:
        bootstrap_args.append("--check-only")
    rc = run_step("bootstrap", [sys.executable, str(PROJECT_ROOT / "bootstrap.py"), *bootstrap_args])
    if rc != 0:
        print(_c("31", "\n✗ Bootstrap failed. Fix the issues above and re-run."))
        return rc
    if check_only:
        print(_c("32", "\n✓ Bootstrap OK (--check). Not launching Friday."))
        return 0

    # ── Step 2: launch main.py inside the venv ─────────────────────────
    if not VENV_PYTHON.exists():
        print(_c("31",
                 f"\n✗ Expected venv Python at {VENV_PYTHON} but it doesn't "
                 "exist. Re-run `python bootstrap.py`."))
        return 1

    print(_c("35", "\n┌─ FRIDAY launcher ─────────────────────────────┐"))
    print(_c("35", "│  Step 2/2: start Friday                       │"))
    print(_c("35", "└──────────────────────────────────────────────┘"))

    main_args = list(args)
    # Default to voice mode if the user runs `python run.py` bare-handed.
    if not any(a.startswith("--voice") or a == "--no-wake" for a in args):
        print(_c("90", "  (no mode flag — add --voice for voice mode, defaulting to text/idle)"))

    return run_step("friday", [str(VENV_PYTHON), str(PROJECT_ROOT / "main.py"), *main_args])


if __name__ == "__main__":
    raise SystemExit(main())
