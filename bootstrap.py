#!/usr/bin/env python3
"""
bootstrap.py – Cross-platform dependency checker + installer for FRIDAY
======================================================================
Runs *before* the assistant starts so the user never has to manually
set up the toolchain.  Safe to re-run — it skips work that's already done.

What it checks / installs
------------------------
System-level (per OS):
    - Python 3.12+          (required — aborts if missing)
    - pip / venv            (bootstraps Python tooling)
    - PortAudio              (sounddevice dependency for mic access)
    - espeak-ng              (Kokoro's phonemizer backend)
    - ffmpeg                 (Whisper audio decoding fallback)

Python-level (inside a project-local ``.venv``):
    - All deps from ``pyproject.toml`` (pip install -e .)
    - Kokoro + Whisper model artefacts downloaded on first TTS/STT call
      (handled lazily by the engine modules; bootstrap pre-warms them
      so the first Friday start has zero download hiccups.)

Cross-platform: works on Windows (winget/choco), macOS (brew),
Linux (apt/dnf/pacman).

Usage:
    python bootstrap.py                # check + install everything
    python bootstrap.py --skip-system  # only refresh Python deps in .venv
    python bootstrap.py --check-only   # report only, do not install

Exit code:
    0  everything ready (or made ready this run)
    1  unrecoverable setup error (missing Python, OS unsupported, etc.)
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from typing import Iterable

# ── Constants ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
VENV_DIR = PROJECT_ROOT / ".venv"
REQ_PYTHON_MAJOR = 3
REQ_PYTHON_MINOR = 12

# ANSI colour helpers (best-effort; degrade gracefully on Windows cmd).
_USE_COLOUR = sys.stdout.isatty()
if os.name == "nt":
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        _USE_COLOUR = False


def _c(code: str, msg: str) -> str:
    return f"\033[{code}m{msg}\033[0m" if _USE_COLOUR else msg


def info(msg: str) -> None:    print(_c("36", "• " + msg))
def ok(msg: str) -> None:      print(_c("32", "✓ " + msg))
def warn(msg: str) -> None:   print(_c("33", "! " + msg))
def err(msg: str) -> None:     print(_c("31", "✗ " + msg))
def header(msg: str) -> None:  print(_c("35", f"\n=== {msg} ==="))


# ── Helpers ────────────────────────────────────────────────────────────
def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """Run a command, capturing output. Raises on non-zero exit."""
    kw.setdefault("check", True)
    kw.setdefault("capture_output", True)
    kw.setdefault("text", True)
    return subprocess.run(cmd, **kw)


def have(cmd: str) -> bool:
    """Return True if ``cmd`` is resolvable on PATH."""
    return shutil.which(cmd) is not None


# ── 1. Python version ──────────────────────────────────────────────────
def check_python() -> bool:
    header("Python interpreter")
    v = sys.version_info
    info(f"Found Python {v.major}.{v.minor}.{v.micro} at {sys.executable}")
    if v.major < REQ_PYTHON_MAJOR or (v.major == REQ_PYTHON_MAJOR and v.minor < REQ_PYTHON_MINOR):
        err(f"FRIDAY needs Python >= {REQ_PYTHON_MAJOR}.{REQ_PYTHON_MINOR}. "
            f"You have {v.major}.{v.minor}.")
        return False
    ok(f"Python {v.major}.{v.minor}.{v.micro} OK")
    return True


# ── 2. OS detection + system deps ──────────────────────────────────────
def detect_os() -> str:
    """Return one of: 'windows', 'macos', 'linux_debian', 'linux_fedora',
    'linux_arch', 'unknown'."""
    if os.name == "nt":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("linux"):
        # Look for a distro identifier.
        for line in _read_file("/etc/os-release"):
            if line.startswith("ID="):
                dist = line.split("=", 1)[1].strip().strip('"').lower()
                if dist in {"ubuntu", "debian", "linuxmint", "pop", "raspbian"}:
                    return "linux_debian"
                if dist in {"fedora", "rhel", "centos", "rocky", "alma"}:
                    return "linux_fedora"
                if dist in {"arch", "manjaro", "endeavouros"}:
                    return "linux_arch"
    return "unknown"


def _read_file(path: str) -> Iterable[str]:
    try:
        with open(path, encoding="utf-8") as f:
            return f.readlines()
    except OSError:
        return []


SYSTEM_PACKAGES: dict[str, dict[str, list[str]]] = {
    # OS   -> { binary | python_module: [package_name(s)] }
    "windows": {
        # Windows: typically pre-installed via python.org installer + winget.
        # We list winget package ids for things that *aren't* bundled.
        "espeak-ng":   ["espeak-ng"],        # not commonly installed; optional for Kokoro
        "ffmpeg":      ["Gyan.FFmpeg"],       # winget id
    },
    "macos": {
        "espeak":      ["espeak-ng"],         # Homebrew formula
        "ffmpeg":      ["ffmpeg"],
        "portaudio":   ["portaudio"],         # Homebrew formula (sounddevice dep)
    },
    "linux_debian": {
        "espeak-ng":   ["espeak-ng"],
        "ffmpeg":      ["ffmpeg"],
        "libportaudio2": ["libportaudio2"],
        "libsndfile1":   ["libsndfile1"],
    },
    "linux_fedora": {
        "espeak-ng":   ["espeak-ng"],
        "ffmpeg":      ["ffmpeg"],
        "portaudio":   ["portaudio"],
        "libsndfile":  ["libsndfile"],
    },
    "linux_arch": {
        "espeak-ng":   ["espeak-ng"],
        "ffmpeg":      ["ffmpeg"],
        "portaudio":   ["portaudio"],
        "libsndfile":  ["libsndfile"],
    },
}

REQUIRED_SYSTEM_BINARIES: dict[str, list[str]] = {
    "windows":       [],                           # nothing strictly required
    "macos":         ["espeak-ng", "ffmpeg"],
    "linux_debian":  ["espeak-ng", "ffmpeg"],
    "linux_fedora":  ["espeak-ng", "ffmpeg"],
    "linux_arch":    ["espeak-ng", "ffmpeg"],
}


def install_windows(pkg_id: str) -> bool:
    """Try winget then chocolatey, in that order. Returns True on success."""
    if have("winget"):
        try:
            run(["winget", "install", "--id", pkg_id, "-e", "--silent",
                 "--accept-package-agreements", "--accept-source-agreements"])
            return True
        except subprocess.CalledProcessError:
            pass
    if have("choco"):
        try:
            run(["choco", "install", pkg_id, "-y", "--no-progress"])
            return True
        except subprocess.CalledProcessError:
            pass
    return False


def install_brew(formula: str) -> bool:
    if not have("brew"):
        warn("  Homebrew not found — install from https://brew.sh and re-run.")
        return False
    try:
        run(["brew", "install", formula])
        return True
    except subprocess.CalledProcessError:
        return False


def install_apt(pkg: str) -> bool:
    if not have("apt-get"):
        return False
    try:
        run(["sudo", "apt-get", "install", "-y", pkg], check=False)
        return True
    except subprocess.CalledProcessError:
        return False


def install_dnf(pkg: str) -> bool:
    try:
        run(["sudo", "dnf", "install", "-y", pkg], check=False)
        return True
    except subprocess.CalledProcessError:
        return False


def install_pacman(pkg: str) -> bool:
    try:
        run(["sudo", "pacman", "-S", "--noconfirm", pkg], check=False)
        return True
    except subprocess.CalledProcessError:
        return False


def install_system_package(os_id: str, binary_name: str) -> bool:
    """Install one missing system package for the given OS."""
    pkgs = SYSTEM_PACKAGES.get(os_id, {}).get(binary_name, [])
    if not pkgs:
        warn(f"  No system-package mapping for '{binary_name}' on {os_id}")
        return False
    info(f"  Installing {binary_name} via {os_id} package manager ...")
    if os_id == "windows":
        return install_windows(pkgs[0])
    if os_id == "macos":
        return install_brew(pkgs[0])
    if os_id == "linux_debian":
        return any(install_apt(p) for p in pkgs)
    if os_id == "linux_fedora":
        return any(install_dnf(p) for p in pkgs)
    if os_id == "linux_arch":
        return any(install_pacman(p) for p in pkgs)
    return False


def check_system_deps(check_only: bool, os_id: str | None = None) -> bool:
    header("System dependencies")
    os_id = os_id or detect_os()
    info(f"Detected OS: {os_id}")
    if os_id == "unknown":
        warn("Unknown/unrecognised OS — skipping system checks. "
             "If TTS/STT fails later, install espeak-ng + ffmpeg manually.")
        return True

    required = REQUIRED_SYSTEM_BINARIES.get(os_id, [])
    if not required:
        ok(f"No system binaries required on {os_id}.")
        return True

    all_ok = True
    for bin_name in required:
        if have(bin_name):
            ok(f"{bin_name} found")
            continue
        if check_only:
            warn(f"{bin_name} NOT found (check-only mode; not installing)")
            all_ok = False
            continue
        installed = install_system_package(os_id, bin_name)
        if installed and have(bin_name):
            ok(f"{bin_name} installed successfully")
        else:
            warn(f"{bin_name} not installed — please install manually: "
                 f"{SYSTEM_PACKAGES[os_id].get(bin_name, [])}")
            all_ok = False
    return all_ok


# ── 3. Virtualenv + Python deps ───────────────────────────────────────
def get_venv_python() -> Path:
    """Return the venv's python executable path (Windows: Scripts/python.exe)."""
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def ensure_venv() -> Path:
    """Create .venv if missing. Returns the path to its python executable."""
    header("Python virtual environment")
    py = get_venv_python()
    if VENV_DIR.exists() and py.exists():
        ok(f".venv exists at {VENV_DIR}")
        return py

    info(f"Creating virtualenv at {VENV_DIR} ...")
    try:
        venv.create(VENV_DIR, with_pip=True, clear=False, symlinks=os.name != "nt")
    except Exception as exc:
        err(f"Could not create .venv: {exc}")
        sys.exit(1)
    ok(".venv created")
    # Upgrade pip/setuptools/wheel inside the venv quietly.
    try:
        run([str(py), "-m", "pip", "install", "--upgrade", "--quiet",
             "pip", "setuptools", "wheel"])
    except subprocess.CalledProcessError as exc:
        warn(f"pip self-upgrade failed (continuing): {exc}")
    return py


def install_python_deps(venv_py: Path, check_only: bool = False) -> bool:
    """``pip install -e .`` inside the venv.  Returns True on success.

    Splits required vs. optional modules so a wheel-build failure on an
    optional dep (e.g. ``webrtcvad`` on a Windows box without MSVC) does
    not block the rest of the install.
    """
    header("Python dependencies (from pyproject.toml)")
    info("Checking installed modules ...")

    REQUIRED_MODULES = [
        "sounddevice", "numpy", "faster_whisper", "kokoro_onnx",
        "openwakeword", "onnxruntime", "openai", "httpx",
        "anyio", "typer", "rich", "pydantic", "pydantic_settings",
        "dotenv", "structlog", "loguru",
    ]
    OPTIONAL_MODULES = [
        "webrtcvad",          # C-extension — needs MSVC on Windows, brew on mac
        "nvidia_riva_client", # legacy path, only needed for stt_engine='riva'
        "phonemizer",         # used by kokoro; phonemizer-fork installs it
    ]

    missing_required = [m for m in REQUIRED_MODULES if not _venv_has_module(venv_py, m)]
    missing_optional = [m for m in OPTIONAL_MODULES if not _venv_has_module(venv_py, m)]

    if not missing_required and not missing_optional:
        ok("All required + optional Python modules already installed.")
        if check_only:
            return True
        # Still do a quick ``pip install -e .`` to pick up any edits to
        # pyproject.toml (e.g. new deps added since last bootstrap).
        info("Re-syncing pyproject.toml (no-op if nothing changed) ...")
        try:
            run([str(venv_py), "-m", "pip", "install", "--quiet", "-e",
                 str(PROJECT_ROOT)])
            ok("Deps in sync.")
            return True
        except subprocess.CalledProcessError as exc:
            err(f"Failed to sync deps: {exc}")
            return False

    if missing_required:
        info(f"Missing REQUIRED modules: {', '.join(missing_required)}")
    if missing_optional:
        warn(f"Missing OPTIONAL modules (will attempt install but won't block): "
             f"{', '.join(missing_optional)}")
        warn("  The recorder gracefully degrades to energy-based VAD when "
             "webrtcvad is unavailable; TTS/STT still work without it.")

    if check_only:
        if missing_required:
            warn(f"Required deps missing (check-only mode; not installing).")
            return False
        return True

    # Install everything via pip install -e . — this resolves all
    # dependencies from pyproject.toml.  If it fails (likely due to an
    # optional wheel build), retry installing just the required ones
    # individually so the failure is isolated.
    info("Installing all deps via `pip install -e .` ...")
    main_result = True
    try:
        run([str(venv_py), "-m", "pip", "install", "--quiet", "-e", str(PROJECT_ROOT)])
        ok("All deps installed via pyproject.toml.")
    except subprocess.CalledProcessError as exc:
        msg = (exc.stderr or "")[-400:]
        warn(f"`pip install -e .` failed (likely an optional wheel build).")
        warn(f"  tail of error: {msg.strip()}")
        # Retry each required module one-by-one so a build failure on
        # ``webrtcvad`` (optional) doesn't block ``sounddevice`` etc.
        info("Retrying REQUIRED modules individually ...")
        for mod in missing_required:
            pkg_name = _module_to_pip_name(mod)
            try:
                run([str(venv_py), "-m", "pip", "install", "--quiet", pkg_name])
                ok(f"{pkg_name} installed")
            except subprocess.CalledProcessError:
                err(f"Could not install required module {pkg_name}")
                main_result = False

    if main_result:
        ok("Python dependencies installed.")
    else:
        err("Some required Python dependencies failed to install.")
    return main_result


def _venv_has_module(venv_py: Path, module: str) -> bool:
    try:
        subprocess.run(
            [str(venv_py), "-c", f"import {module}"],
            check=True, capture_output=True,
        )
        return True
    except subprocess.CalledProcessError:
        return False


# Maps import-name -> pip package name when they differ.
_MODULE_TO_PIP: dict[str, str] = {
    "dotenv": "python-dotenv",
    "pydantic_settings": "pydantic-settings",
    "faster_whisper": "faster-whisper",
    "kokoro_onnx": "kokoro-onnx",
    "nvidia_riva_client": "nvidia-riva-client",
}


def _module_to_pip_name(module: str) -> str:
    return _MODULE_TO_PIP.get(module, module.replace("_", "-"))


# ── 4. Model artefact warmup ──────────────────────────────────────────
def warmup_models(venv_py: Path) -> None:
    """Pre-download Whisper + Kokoro model files in the background.

    The engine modules auto-download on first use; warming them up here
    avoids the 30–60 s download hang on the very first ``friday`` run.
    """
    header("Pre-warming model artefacts (optional)")
    info("Triggering Whisper 'base' model load (first run downloads ~145MB) ...")
    try:
        run([str(venv_py), "-c",
             "from faster_whisper import WhisperModel; "
             "WhisperModel('base', device='cpu', compute_type='int8')"],
            timeout=600)
        ok("Whisper model ready")
    except subprocess.CalledProcessError as exc:
        warn(f"Whisper warmup failed (will lazy-download later): {exc.stderr[:200]}")
    except subprocess.TimeoutExpired:
        warn("Whisper warmup timed out — will lazy-download on first use.")

    info("Triggering Kokoro model download (~80MB) ...")
    try:
        run([str(venv_py), "-c",
             "from config.settings import Settings; "
             "from speech.tts_kokoro import KokoroTTS; "
             "KokoroTTS(Settings()).synth_sync('hello')"],
            timeout=600, cwd=str(PROJECT_ROOT))
        ok("Kokoro model ready")
    except subprocess.CalledProcessError as exc:
        # Strip ANSI + truncate for readability
        msg = exc.stderr or ""
        warn(f"Kokoro warmup failed (will lazy-download later): {msg[:200]}")
    except subprocess.TimeoutExpired:
        warn("Kokoro warmup timed out — will lazy-download on first use.")


# ── 5. .env sanity ────────────────────────────────────────────────────
def check_env_file() -> None:
    header(".env file")
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        warn(".env not found — copy .env.example to .env and fill in your API keys.")
    else:
        ok(".env exists")


# ── Entrypoint ────────────────────────────────────────────────────────
def main() -> int:
    parser = argparse.ArgumentParser(description="FRIDAY bootstrap")
    parser.add_argument("--check-only", action="store_true",
                        help="Report missing deps but don't install anything")
    parser.add_argument("--skip-system", action="store_true",
                        help="Skip system-level checks (Python-only)")
    parser.add_argument("--skip-models", action="store_true",
                        help="Skip the model-artefact warmup step")
    args = parser.parse_args()

    print(_c("35", "\n┌─────────────────────────────────────────────┐"))
    print(_c("35", "│   FRIDAY bootstrap setup                    │"))
    print(_c("35", "└─────────────────────────────────────────────┘"))

    if not check_python():
        return 1

    if not args.skip_system:
        if not check_system_deps(args.check_only):
            warn("Some system deps missing — continuing anyway (engines may "
                 "gracefully degrade or fail at runtime).")

    venv_py = ensure_venv()
    if not install_python_deps(venv_py, check_only=args.check_only):
        if args.check_only:
            warn("Python deps missing (check-only mode).")
        else:
            err("Failed to install Python deps. Aborting.")
            return 1

    check_env_file()

    if not args.check_only and not args.skip_models:
        warmup_models(venv_py)

    header("Bootstrap complete")
    ok("FRIDAY is ready to run.")
    print(_c("36", "\n  Launch with:  python run.py --voice\n"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
