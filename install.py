#!/usr/bin/env python3
"""
ClipAI Reframer — Universal Installer & Launcher
Works on Windows, macOS, and Linux.

Usage:
    python install.py          Install deps + launch GUI
    python install.py --install-only   Install deps only
    python install.py --launch-only    Launch without checking deps
"""

import sys
import os
import subprocess
import platform
import shutil
import urllib.request
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
LOGS_DIR = os.path.join(SCRIPT_DIR, "logs")

# ═══════════════════════════════════════════════════════════════
#  COLORS (cross-platform)
# ═══════════════════════════════════════════════════════════════

if sys.platform == 'win32':
    os.system('')  # enable ANSI on Windows 10+

    # Suppress the Windows "Entry Point Not Found" / "Procedure not found"
    # modal dialogs that pop up when a DLL load fails. They scare the user,
    # they block the installer waiting for OK clicks, and the underlying
    # error becomes a normal Python exception we can handle cleanly.
    #
    # Flags (combined):
    #   SEM_FAILCRITICALERRORS    = 0x0001
    #   SEM_NOGPFAULTERRORBOX     = 0x0002
    #   SEM_NOOPENFILEERRORBOX    = 0x8000
    #
    # This affects this Python process and any child processes (subprocess
    # calls inherit the error mode), so pip subprocess calls that load
    # torch/torchvision/torchaudio also won't pop dialogs.
    try:
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    except Exception:
        pass  # not critical — fall back to default (with dialogs)

GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
CYAN = '\033[96m'
BOLD = '\033[1m'
RESET = '\033[0m'


def ok(msg):    print(f"  {GREEN}✓{RESET} {msg}")
def warn(msg):  print(f"  {YELLOW}!{RESET} {msg}")
def fail(msg):  print(f"  {RED}✗{RESET} {msg}")
def info(msg):  print(f"  {CYAN}→{RESET} {msg}")
def header(msg): print(f"\n{BOLD}{msg}{RESET}")


# ═══════════════════════════════════════════════════════════════
#  PLATFORM DETECTION
# ═══════════════════════════════════════════════════════════════

def detect_platform():
    system = platform.system()
    machine = platform.machine().lower()
    is_arm = 'arm' in machine or 'aarch' in machine
    return {
        'system': system,          # Windows, Darwin, Linux
        'machine': machine,
        'is_arm': is_arm,
        'is_mac': system == 'Darwin',
        'is_win': system == 'Windows',
        'is_linux': system == 'Linux',
        'is_mac_arm': system == 'Darwin' and is_arm,
    }


# ═══════════════════════════════════════════════════════════════
#  DEPENDENCY CHECKS
# ═══════════════════════════════════════════════════════════════

def pip_install(packages, extra_args=None, show_errors=False,
                show_progress=False):
    """Install packages via pip.

    Returns True on success. When show_errors=True (or set globally via
    CLIPAI_VERBOSE_PIP=1 env var), prints pip's stderr on failure so the
    user can see WHY it failed instead of a silent False.

    show_progress=True streams pip's output live, useful for the
    multi-GB torch reinstall so the user knows it's actually working
    rather than wondering why the window has been silent for 10 minutes.
    """
    if os.environ.get('CLIPAI_VERBOSE_PIP') == '1':
        show_errors = True
        show_progress = True

    cmd = [sys.executable, '-m', 'pip', 'install']
    if extra_args:
        cmd.extend(extra_args)
    if isinstance(packages, str):
        packages = [packages]
    cmd.extend(packages)
    # Note: NOT --quiet. We need pip's stderr to surface failures.
    # If show_progress is True we don't capture, so user sees download bars.

    last_error = None
    # 30 min timeout — torch + vision + audio is ~3 GB
    timeout_s = 1800

    def _run(extra_flags):
        """Run pip and return (success, error_text)."""
        full_cmd = cmd + extra_flags
        try:
            if show_progress:
                # Stream output live — user sees download progress
                r = subprocess.run(full_cmd, timeout=timeout_s)
                return (r.returncode == 0, None if r.returncode == 0
                        else f"pip exited with code {r.returncode}")
            else:
                r = subprocess.run(full_cmd, capture_output=True,
                                   text=True, timeout=timeout_s)
                if r.returncode == 0:
                    return (True, None)
                return (False, r.stderr or r.stdout or
                        f"pip exited with code {r.returncode}")
        except subprocess.TimeoutExpired:
            return (False, f"pip timed out after {timeout_s}s "
                    "(slow connection? try setting CLIPAI_VERBOSE_PIP=1 to see progress)")
        except Exception as e:
            return (False, f"pip subprocess crashed: {e}")

    # Try plain install first (no --user, no --break-system-packages)
    success, last_error = _run([])
    if success:
        return True

    # Retry with --user (helpful on system Python where global is locked)
    success, err = _run(['--user'])
    if success:
        return True
    last_error = err or last_error

    # Retry with --break-system-packages (Debian/Ubuntu PEP 668)
    success, err = _run(['--break-system-packages'])
    if success:
        return True
    last_error = err or last_error

    # All three attempts failed — surface the last error so user can see it.
    if show_errors and last_error:
        print(f"  {RED}pip stderr (last 800 chars):{RESET}")
        snippet = (last_error or '').strip()
        if len(snippet) > 800:
            snippet = '...' + snippet[-800:]
        # Indent each line for readability
        for line in snippet.splitlines():
            print(f"    {line}")
    return False


def check_import(module, package_name=None):
    """Check if a Python module can be imported.

    Returns False for any failure mode: ImportError (not installed),
    OSError/WinError 127 (DLL load failure from a broken install), or
    any other exception during module init. Any of these means "this
    module isn't usable" and the installer should treat it the same
    as not being present so it can attempt a clean reinstall.
    """
    try:
        __import__(module)
        return True
    except Exception:
        return False


def safe_check_import(module):
    """Check if a module imports — in a SUBPROCESS so we don't lock
    its DLLs in the installer process.

    Use this for any module that depends on torch (faster_whisper,
    ultralytics, pyannote.audio, torchvision, torchaudio, etc.) since
    importing them in the parent would prevent later pip reinstalls
    of torch on Windows.

    Returns True if the module imports cleanly, False otherwise.
    """
    try:
        r = subprocess.run(
            [sys.executable, '-c', f'import {module}'],
            capture_output=True, text=True, timeout=30)
        return r.returncode == 0
    except Exception:
        return False


def check_ffmpeg():
    """Check if ffmpeg is available."""
    try:
        r = subprocess.run(['ffmpeg', '-version'], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def check_ffplay():
    """Check if ffplay is available (for audio playback)."""
    try:
        r = subprocess.run(['ffplay', '-version'], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def check_torch_cuda():
    """Check if PyTorch has CUDA support — WITHOUT importing torch in
    the installer process.

    Why: Windows holds DLL handles open once a module is loaded into
    a process. If we `import torch` here, then later try to call
    `pip install --force-reinstall torch` via subprocess, pip will
    fail with permission errors because torch's .dll/.pyd files
    are still locked. By querying torch via a subprocess we keep
    the installer process DLL-handle-free.
    """
    try:
        # Use a tight subprocess call so we don't lock torch DLLs here.
        r = subprocess.run(
            [sys.executable, '-c',
             'import torch; print(torch.cuda.is_available())'],
            capture_output=True, text=True, timeout=30)
        return r.returncode == 0 and 'True' in r.stdout
    except Exception:
        return False


def get_torch_version_subproc():
    """Get installed torch's __version__ string via subprocess, or None.

    Returns None if torch can't be imported. Returns the version string
    (e.g. '2.7.1+cu118') on success.

    Like check_torch_cuda, this runs in a subprocess so the installer
    process never imports torch and pip can freely reinstall it later.
    """
    try:
        r = subprocess.run(
            [sys.executable, '-c',
             'import torch; print(torch.__version__)'],
            capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            v = r.stdout.strip()
            return v if v else None
        return None
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════
#  INSTALL STEPS
# ═══════════════════════════════════════════════════════════════

def install_core_packages():
    """Install opencv, numpy, Pillow."""
    header("[1/7] Core packages")

    for module, pkg in [
        ('cv2', 'opencv-python-headless'),
        ('numpy', 'numpy'),
        ('PIL', 'Pillow'),
    ]:
        if check_import(module):
            mod = __import__(module if module != 'PIL' else 'PIL.Image')
            ver = getattr(mod, '__version__', 'OK')
            ok(f"{pkg} ({ver})")
        else:
            info(f"Installing {pkg}...")
            if pip_install(pkg):
                ok(f"{pkg} installed")
            else:
                fail(f"{pkg} install failed")


def install_torch(plat):
    """Install PyTorch with CUDA support where applicable.

    Also ensures torch / torchvision / torchaudio are version-consistent.
    Critically, this function NEVER imports torch directly — it queries
    torch via a subprocess instead. On Windows, importing a package into
    the installer process locks its DLLs and prevents pip from
    reinstalling it ('access denied' / 'file in use'). That's why every
    earlier attempt to auto-repair torch silently failed.
    """
    header("[2/7] PyTorch")

    # Get torch's actual version via subprocess (no DLL locks here).
    torch_version = get_torch_version_subproc()
    has_torch = torch_version is not None
    has_cuda = check_torch_cuda() if has_torch else False

    if has_torch and has_cuda:
        # Stack consistency check: torchvision and torchaudio must match
        # the installed torch's major.minor. We use pip metadata, NOT a
        # runtime import (a broken vision/audio crashes Python on import).
        broken = _torch_stack_broken(torch_version)

        # CTranslate2 (faster-whisper's backend) is built against cuBLAS 12.
        # If torch was installed from cu118 it ships cuBLAS 11 only, and
        # transcription will fall back to CPU at runtime with the unhelpful
        # error "Library cublas64_12.dll is not found." Detect this BEFORE
        # the user discovers it during a 10-minute reframe.
        cuda_too_old = _torch_cuda_too_old_for_ctranslate2(torch_version)
        if cuda_too_old:
            warn(f"PyTorch {torch_version} uses CUDA 11.x — too old for "
                 "faster-whisper.")
            warn("Whisper transcription would fall back to CPU (slow).")
            info("Reinstalling torch stack from cu124 to match faster-whisper...")
            info("This downloads ~3 GB and takes 5-15 min. Do not close the window.")
            if _reinstall_torch_with_cuda('cu124'):
                ok("torch stack now on CUDA 12.4")
                return
            else:
                warn("Auto-fix to cu124 failed. Try manually:")
                warn("  python -m pip install --force-reinstall \\")
                warn("    torch torchvision torchaudio \\")
                warn("    --index-url https://download.pytorch.org/whl/cu124")
                # Recompute broken state in case partial install changed things
                torch_version = get_torch_version_subproc() or torch_version
                broken = _torch_stack_broken(torch_version)

        if broken:
            warn(f"PyTorch {torch_version} OK, but torch stack mismatch detected:")
            for pkg, want, have in broken:
                warn(f"    {pkg}: have {have}, need {want or '<remove>'}")
            warn("This causes 'entry point not found' / WinError 127 errors.")
            info("Repairing torch stack — this fixes torchvision/torchaudio DLL errors...")
            if _repair_torch_stack(torch_version):
                ok("torch stack repaired")
            else:
                warn("Auto-repair didn't fully succeed.")
                warn("Manual fix:")
                warn("  python -m pip install --force-reinstall torchvision torchaudio")
            return

        ok(f"PyTorch {torch_version} with CUDA")
        return

    if has_torch and not has_cuda:
        warn(f"PyTorch {torch_version} is CPU-only")

    # Fresh install path: install torch + torchvision + torchaudio together.
    if plat['is_mac_arm']:
        info("Installing PyTorch for Apple Silicon (MPS)...")
        pip_install(['torch', 'torchvision', 'torchaudio'], ['--force-reinstall'])
    elif plat['is_mac']:
        info("Installing PyTorch for macOS (CPU)...")
        pip_install(['torch', 'torchvision', 'torchaudio'])
    elif plat['is_win'] or plat['is_linux']:
        # Prefer cu124 first because faster-whisper needs cuBLAS 12.
        for cuda_ver in ['cu124', 'cu121', 'cu118']:
            info(f"Installing torch + torchvision + torchaudio with {cuda_ver}...")
            success = pip_install(
                ['torch', 'torchvision', 'torchaudio'],
                ['--force-reinstall', '--index-url',
                 f'https://download.pytorch.org/whl/{cuda_ver}'])
            if success and check_torch_cuda():
                v = get_torch_version_subproc()
                ok(f"PyTorch {v} with CUDA")
                return
            elif success:
                warn(f"{cuda_ver} installed but no CUDA detected, trying next...")

        warn("No CUDA GPU detected, installing CPU PyTorch stack")
        pip_install(['torch', 'torchvision', 'torchaudio'], ['--force-reinstall'])

    # Final check (subprocess-based)
    final_version = get_torch_version_subproc()
    if final_version:
        cuda_str = "CUDA" if check_torch_cuda() else "CPU"
        ok(f"PyTorch {final_version} ({cuda_str})")
    else:
        fail("PyTorch installation failed")


def _torch_stack_broken(torch_version):
    """Check torchvision + torchaudio versions against torch's.

    Returns a list of (package, expected_version_prefix, actual_version)
    tuples for any mismatched package. Empty list = stack is consistent.

    Uses pip metadata only; does NOT import torchvision/torchaudio
    (importing them when broken can crash Python with a DLL dialog).

    The version compatibility table is:
        torch 2.7.x  → torchvision 0.22.x, torchaudio 2.7.x
        torch 2.6.x  → torchvision 0.21.x, torchaudio 2.6.x
        torch 2.5.x  → torchvision 0.20.x, torchaudio 2.5.x
        torch 2.4.x  → torchvision 0.19.x, torchaudio 2.4.x
    """
    # Strip "+cu118" / "+cu124" suffix and trailing patch for comparison
    base = torch_version.split('+')[0]
    parts = base.split('.')
    if len(parts) < 2:
        return []
    torch_major_minor = f"{parts[0]}.{parts[1]}"

    # torchvision releases lag torch by 0.01 (vision X.Y.Z, torch X+1.Y.Z)
    # i.e. torch 2.7 → vision 0.22, torch 2.6 → vision 0.21, etc.
    vision_map = {
        '2.7': '0.22', '2.6': '0.21', '2.5': '0.20', '2.4': '0.19',
        '2.3': '0.18', '2.2': '0.17', '2.1': '0.16', '2.0': '0.15',
    }
    audio_map = {
        '2.7': '2.7', '2.6': '2.6', '2.5': '2.5', '2.4': '2.4',
        '2.3': '2.3', '2.2': '2.2', '2.1': '2.1', '2.0': '2.0',
    }

    expected_vision = vision_map.get(torch_major_minor)
    expected_audio = audio_map.get(torch_major_minor)

    broken = []

    for pkg, expected_prefix in [
        ('torchvision', expected_vision),
        ('torchaudio', expected_audio),
    ]:
        if expected_prefix is None:
            continue  # We don't have a mapping for this torch version
        actual = _get_installed_version(pkg)
        if actual is None:
            continue  # Not installed → not "broken", just absent
        actual_base = actual.split('+')[0]
        actual_mm = '.'.join(actual_base.split('.')[:2])
        if actual_mm != expected_prefix:
            broken.append((pkg, expected_prefix, actual))

    return broken


def _get_installed_version(pkg_name):
    """Return the installed version of a package, or None if not installed."""
    try:
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version(pkg_name)
        except PackageNotFoundError:
            return None
    except Exception:
        return None


def _repair_torch_stack(torch_version):
    """Reinstall torchvision + torchaudio matching the installed torch.

    Determines the CUDA flavor from torch's version string (e.g.
    '2.7.1+cu118' → cu118), uninstalls the broken vision/audio, and
    reinstalls them from the same CUDA index URL so the binaries match.

    Returns True if both torchvision and torchaudio import cleanly after
    the repair. Verification is done in a subprocess so we don't lock
    DLLs that pip might want to overwrite later.
    """
    # Determine CUDA flavor from torch version
    cuda_tag = None
    if '+cu' in torch_version:
        cuda_tag = torch_version.split('+')[1]  # e.g. 'cu118' or 'cu124'

    # Wipe the broken installs first so pip doesn't try to be clever
    info("  Removing broken torchvision and torchaudio...")
    _pip_uninstall(['torchvision', 'torchaudio'])

    # Reinstall from the matching CUDA index (or default if CPU torch)
    extra_args = None
    if cuda_tag:
        extra_args = ['--index-url',
                      f'https://download.pytorch.org/whl/{cuda_tag}']
        info(f"  Reinstalling from {extra_args[1]}...")
    else:
        info("  Reinstalling (CPU torch)...")

    success = pip_install(['torchvision', 'torchaudio'],
                           extra_args=extra_args,
                           show_errors=True, show_progress=True)
    if not success:
        # Try without --index-url as a last resort
        info("  Retrying without CUDA index...")
        success = pip_install(['torchvision', 'torchaudio'],
                               show_errors=True, show_progress=True)
    if not success:
        return False

    # Verify via subprocess — don't import vision/audio here, both
    # might still be in a bad state and would crash this process.
    try:
        r = subprocess.run(
            [sys.executable, '-c',
             'import torchvision, torchaudio; print("ok")'],
            capture_output=True, text=True, timeout=30)
        return r.returncode == 0 and 'ok' in r.stdout
    except Exception:
        return False


def _torch_cuda_too_old_for_ctranslate2(torch_version):
    """Check if installed torch ships an older CUDA than CTranslate2 needs.

    faster-whisper's CUDA backend (CTranslate2) is statically linked
    against cuBLAS 12 on Windows wheels. PyTorch installs from
    download.pytorch.org/whl/cu118 ship cuBLAS 11 only. Result at
    runtime: ``Library cublas64_12.dll is not found``, transcription
    silently falls back to CPU (5-30x slower).

    Detection: the torch version string includes the build's CUDA tag
    after the '+' (e.g. '2.7.1+cu118' or '2.6.0+cu124'). cu118 → too
    old. cu121, cu124, cu126+ → fine.
    """
    if '+cu' not in torch_version:
        return False  # CPU build or unrecognised — let it through
    cuda_tag = torch_version.split('+', 1)[1].lower()
    # Strip anything past the digits (e.g. 'cu118.post1' → 'cu118')
    cuda_tag = ''.join(c for c in cuda_tag if c.isalnum())
    if cuda_tag.startswith('cu1'):
        try:
            ver_num = int(cuda_tag[2:])
        except ValueError:
            return False
        # cu118 = 11.8, cu121 = 12.1, cu124 = 12.4, etc.
        # Need ≥ 12.x for CTranslate2.
        return ver_num < 120


def _reinstall_torch_with_cuda(cuda_tag):
    """Force-reinstall the torch stack from a specific CUDA index.

    cuda_tag is e.g. 'cu124'. Returns True if the stack imports cleanly
    afterward AND CUDA is detected. Used to repair from cu118 → cu124
    when CTranslate2 needs it.

    Streams pip output live so the user sees download progress (this is
    a ~3 GB download). Verifies by querying torch via subprocess so we
    don't lock its DLLs in this process.
    """
    # Wipe vision/audio first — pip's resolver will re-download them
    # against the new CUDA index. Wiping torch too forces a clean
    # install (--force-reinstall alone sometimes leaves stale wheels).
    info("  Removing existing torch / torchvision / torchaudio...")
    _pip_uninstall(['torchvision', 'torchaudio', 'torch'])

    success = pip_install(
        ['torch', 'torchvision', 'torchaudio'],
        ['--index-url',
         f'https://download.pytorch.org/whl/{cuda_tag}'],
        show_errors=True, show_progress=True)
    if not success:
        return False

    # Verify via subprocess — never importing torch in this process
    new_version = get_torch_version_subproc()
    if not new_version:
        warn("  torch reinstalled but cannot be imported.")
        return False
    if not check_torch_cuda():
        warn("  torch reinstalled but CUDA is not available.")
        return False
    # Verify the new CUDA tag is what we asked for
    if f'+{cuda_tag}' not in new_version:
        warn(f"  torch reinstalled as {new_version}, expected +{cuda_tag}")
        return False
    return True


def install_whisper():
    """Install faster-whisper for transcription."""
    header("[3/7] Transcription (faster-whisper)")

    # safe_check_import runs in a subprocess so we don't lock torch DLLs
    # by triggering faster_whisper's transitive import of torch in this
    # process.
    if safe_check_import('faster_whisper'):
        ok("faster-whisper installed")
    else:
        info("Installing faster-whisper...")
        if pip_install('faster-whisper'):
            ok("faster-whisper installed")
        else:
            warn("faster-whisper failed — transcription will be disabled")
            warn("Try manually: pip install faster-whisper")


def install_yolo():
    """Install ultralytics for YOLO face detection."""
    header("[4/7] Face detection (ultralytics)")

    # safe_check_import for the same reason — ultralytics transitively
    # imports torchvision and triggers DLL locks.
    if safe_check_import('ultralytics'):
        ok("ultralytics installed")
    else:
        info("Installing ultralytics...")
        if pip_install('ultralytics'):
            ok("ultralytics installed")
        else:
            warn("ultralytics failed — will use Haar cascade fallback")


def install_face_reid():
    """Install InsightFace for face re-identification.

    Re-ID is what collapses fragmented tracks (e.g. the same person
    detected as 5 separate tracks after camera angle changes) into a
    single canonical identity. Without re-ID, the speaker-lock builder
    loses track of who's who across cuts and we end up with 70+ "real"
    tracks for a 2-person interview.

    Uses InsightFace's buffalo_s pack (~25MB) — ArcFace embedding model
    that runs on CPU at ~50ms per face via onnxruntime. The model
    auto-downloads on first use.
    """
    header("[4b/7] Face re-identification (InsightFace) — OPTIONAL")

    # InsightFace doesn't transitively import torch, so a normal in-process
    # import check is fine here.
    if safe_check_import('insightface'):
        ok("insightface installed")
    else:
        info("Installing insightface (~30MB) — improves multi-person tracking...")
        # Pin to a tested version range; insightface's API has been stable
        # across 0.7.x but >=0.8 may move things around.
        if pip_install(['insightface>=0.7,<0.8', 'onnxruntime']):
            ok("insightface installed")
        else:
            warn("insightface failed — track-merge will use the heuristic path only")
            warn("This costs 3-5 points on multi-person dialogue content but isn't fatal.")


def install_translation():
    """Install translation engine."""
    header("[5/7] Translation (optional)")

    if check_import('argostranslate'):
        ok("argostranslate installed")
        return
    if check_import('deep_translator'):
        ok("deep-translator installed")
        return

    info("Installing argostranslate...")
    if pip_install('argostranslate'):
        ok("argostranslate installed")
    else:
        info("Trying deep-translator instead...")
        if pip_install('deep-translator'):
            ok("deep-translator installed")
        else:
            warn("No translation engine — translation will be disabled")


def install_diarization():
    """Install pyannote.audio for speaker diarization (optional but big win).

    This step is intentionally fault-tolerant: pyannote.audio has heavy
    deps (lightning, transformers, sentencepiece, etc.) that sometimes
    fail to build on Windows + newer Python. If anything fails we print
    the cause, leave the rest of the install untouched, and continue —
    the reframer falls back to mouth-motion heuristics gracefully.

    Behaviour:
      - If pyannote imports cleanly → done, report ready
      - If pyannote is not installed → skip silently (mention how to enable)
      - If pyannote is installed but broken (WinError 127, etc.) →
        offer clean reinstall via CLIPAI_INSTALL_PYANNOTE=1, otherwise
        skip silently — broken DLLs don't get auto-repaired on every run

    The user explicitly opts in to the install via the
    CLIPAI_INSTALL_PYANNOTE=1 env var. Without it, the installer just
    notes the current diarization status and moves on. This avoids
    paying the multi-minute install cost (and risking a crash) every
    time someone re-runs the installer.
    """
    header("[7/7] Speaker diarization (pyannote.audio) — OPTIONAL")

    want_install = os.environ.get('CLIPAI_INSTALL_PYANNOTE') == '1'

    # Detect current state without leaking errors. We use three states:
    #   'ready'   — module imports cleanly
    #   'broken'  — module is installed (pip metadata) but import fails
    #   'absent'  — module not installed at all
    state = _diarization_state()

    if state == 'ready':
        ok("pyannote.audio installed and importable")
        _check_hf_token()
        return

    if state == 'broken' and not want_install:
        # Don't print the scary WinError. Just calmly explain.
        info("pyannote.audio is installed but its DLLs failed to load.")
        info("Skipping — diarization will use the mouth-motion fallback.")
        info("To attempt a clean reinstall:")
        if sys.platform == 'win32':
            info("  set CLIPAI_INSTALL_PYANNOTE=1")
            info("  python install.py")
        else:
            info("  CLIPAI_INSTALL_PYANNOTE=1 python install.py")
        return

    if state == 'absent' and not want_install:
        info("pyannote.audio not installed (optional). To enable:")
        if sys.platform == 'win32':
            info("  set CLIPAI_INSTALL_PYANNOTE=1")
            info("  python install.py")
        else:
            info("  CLIPAI_INSTALL_PYANNOTE=1 python install.py")
        info("Without it the reframer uses mouth-motion analysis (~A− grade).")
        return

    # User opted in to install / repair
    if state == 'broken':
        info("Repairing broken pyannote.audio install...")
        # Wipe the broken install before reinstalling. This clears the
        # mismatched torchaudio that's causing WinError 127.
        _pip_uninstall(['pyannote.audio', 'torchaudio'])
    else:
        info("Installing pyannote.audio + torchaudio (this may take 1-3 min)...")

    # On Windows with CUDA torch, install torchaudio from the matching
    # CUDA index URL so binaries match (the most common cause of
    # WinError 127 is a CPU torchaudio sitting on top of a CUDA torch).
    extra_args = None
    torch_v = get_torch_version_subproc()
    if torch_v and '+cu' in torch_v:
        cuda_tag = torch_v.split('+', 1)[1]
        idx = f"https://download.pytorch.org/whl/{cuda_tag}"
        extra_args = ['--index-url', idx]
        info(f"Using CUDA-matched torchaudio from {idx}")

    # Install torchaudio first (with the CUDA-matched URL), then pyannote
    if not pip_install(['torchaudio'], extra_args=extra_args, show_errors=True):
        warn("torchaudio install failed.")
        warn("Diarization will fall back to mouth-motion.")
        return

    # CRITICAL: install pyannote.audio with --no-deps to prevent its
    # resolver from upgrading torch out from under us. This was the cause
    # of the v5.1.3 disaster where pyannote silently upgraded torch from
    # 2.6+cu124 to 2.7+cu118, breaking BOTH torchvision (DLL ABI
    # mismatch) AND faster-whisper (cublas64_12 missing).
    #
    # We then install pyannote's actual deps explicitly, but exclude
    # 'torch' from that list — the user already has torch via the [2/7]
    # step and we're not letting pyannote replace it.
    info("Installing pyannote.audio with --no-deps (preserves torch)...")
    if not pip_install(['pyannote.audio'], ['--no-deps'], show_errors=True):
        warn("pyannote.audio install failed.")
        warn("Diarization will fall back to mouth-motion.")
        return

    # Now install pyannote's runtime deps explicitly. These are the
    # packages it imports at module load — getting any of them wrong
    # produces ImportError at first use, not install time. Pin the list
    # to known-needed packages; pyannote's full install_requires is
    # larger but most of those are dev/test-only.
    pyannote_deps = [
        'pyannote.core',          # core data structures
        'pyannote.database',      # for protocol loading
        'pyannote.metrics',       # used by pipelines
        'pyannote.pipeline',      # pipeline composition
        'lightning>=2.0.1',       # training framework (loaded lazily)
        'einops>=0.6.0',
        'omegaconf>=2.1,<3.0',
        'soundfile>=0.12.1',      # audio I/O fallback
        'speechbrain>=1.0.0',     # embedding models
        'asteroid-filterbanks>=0.4',
        'torch-audiomentations>=0.11.0',
        'torchmetrics>=0.11.0',
        'transformers>=4.30',     # for some embedding backbones
        'huggingface_hub>=0.13',  # token + model download
    ]
    info("Installing pyannote runtime deps (also --no-deps to be safe)...")
    if not pip_install(pyannote_deps, ['--no-deps'], show_errors=True):
        warn("Some pyannote deps failed to install.")
        warn("First-use of diarization may raise ImportError. If so:")
        warn("  python -m pip install pyannote.core pyannote.database lightning")

    # Verify the install actually works
    state_after = _diarization_state()
    if state_after == 'ready':
        ok("pyannote.audio installed and importable")
        _check_hf_token()
    elif state_after == 'broken':
        warn("pyannote.audio installed but DLL load still fails.")
        warn("This usually means torchaudio binaries don't match torch.")
        warn("Diarization will fall back to mouth-motion.")
    else:
        warn("pyannote.audio install reported success but module not found.")
        warn("Diarization will fall back to mouth-motion.")


def _diarization_state():
    """Return one of 'ready', 'broken', 'absent'.

    'ready'  — pyannote.audio imports without error
    'broken' — pip knows the package but import raises (DLL mismatch etc.)
    'absent' — package not installed at all

    Uses a subprocess for the import attempt so we don't load
    torchaudio's DLLs into the installer process (which would prevent
    later pip reinstalls of torch on Windows).
    """
    try:
        r = subprocess.run(
            [sys.executable, '-c', 'import pyannote.audio'],
            capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            return 'ready'
        # Distinguish missing-module from broken-DLL via pip metadata
        if _pip_has_package('pyannote.audio'):
            return 'broken'
        return 'absent'
    except Exception:
        # Subprocess crashed entirely — fall back to pip metadata
        if _pip_has_package('pyannote.audio'):
            return 'broken'
        return 'absent'


def _pip_has_package(pkg_name):
    """True if pip knows about the package (regardless of whether it imports)."""
    try:
        # importlib.metadata is the standard way to query installed dists.
        # Available since Python 3.8.
        from importlib.metadata import distribution, PackageNotFoundError
        try:
            distribution(pkg_name)
            return True
        except PackageNotFoundError:
            return False
    except Exception:
        # Fall back to `pip show` which is slower but more compatible
        try:
            r = subprocess.run(
                [sys.executable, '-m', 'pip', 'show', pkg_name],
                capture_output=True, text=True, timeout=15)
            return r.returncode == 0
        except Exception:
            return False


def _pip_uninstall(packages):
    """Uninstall a list of packages, ignoring failures."""
    cmd = [sys.executable, '-m', 'pip', 'uninstall', '-y'] + list(packages)
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except Exception:
        pass  # best-effort cleanup


def _check_hf_token():
    """Print HF_TOKEN status and setup instructions if missing."""
    hf_token = (os.environ.get('HF_TOKEN')
                or os.environ.get('HUGGINGFACE_TOKEN'))
    if hf_token:
        ok(f"HF_TOKEN set ({hf_token[:6]}…)")
    else:
        warn("HF_TOKEN env var not set — pyannote model is gated.")
        warn("Diarization will not run until you set HF_TOKEN.")
        warn("Steps to enable diarization:")
        warn("  1. Hugging Face account: https://huggingface.co")
        warn("  2. Accept terms at:")
        warn("     https://huggingface.co/pyannote/speaker-diarization-3.1")
        warn("     https://huggingface.co/pyannote/segmentation-3.0")
        warn("  3. Generate a read-token: https://huggingface.co/settings/tokens")
        warn("  4. Set the env var:")
        if sys.platform == 'win32':
            warn('     setx HF_TOKEN "hf_yourtokenhere"  (then restart shell)')
        else:
            warn('     export HF_TOKEN="hf_yourtokenhere"')


def download_face_models():
    """Download YuNet face detection model (330KB ONNX)."""
    header("[6/7] Face detection model")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    yunet_path = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")

    if os.path.exists(yunet_path) and os.path.getsize(yunet_path) > 50000:
        ok(f"YuNet model exists ({os.path.getsize(yunet_path) // 1024} KB)")
        return

    yunet_urls = [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ]
    for url in yunet_urls:
        try:
            info("Downloading YuNet face model (330 KB)...")
            req = urllib.request.Request(url, headers={'User-Agent': 'ClipAI-Reframer/1.0'})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
                if len(data) > 50000:
                    with open(yunet_path, 'wb') as f:
                        f.write(data)
                    ok(f"YuNet downloaded ({len(data) // 1024} KB)")
                    return
        except Exception:
            continue

    warn("YuNet download failed — will use Haar cascade fallback")


# ═══════════════════════════════════════════════════════════════
#  SYSTEM CHECKS
# ═══════════════════════════════════════════════════════════════

def check_system(plat):
    """Check system requirements."""
    header("System Check")

    print(f"  Platform:  {plat['system']} {plat['machine']}")
    print(f"  Python:    {sys.version.split()[0]}")
    print(f"  Location:  {SCRIPT_DIR}")

    # Check tkinter
    if check_import('tkinter'):
        ok("tkinter available")
    else:
        fail("tkinter NOT available")
        if plat['is_linux']:
            fail("Fix: sudo apt install python3-tk")
        elif plat['is_mac']:
            fail("Fix: brew install python-tk")
        else:
            fail("Fix: reinstall Python with tcl/tk enabled")
        return False

    # Check ffmpeg
    if check_ffmpeg():
        ok("ffmpeg available")
    else:
        warn("ffmpeg NOT found — export won't work")
        if plat['is_mac']:
            warn("Fix: brew install ffmpeg")
        elif plat['is_linux']:
            warn("Fix: sudo apt install ffmpeg")
        elif plat['is_win']:
            warn("Fix: download from https://www.gyan.dev/ffmpeg/builds/")

    # Check ffplay
    if check_ffplay():
        ok("ffplay available (audio playback)")
    else:
        warn("ffplay not found — preview audio won't play")

    # Check script exists
    script = os.path.join(SCRIPT_DIR, "clipai_reframer.py")
    if os.path.exists(script):
        ok("clipai_reframer.py found")
    else:
        fail("clipai_reframer.py NOT found!")
        return False

    return True


# ═══════════════════════════════════════════════════════════════
#  SUMMARY
# ═══════════════════════════════════════════════════════════════

def print_summary(plat):
    """Print installation summary."""
    header("Installation Summary")
    print("  ┌──────────────────────────────────────────┐")

    # Python
    print(f"  │  Python:       {sys.version.split()[0]:26s} │")

    # OpenCV
    try:
        import cv2
        print(f"  │  OpenCV:       {cv2.__version__:26s} │")
    except:
        print(f"  │  OpenCV:       {'NOT INSTALLED':26s} │")

    # PyTorch (queried via subprocess so we don't lock its DLLs here)
    torch_v = get_torch_version_subproc()
    if torch_v:
        cuda_str = "CUDA" if check_torch_cuda() else "CPU"
        line = f"PyTorch {torch_v} ({cuda_str})"
        print(f"  │  PyTorch:      {line:26s} │")
    else:
        print(f"  │  PyTorch:      {'NOT INSTALLED':26s} │")

    # GPU info — also via subprocess
    try:
        r = subprocess.run(
            [sys.executable, '-c', (
                "import torch\n"
                "if torch.cuda.is_available():\n"
                "    try:\n"
                "        n = torch.cuda.get_device_name(0)\n"
                "        v = torch.cuda.get_device_properties(0).total_mem/1073741824\n"
                "        print(f'{n} ({v:.0f}GB)')\n"
                "    except Exception:\n"
                "        print('CUDA available')\n"
                "else:\n"
                "    print('None (CPU mode)')\n")],
            capture_output=True, text=True, timeout=20)
        gpu_str = r.stdout.strip() if r.returncode == 0 else 'Unknown'
        if not gpu_str:
            gpu_str = 'Unknown'
        print(f"  │  GPU:          {gpu_str[:26]:26s} │")
    except Exception:
        print(f"  │  GPU:          {'Unknown':26s} │")

    # Use subprocess-based check to avoid loading torch-dependent modules
    # (faster_whisper, ultralytics) into the installer process. Otherwise
    # any later `pip install` of torch/vision/audio would fail with
    # 'access denied' on Windows because we're holding their DLLs open.
    def _can_import_subproc(modname):
        try:
            r = subprocess.run(
                [sys.executable, '-c', f'import {modname}'],
                capture_output=True, text=True, timeout=20)
            return r.returncode == 0
        except Exception:
            return False

    # Whisper
    if _can_import_subproc('faster_whisper'):
        print(f"  │  Whisper:      {'ready':26s} │")
    else:
        print(f"  │  Whisper:      {'not installed':26s} │")

    # YOLO
    if _can_import_subproc('ultralytics'):
        print(f"  │  YOLO:         {'ready':26s} │")
    else:
        print(f"  │  YOLO:         {'not installed':26s} │")

    # Face re-ID (InsightFace)
    if _can_import_subproc('insightface'):
        print(f"  │  Face re-ID:   {'insightface ready':26s} │")
    else:
        print(f"  │  Face re-ID:   {'not installed (heuristic)':26s} │")

    # DNN model
    yunet = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
    if os.path.exists(yunet) and os.path.getsize(yunet) > 50000:
        print(f"  │  Face model:   {'YuNet ready':26s} │")
    else:
        print(f"  │  Face model:   {'not downloaded':26s} │")

    # Translation
    if _can_import_subproc('argostranslate'):
        print(f"  │  Translation:  {'argostranslate':26s} │")
    elif _can_import_subproc('deep_translator'):
        print(f"  │  Translation:  {'deep-translator':26s} │")
    else:
        print(f"  │  Translation:  {'not installed':26s} │")

    # Diarization — report the actual state, not just installed/not
    state = _diarization_state()
    if state == 'ready':
        hf = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_TOKEN')
        diar_str = 'pyannote ready' if hf else 'pyannote (no HF_TOKEN)'
    elif state == 'broken':
        diar_str = 'pyannote broken (DLL)'
    else:
        diar_str = 'mouth-motion only'
    print(f"  │  Diarization:  {diar_str:26s} │")

    # FFmpeg
    ff = "ready" if check_ffmpeg() else "not found"
    print(f"  │  FFmpeg:       {ff:26s} │")

    print("  └──────────────────────────────────────────┘")


# ═══════════════════════════════════════════════════════════════
#  LAUNCH
# ═══════════════════════════════════════════════════════════════

def launch_gui():
    """Launch the ClipAI Reframer GUI."""
    header("Launching ClipAI Reframer...")
    print()
    script = os.path.join(SCRIPT_DIR, "clipai_reframer.py")
    if not os.path.exists(script):
        fail(f"clipai_reframer.py not found at {script}")
        input("\nPress Enter to exit...")
        sys.exit(1)
    os.chdir(SCRIPT_DIR)
    try:
        result = subprocess.run([sys.executable, script, '--gui'])
        if result.returncode != 0:
            warn(f"GUI exited with code {result.returncode}")
            input("\nPress Enter to close this window...")
        sys.exit(result.returncode)
    except FileNotFoundError as e:
        fail(f"Could not start Python: {e}")
        input("\nPress Enter to exit...")
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print(f"\n{BOLD}{'═' * 50}{RESET}")
    print(f"{BOLD}  ClipAI Reframer — Installer{RESET}")
    print(f"{BOLD}{'═' * 50}{RESET}")

    args = sys.argv[1:]
    install_only = '--install-only' in args
    launch_only = '--launch-only' in args

    plat = detect_platform()

    if launch_only:
        launch_gui()
        return

    # System check
    if not check_system(plat):
        print(f"\n{RED}System check failed. Fix the issues above and try again.{RESET}")
        input("\nPress Enter to exit...")
        return

    # Install everything. Each step is wrapped so a failure in one
    # doesn't abort the rest (pyannote in particular often fails on
    # Windows + Python 3.13 and that's OK — it's optional).
    steps = [
        ('core packages', lambda: install_core_packages()),
        ('PyTorch', lambda: install_torch(plat)),
        ('Whisper', lambda: install_whisper()),
        ('YOLO', lambda: install_yolo()),
        ('Face re-ID', lambda: install_face_reid()),
        ('Translation', lambda: install_translation()),
        ('Diarization', lambda: install_diarization()),
        ('Face models', lambda: download_face_models()),
    ]
    for step_name, step_fn in steps:
        try:
            step_fn()
        except KeyboardInterrupt:
            print(f"\n{YELLOW}Interrupted by user{RESET}")
            input("\nPress Enter to exit...")
            return
        except Exception as e:
            warn(f"Step '{step_name}' hit an unexpected error: {e}")
            warn("Continuing with remaining steps...")
            import traceback
            print(f"  {RED}Traceback (for debugging):{RESET}")
            for line in traceback.format_exc().splitlines():
                print(f"    {line}")

    # Summary
    try:
        print_summary(plat)
    except Exception as e:
        warn(f"Summary print failed: {e}")

    if install_only:
        print(f"\n{GREEN}Installation complete.{RESET}")
        print(f"Run: python clipai_reframer.py --gui")
        input("\nPress Enter to exit...")
        return

    # Pause before launching so the user can see the summary
    print()
    print(f"{CYAN}Press Enter to launch the GUI, or Ctrl+C to exit.{RESET}")
    try:
        input()
    except KeyboardInterrupt:
        return

    launch_gui()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Interrupted by user{RESET}")
        sys.exit(130)
    except SystemExit:
        # Don't trap clean exits (e.g. from launch_gui's sys.exit)
        raise
    except Exception:
        # ANY other exception: show full traceback and HOLD the window
        # open. The #1 user complaint about installers is "it just closed."
        # We refuse to let that happen silently.
        print(f"\n{RED}{BOLD}{'═' * 50}{RESET}")
        print(f"{RED}{BOLD}  Installer crashed — full traceback below{RESET}")
        print(f"{RED}{BOLD}{'═' * 50}{RESET}\n")
        import traceback
        traceback.print_exc()
        print(f"\n{YELLOW}If this looks like a bug, open an issue with the traceback above.{RESET}")
        print(f"{YELLOW}You can retry with verbose pip output:{RESET}")
        if sys.platform == 'win32':
            print(f"  set CLIPAI_VERBOSE_PIP=1")
            print(f"  python install.py")
        else:
            print(f"  CLIPAI_VERBOSE_PIP=1 python install.py")
        try:
            input("\nPress Enter to exit...")
        except EOFError:
            pass
        sys.exit(1)
