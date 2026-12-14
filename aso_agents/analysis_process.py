"""Finite, configurable execution budgets for generated analysis programs."""
from __future__ import annotations

import math
import os
from pathlib import Path
import signal
import subprocess


DEFAULT_TIMEOUT_SECONDS = 300.0
TIMEOUT_ENV = 'ASO_ANALYSIS_TIMEOUT_SECONDS'
LAUNCHER_ENV = 'ASO_ANALYSIS_LAUNCHER'

# Generated programs need the local interpreter, scientific software and data
# directories. They never need the controller's credentials, its spending plan,
# tracing settings or unrelated variables inherited from the launching shell.
_ANALYSIS_ENV = frozenset({
    'PATH', 'HOME', 'USERPROFILE', 'SYSTEMROOT', 'WINDIR', 'PATHEXT', 'COMSPEC',
    'TMPDIR', 'TMP', 'TEMP', 'LANG', 'LANGUAGE', 'TZ', 'LC_ALL', 'LC_CTYPE',
    'LC_MESSAGES', 'LC_NUMERIC', 'LC_TIME', 'LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH',
    'PYTHONHOME', 'PYTHONPATH', 'PYTHONNOUSERSITE', 'PYTHONUNBUFFERED',
    'PYTHONDONTWRITEBYTECODE', 'PYTHONHASHSEED', 'PYTHONUTF8', 'PYTHONIOENCODING',
    'VIRTUAL_ENV', 'CONDA_PREFIX', 'XDG_CACHE_HOME', 'XDG_CONFIG_HOME',
    'MPLBACKEND', 'MPLCONFIGDIR', 'NUMBA_CACHE_DIR', 'TORCH_HOME', 'HF_HOME',
    'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'MODAL_ASO_CACHE_DIR', 'MODAL_ASO_DATA_DIR', 'MODAL_ASO_SKIP_RUNTIME_INSTALL',
    'ASO_REFERENCE_DATA_ROOT', 'ASO_RESOURCE_LOCK_ROOT', 'ASO_SHARED_GPU_LOCK',
    'ASO_SPLICETRANSFORMER_ROOT', 'ASO_OLIGOAI_ROOT',
})


def analysis_launcher() -> Path | None:
    """Accept a trusted operator's executable, never a shell command or generated setting."""
    value = os.environ.get(LAUNCHER_ENV, '')
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f'{LAUNCHER_ENV} must name an executable file by absolute path.')
    return path


def analysis_timeout_seconds(value: float | None = None) -> float:
    """Resolve a positive budget; missing configuration uses five minutes."""
    configured = os.environ.get(TIMEOUT_ENV) if value is None else value
    if configured is None:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        if isinstance(configured, bool):
            raise ValueError
        seconds = float(configured)
        if not math.isfinite(seconds) or seconds <= 0 or seconds > 86400:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{TIMEOUT_ENV} must be a positive number of seconds, at most 86400.') from exc
    return seconds


def run_program(command: list[str], *, directory: Path, timeout: float,
                stdout_path: Path, stderr_path: Path) -> subprocess.CompletedProcess:
    """Reap the program and its process group before inspecting any outputs.

    File-backed streams retain diagnostics without a pipe waiting on a child
    that inherited its parent's stdout. Linux, macOS and WSL support sessions.
    """
    timeout = analysis_timeout_seconds(timeout)
    timed_out = False
    env = {k: v for k, v in os.environ.items() if k.upper() in _ANALYSIS_ENV}
    launcher = analysis_launcher()
    if launcher is not None:
        command = [str(launcher), *command]
    with stdout_path.open('wb') as stdout, stderr_path.open('wb') as stderr:
        # Only the controller may read replies. A program (or its children)
        # inherits EOF unless it explicitly supplies input to a subprocess.
        with subprocess.Popen(command, cwd=directory, env=env, stdin=subprocess.DEVNULL,
                              stdout=stdout, stderr=stderr,
                              start_new_session=os.name == 'posix') as process:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                # This also removes background children after a parent exits.
                if os.name == 'posix':
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                elif process.poll() is None:
                    process.kill()
                process.wait()
    out = stdout_path.read_text(errors='replace')
    err = stderr_path.read_text(errors='replace')
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout, output=out, stderr=err)
    return subprocess.CompletedProcess(command, process.returncode, out, err)
