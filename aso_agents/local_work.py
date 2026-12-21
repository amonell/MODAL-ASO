"""Check planned work before launching it and stop local workers on expiry."""
from pathlib import Path
import os
import signal
import subprocess
import tempfile

from .provider_recovery import interrupt
from .review_limits import TILING_ROWS, automatic_tile_limit, local_seconds


def check_automatic_tiling(goal, configs):
    """Bound the size of searches expanded by the controller. Never trim a plan.

    Count every possible start in each actual BED supplied to the tiler.
    Grouping can share work across several requests with the same chemistry.
    Overlaps and exclusions can reduce the final number of unique rows.
    """
    limit = automatic_tile_limit()
    programs = goal.get("design_programs") or []
    if limit is None or not any(isinstance(p, dict) and p.get("targeting_policy") == "exploratory_derived"
                                for p in programs):
        return
    windows = total = 0
    for entry in configs:
        config = entry["config"]
        length = config["tile_len"]
        if type(length) is not int or length < 1:
            raise ValueError("Missing or invalid tile length in search configuration.")
        with Path(config["bed_path"]).open(encoding="utf-8") as source:
            for line in source:
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 6 or not 0 <= int(fields[1]) < int(fields[2]):
                    raise ValueError("Invalid search window in generated BED file.")
                total += max(0, int(fields[2]) - int(fields[1]) - length + 1)
                windows += 1
    if total > limit:
        interrupt("automatic_tiling_size",
                  f"Paused before tiling. The plan includes automatically selected regions and "
                  f"up to {total:,} starting positions in {windows:,} windows across "
                  f"{len(configs):,} groups. The review threshold is {limit:,}. No region was removed. "
                  f"Check the BED files beside the tiling outputs. Narrow the request or set "
                  f"{TILING_ROWS}={total} to allow this search when resuming.")
    return total


def _terminate(process):
    """Do not leave the shell's children working on a timed-out result."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.kill()
    process.wait()


def run_local(command, *, env=None, cwd=None, shell=False, log=None):
    """Run a trusted installed tool for at most the remaining active time.

    Use file-backed streams so that an inherited pipe cannot keep a worker
    alive after timeout. No subprocess is launched once the time has elapsed.
    """
    seconds = local_seconds()
    if seconds is None:
        streams = ({"capture_output": True, "text": True} if log is None else
                   {"stdout": log, "stderr": subprocess.STDOUT})
        return subprocess.run(command, env=env, cwd=cwd, shell=shell, check=False, **streams)
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        seconds = local_seconds()
        with subprocess.Popen(command, cwd=cwd, env=env, shell=shell,
                              stdin=subprocess.DEVNULL, stdout=out if log is None else log,
                              stderr=err if log is None else subprocess.STDOUT,
                              start_new_session=os.name == "posix") as proc:
            try:
                proc.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                _terminate(proc)
                local_seconds()  # Raise the enclosing run or review pause.
                raise
            except BaseException:
                _terminate(proc)
                raise
        local_seconds()
        if log is not None:
            return subprocess.CompletedProcess(command, proc.returncode)
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(command, proc.returncode, out.read().decode(errors="replace"),
                                           err.read().decode(errors="replace"))
