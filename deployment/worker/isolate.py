#!/usr/bin/python3 -I
"""Launch one controller, and isolate each generated program again without networking."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = Path("/work")
APP = Path("/app")


def namespace(python, base, *, network):
    args = ["/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-all"]
    if network:
        args.append("--share-net")
    args.extend(["--clearenv", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])

    def mount(source, target=None, writable=False):
        args.extend(["--bind" if writable else "--ro-bind", str(source), str(target or source)])

    for path in dict.fromkeys(map(Path, ["/usr", "/bin", "/sbin", "/lib", "/lib64",
                                        "/etc/ld.so.cache", "/etc/localtime", base, python])):
        if path.exists() and (path == Path("/usr") or not path.is_relative_to("/usr")):
            mount(path)
    executable = Path(python) / "bin/python"
    if executable.is_symlink() and executable.readlink().is_absolute():
        link_root = executable.readlink().parents[1]
        if link_root != Path(base) and not link_root.is_relative_to("/usr"):
            mount(link_root.resolve(), link_root)
    for k, v in {"HOME": "/tmp/home", "LANG": "C.UTF-8", "TMPDIR": "/tmp",
                 "PATH": f"{python}/bin:/data/runtime/bin:/usr/bin:/bin",
                 "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1",
                 "OMP_NUM_THREADS": "1", "PYTHONPATH": "/app", "PYTHONNOUSERSITE": "1",
                 "XDG_CACHE_HOME": "/tmp/cache", "MPLCONFIGDIR": "/tmp/mpl"}.items():
        args.extend(["--setenv", k, v])
    return args, mount


def controller(directory, data, budget, log_path=None):
    if sys.prefix == sys.base_prefix or not (Path(sys.prefix) / "pyvenv.cfg").is_file():
        raise ValueError("Run the worker in a dedicated Python 3.11 virtual environment.")
    args, mount = namespace(sys.prefix, sys.base_prefix, network=True)
    for path in ("/etc/hosts", "/etc/nsswitch.conf", "/etc/resolv.conf", "/etc/ssl/certs"):
        mount(Path(path).resolve(), path)
    # Debian's /usr/bin/awk links outside /usr. Expose just that runtime tool.
    link = Path("/etc/alternatives/awk")
    if link.exists():
        mount(link.resolve(), link)
    for source in ("aso_agents", "agents.py", "aso_chemistry.py", "aso_molecule.py",
                   "aso_recipient_report.py", "run_goal_intake.py"):
        mount(ROOT / source, APP / source)
    for name in ("isolate.py", "run.py", "journal.py", "activity.py", "clarify.py"):
        mount(HERE / name, APP / name)
    if log_path is not None:
        mount(log_path, "/pilot.jsonl", writable=True)
    mount(data, "/data")
    # The installer can link model inputs to absolute locations under the data root.
    if data != Path("/data"):
        mount(data)
    if budget is not None:
        mount(budget, "/budget", writable=True)
    mount(directory, WORK, writable=True)
    return args + ["--chdir", str(WORK), "--", sys.executable, "-B", "/app/run.py"]


def analysis(python, runtime, code, diagnostic):
    cwd = Path.cwd()
    if (not cwd.is_relative_to(WORK) or Path(runtime) != APP / "aso_agents/analysis_runtime.py"
            or Path(code).resolve().parent != cwd or not Path(diagnostic).resolve().is_relative_to(cwd)):
        raise ValueError("The analysis must run in the active job directory.")
    # The shebang uses isolated system Python. Mount the controller's actual venv and base.
    args, mount = namespace(Path(python).parents[1], Path(python).resolve().parents[1], network=False)
    mount(APP / "aso_agents", APP / "aso_agents")
    mount(WORK, writable=True)
    return args + ["--chdir", str(cwd), "--", python, runtime, code, diagnostic]


if __name__ == "__main__":
    command = analysis(*sys.argv[1:])
    os.execv(command[0], command)
