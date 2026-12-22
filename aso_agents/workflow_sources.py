"""Source files that govern reuse of generated reports and accepted reviews."""

from pathlib import Path


def workflow_sources():
    """Use installed code paths independently of the caller's working directory."""
    package = Path(__file__).resolve().parent
    files = {name: package / name for name in (
        "pipeline_tools.py", "goal_values.py", "route_measurements.py", "workflow_sources.py",
    )}
    files["run_goal_intake.py"] = package.parent / "run_goal_intake.py"
    for folder in ("pipeline", "intake"):
        for path in sorted((package / folder).rglob("*.py")):
            files[path.relative_to(package).as_posix()] = path
    return files
