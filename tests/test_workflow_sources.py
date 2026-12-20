"""Nested implementation changes must invalidate every affected type of reuse."""

from hashlib import sha256
from pathlib import Path

from aso_agents import report_build, response_artifacts, shortlist_review
from aso_agents.shortlist_evidence import digest
from aso_agents.workflow_sources import workflow_sources


def test_every_workflow_module_participates_in_review_identities():
    package = Path(__file__).resolve().parents[1] / "aso_agents"
    files = workflow_sources()
    names = {path.relative_to(package).as_posix() for folder in ("pipeline", "intake")
             for path in (package / folder).rglob("*.py")}
    assert "pipeline/state.py" in names
    assert set(files) >= names | {"pipeline_tools.py", "run_goal_intake.py"}
    response = response_artifacts.implementation_identity()
    for name, path in files.items():
        assert response[name] == sha256(path.read_bytes()).hexdigest()
        assert shortlist_review._IMPLEMENTATION_FINGERPRINT[name] == digest(path.read_text(encoding="utf-8"))


def test_installed_export_source_changes_invalidate_reuse(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    saved = work / "table.csv"
    saved.write_text("count\n0\n")
    module = tmp_path / "package" / "pipeline" / "exports.py"
    module.parent.mkdir(parents=True)
    module.write_text("version = 1")
    monkeypatch.setattr(report_build, "workflow_sources", lambda: {"pipeline/exports.py": module})

    before = report_build.build_identity({}, [saved], work)
    module.write_text("version = 2")
    assert before != report_build.build_identity({}, [saved], work)
