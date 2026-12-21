"""Check runtime resources and the public scope of a built wheel."""
from pathlib import Path
from email.parser import BytesParser
import sys
import tarfile
import tomllib
import zipfile

root = Path(__file__).resolve().parents[1]
workflow = {"run_goal_intake.py", "aso_agents/pipeline_tools.py", "aso_agents/workflow_sources.py"}
for directory in ("pipeline", "intake"):
    modules = {path.relative_to(root).as_posix() for path in (root / "aso_agents" / directory).rglob("*.py")}
    assert f"aso_agents/{directory}/__init__.py" in modules
    workflow.update(modules)

version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
wheels = list(Path(sys.argv[1]).glob("*.whl"))
assert len(wheels) == 1, wheels
assert wheels[0].name == f"modal_aso-{version}-py3-none-any.whl", wheels[0].name
with zipfile.ZipFile(wheels[0]) as archive:
    names = set(archive.namelist())
    metadata = BytesParser().parsebytes(archive.read(f"modal_aso-{version}.dist-info/METADATA"))
    assert metadata["Name"] == "modal-aso" and metadata["Version"] == version
    required = ["aso_agents/gui/app.py", "aso_agents/gui/artifacts.py", "aso_agents/gui/server.py", "aso_agents/gui/worker.py",
                "aso_agents/resources/gui/mechanisms.png", "aso_agents/resources/gui/mechanisms-mobile.png",
                "aso_agents/resources/gui/test_run/preview.json", "aso_agents/resources/gui/test_run/report.html.gz",
                "aso_agents/cli.py", "aso_agents/encode_rbp_peaks.py", "aso_chemistry.py",
                "aso_agents/review_plan.py", "aso_agents/saved_table.py",
                "aso_agents/resources/tutorial/scored.json",
                "aso_agents/safeguard_review.py",
                "aso_agents/splice_recovery.py",
                "aso_agents/splice_measurement_windows.py",
                "aso_agents/report_tables.py", "aso_agents/transcript_rules.py",
                "aso_agents/resources/tiling/Snakefile", "aso_agents/resources/tiling/filter_mapped.py",
                "aso_agents/resources/tiling/recover_overflow.py",
                "aso_agents/resources/tiling/filter_seqs.py", "aso_agents/resources/tiling/tile_seqs.py",
                "aso_agents/resources/scripts/download_ensembl_reference_assets.py",
                "aso_agents/resources/scripts/run_openspliceai_eval.py",
                "aso_agents/resources/requirements/oligoai.txt",
                "aso_agents/resources/requirements/tools-linux-64.txt",
                "aso_agents/resources/requirements/tools-osx-arm64.txt"]
    assert workflow <= names, workflow - names
    assert all(name in names for name in required), set(required)-set(names)
    forbidden = ("/benchmark/", "/evals/", "__pycache__", "AGENTS.md", ".pyc", "figures/")
    assert not any(any(value in name for value in forbidden) for name in names)
print("Wheel resources and scope verified:", wheels[0].name)

sdists = list(Path(sys.argv[1]).glob("*.tar.gz"))
assert len(sdists) <= 1, sdists
if sdists:
    assert sdists[0].name == f"modal_aso-{version}.tar.gz", sdists[0].name
    with tarfile.open(sdists[0]) as archive:
        prefix = f"modal_aso-{version}/"
        required_source = ["uv.lock", "CITATION.cff", "CHANGELOG.md", "CONTRIBUTING.md", "ci/check_version.py", "tests/fixtures/mapt_group_regression.json",
                           "docs/installation.md", "docs/assets/mechanisms.png", "docs/assets/mechanisms-mobile.png",
                           "aso_agents/gui/app.py", "aso_agents/resources/gui/test_run/report.html.gz"]
        required_source.extend(["docs/workflow-architecture.md", "ci/code_health.py", *sorted(workflow)])
        names = set(archive.getnames())
        assert all(prefix + name in names for name in required_source), required_source
        metadata = BytesParser().parsebytes(archive.extractfile(f"modal_aso-{version}/PKG-INFO").read())
        assert metadata["Name"] == "modal-aso" and metadata["Version"] == version
    print("Source distribution version verified:", sdists[0].name)
