"""A whole installed reference is a lookup source, not a preview of the user's data."""
import json
from pathlib import Path

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents import reference_assets


def task(*files, kind="design_new_asos"):
    return {"task_id": "t1", "task_type": kind,
            "context": {"artifact_refs": [{"path": str(p)} for p in files]}}


def evidence(*tasks):
    sources = []
    for _ in range(2):
        pipeline._extend_goal_audit_evidence_from_declared_artifacts(sources, {"tasks": list(tasks)})
    assert [s["evidence_id"] for s in sources] == [f"artifact.{i}" for i in range(len(sources))]
    return [json.loads(s["text"]) for s in sources]


@pytest.fixture
def installed(tmp_path, monkeypatch):
    root = tmp_path / "installed"
    root.mkdir()
    monkeypatch.setenv("ASO_REFERENCE_DATA_ROOT", str(root))
    return root


@pytest.mark.parametrize("species", sorted(reference_assets.CATALOG))
@pytest.mark.parametrize("field", ["fasta", "gtf"])
@pytest.mark.parametrize("linked", [True, False])
def test_whole_reference_is_available_by_path_without_a_raw_prefix(installed, species, field, linked, monkeypatch):
    source = installed / reference_assets.CATALOG[species][field]
    if linked:
        source.symlink_to(installed.parent / "imported")
    source.write_text("UNRELATED_PREFIX " * 2000)
    other = installed.parent / "user_facts.json"
    other.write_text('{"quality":"check","unknown":null,"threshold":0}')
    original = Path.open

    def watch(path, *args, **kwargs):
        assert path.resolve() != source.resolve(), "intake opened the installed data file"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", watch)
    record, user = evidence(task(source, other))
    assert record["declared_ref"] == str(source)
    assert record["resolved_path"] == str(source)
    assert "UNRELATED_PREFIX" not in record["excerpt"]
    assert "reference" in record["excerpt"].lower() and "omitted" in record["excerpt"].lower()
    assert user["excerpt"] == other.read_text()


def test_the_same_name_elsewhere_and_custom_local_files_still_supply_user_evidence(installed):
    name = next(iter(reference_assets.CATALOG.values()))["gtf"]
    for path in (installed.parent / name, installed / "user-annotation.gtf", installed / "custom" / name):
        path.parent.mkdir(exist_ok=True)
        path.write_text("USER_EVIDENCE " * 2000)
        record, = evidence(task(path))
        assert record["excerpt"] == pipeline._artifact_excerpt(path, max_chars=20_000)
        assert record["excerpt"].startswith("USER_EVIDENCE") and record["excerpt"].endswith("<truncated>")


def test_small_supplied_record_and_analysis_requests_keep_their_normal_preview(installed):
    path = installed / next(iter(reference_assets.CATALOG.values()))["gtf"]
    path.write_text("COMPACT_SOURCE")
    assert evidence(task(path))[0]["excerpt"] == "COMPACT_SOURCE"
    path.write_text("USER_EVIDENCE " * 2000)
    analysis = task(path, kind="analyze_artifact")
    analysis["task_id"] = "t2"
    for tasks in [(analysis,), (task(path), analysis), (analysis, task(path))]:
        record, = evidence(*tasks)
        assert record["excerpt"].startswith("USER_EVIDENCE")


def test_design_directory_retains_the_user_table_and_does_not_copy_reference_prefixes(installed):
    filename = next(iter(reference_assets.CATALOG.values()))["gtf"]
    (installed / filename).write_text("UNRELATED_PREFIX " * 2000)
    extra = installed / "my-input.tsv"
    extra.write_text("label\tcount\none\t0\n")
    container, = evidence(task(installed))
    assert filename in container["excerpt"]
    assert "UNRELATED_PREFIX" not in str(container)
    assert container["key_file_excerpts"][extra.name] == extra.read_text()
    assert "UNRELATED_PREFIX" in pipeline._directory_key_artifact_excerpts(installed)[filename]


def test_revision_uses_one_existing_catalog_and_preserves_the_original_prompt():
    first = pipeline._design_goal_synthesis_prompt(request_evidence='x\n "quoted" Ω',
        request_envelope={"tasks": [task()]}, task_index=0)
    second = pipeline._design_goal_synthesis_revision_prompt(
        original_prompt=first, current_goal={"label": "test"}, feedback={"issue": "missing"})
    data = json.loads(second.split("\n\n", 1)[1])
    assert data["original_synthesis_input"] == first
    assert data["prior_structured_goal"] == {"label": "test"}
    assert data["open_execution_obligations"] == {"issue": "missing"}
    assert "canonical_destination_catalog" not in data
    assert json.loads(first.split("\n\n", 1)[1])["canonical_destination_catalog"] == pipeline.canonical_goal_destination_catalog()


@pytest.mark.parametrize("first", ["legacy text", 'request\n\n{"canonical_destination_catalog": {}}'])
def test_revision_adds_catalog_if_original_input_does_not_supply_it(first):
    revised = pipeline._design_goal_synthesis_revision_prompt(original_prompt=first, current_goal={}, feedback={})
    data = json.loads(revised.split("\n\n", 1)[1])
    assert data["original_synthesis_input"] == first
    assert data["canonical_destination_catalog"] == pipeline.canonical_goal_destination_catalog()
