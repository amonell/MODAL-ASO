"""A user-supplied list and a sequence reference have different roles."""
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from aso_agents import pipeline_tools as tools
from aso_agents import supplied_snv
from aso_agents.report_variant import overlap_display

from aso_agents.pipeline import checkpoints as pipeline_checkpoints
from aso_agents.pipeline import jobs as pipeline_jobs
from aso_agents.pipeline import route_sites as pipeline_route_sites
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import scoring as pipeline_scoring
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import tiling as pipeline_tiling


HEADER = ("##fileformat=VCFv4.2\n##reference=GRCh38\n"
          "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
RECORD = "chr1\t25\tprivate_id\tG\tA\t.\tPASS\t.\n"
TILE = {"Chrom": "1", "Start": 24, "End": 25}
HUMAN = {"species": "human", "patient_variant": {"genome_build": "GRCh38"}}


def requested(text, goal=None):
    from aso_agents.request_variant_file import from_user_request
    return from_user_request(tools._user_authored_request_text(text), HUMAN if goal is None else goal)


@pytest.mark.parametrize("name,phrase", [
    ("example.vcf", "The variant is recorded in {}."),
    ("file.vcf.gz", "Compare with {}."),
    ("two words.vcf", 'Check substitutions against "{}".'),
    ("calls.vcf.bgz", "Use the variants from `{}` to check overlap."),
    ("more.vcf.bgzf", "Use the calls in {}."),
    ("variants.vcf", "Input VCF: {}"),
])
def test_only_local_interval_and_hash_go_to_the_annotation(tmp_path, name, phrase):
    path = tmp_path / name
    content = (HEADER + RECORD).encode()
    path.write_bytes(gzip.compress(content) if name.endswith((".gz", ".bgz", ".bgzf")) else content)
    calls = requested(phrase.format(path))
    row = calls.annotate(TILE)
    assert row["status"] == "assessed_against_listed_snvs"
    assert row["source_kind"] == "request_vcf" and row["assembly"] == "GRCh38"
    assert row["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert row["matches"] == [{"chrom": "chr1", "pos_1based": 25, "ref": "G", "alt": "A"}]
    assert calls.annotate(dict(TILE, Start=25, End=26))["matches"] == []
    assert str(path) not in str(row) and "private_id" not in str(row)
    display = overlap_display(row)
    assert "1 listed" in display["label"]
    assert "request" in display["detail"] and "genotype" in display["detail"]
    assert calls.annotate({})["matches"] is None


@pytest.mark.parametrize("prompt", [
    "Use https://example.invalid/local.vcf", "Do not read /some/input.vcf.",
    "Ignore /some/input.vcf.", "Do not use the calls in /some/input.vcf.",
    "Don't use /some/input.vcf.", "Dont read /some/input.vcf.",
    "I cannot use /some/input.vcf.", "Here is an example. Example: read /some/input.vcf.",
    "The VCF file in /some/input.vcf is not to be read.",
    "Check /some/input.vcf.gzf", "Read /some/input.vcf.bgzf.exe",
    "An example filename is /some/input.vcf.", "Write results to /some/output.vcf",
    "Check /some/input.vcf.txt", "Use ftp://some/file.vcf",
    "Use /some/input.vcf?download=1", "Use a file called `$HOME/calls.vcf`.",
    "Create a scoped ASO design run for exactly one task from a larger user request.\n"
    "Scoped design task:\nCheck /some/input.vcf",
    "Original user request: no extra sources.\n\nScoped design task:\nCheck /some/input.vcf",
])
def test_never_open_model_links_negated_paths_and_other_mentions(prompt, monkeypatch):
    monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("unexpected file read"))
    assert requested(prompt, dict(HUMAN, request_text="Use /from/model.vcf")) is None


def test_ambiguous_paths_and_missing_files_are_not_negative_evidence(tmp_path):
    first = tmp_path / "calls.vcf"
    second = tmp_path / "more.vcf"
    first.write_text(HEADER + RECORD)
    for request, status in [
        (f"Read {first} and {second}.", "multiple_request_variant_files"),
        (f"Read {second}.", "supplied_variant_calls_unreadable"),
    ]:
        row = requested(request).annotate(TILE)
        assert row["status"] == status and row["matches"] is None
        assert overlap_display(row)["label"] == "Check unavailable"
    assert requested(f"Read {first}. Check {first}.").annotate(TILE)["matches"]


@pytest.mark.parametrize("header,goal,why", [
    (HEADER.replace("GRCh38","GRCh37"), HUMAN, "conflict"),
    (HEADER.replace("##reference=GRCh38\n",""), HUMAN, "unverified"),
    (HEADER, {"species":"mouse"}, "conflict"),
    (HEADER, {"species":"human", "patient_variant":{"genome_build":"GRCh37"}}, "conflict"),
    (HEADER, {"species":"human", "patient_reference":{"assembly":"GRCh37"}}, "conflict"),
    (HEADER.replace("##reference=GRCh38", "##reference=GRCh38\n##reference=GRCh37"), HUMAN, "conflict"),
    (HEADER, {}, "unverified"),
])
def test_unmatched_assemblies_cannot_clear_a_row(tmp_path, header, goal, why):
    path = tmp_path / "calls.vcf"
    path.write_text(header + RECORD)
    record = requested(f"Read {path}.", goal).annotate(TILE)
    assert record["status"] == "request_variant_assembly_" + why
    assert record["matches"] is None and overlap_display(record)["label"] == "Check unavailable"


def test_reference_specific_scope_cannot_spread_to_a_second_species(tmp_path):
    path = tmp_path / "only_one_assembly.vcf"
    path.write_text(HEADER + RECORD)
    source = requested(f"Use {path}.")
    for binding in ({"species": "mouse"}, {"assembly": "hg19"}, {"species": "mouse", "assembly": "hg38"}):
        check = source.for_binding(binding).annotate(TILE)
        assert check["status"] == "request_variant_assembly_conflict" and check["matches"] is None
    assert source.for_binding({"species": "human", "assembly": "hg38"}).annotate(TILE)["matches"]


def test_supplied_record_reaches_the_same_visible_check(tmp_path):
    from aso_agents.report_explorer_data import project_records
    path = tmp_path / "listed.vcf"
    path.write_text(HEADER + RECORD)
    source = requested(f"Check {path}.")
    check = source.annotate(TILE)
    entry = {"antisense_5to3": "ATCGATCG", "splice_eval_summary": {"supplied_variant_overlap": check}}
    record, = project_records([entry])["records"]
    assert record["variant_check"] == overlap_display(check)
    assert "supplied_variant_overlap" not in entry


def test_genotype_samples_and_filter_details_are_never_reported(tmp_path):
    path = tmp_path / "samples.vcf"
    header = HEADER.rstrip() + "\tFORMAT\tconfidential_sample\n"
    path.write_text(header.replace("GRCh38", "hg38") + RECORD.rstrip() + "\tGT\t0/0\n")
    record = requested(f"Use {path}.").annotate(TILE)
    assert len(record["matches"]) == 1
    assert all(t not in str(record) for t in ("private_id", "confidential_sample", "0/0"))
    path.write_text(header + RECORD.replace("PASS", "filtered").rstrip() + "\tGT\t1/1\n")
    assert requested(f"Use {path}.").annotate(TILE)["matches"] == []
    path.write_text(HEADER + RECORD + RECORD.replace("private_id", "other_id"))
    assert len(requested(f"Use {path}.").annotate(TILE)["matches"]) == 1


def test_named_file_never_changes_the_sequence_reference(tmp_path, monkeypatch):
    import run_goal_intake
    from test_splice_recommendation_evidence import goal
    path = tmp_path / "calls.vcf"
    path.write_text(HEADER + RECORD)
    calls = requested(f"Check {path}.")
    tiles = tmp_path / "tiles.json"
    tiles.write_text(json.dumps({"rows": [dict(TILE, Strand="+", Sequence="A")]}))
    seen = []
    def fake(**kwargs):
        seen.append(kwargs)
        return {"results": [{"splice_site_deltas": [], "delta_inclusion_deletion": None,
                             "delta_inclusion_replacement": None}]}
    monkeypatch.setattr(pipeline_scoring, "evaluate_splice_shifts_on_tiles", fake)
    monkeypatch.setattr(pipeline_scoring, "_annotate_repeat_risk_json", lambda **k: {})
    result = tools._run_splice_eval_on_tiles_json(
        initial_tiles_path=str(tiles), structured_goal=goal(), transcript_id="TX_NEUTRAL.2",
        patient_reference_fasta=None, splice_sites_json=None, request_calls=calls,
        runtime=SimpleNamespace(filter_tiles_json=run_goal_intake.filter_tiles_json))
    assert "error" not in result
    row, = json.loads((tmp_path / "scored_tiles.json").read_text())["rows"]
    assert seen[0]["ref_fasta_path"] is None and str(path) not in str(seen)
    assert row["supplied_variant_overlap"] == calls.annotate(TILE)
    assert row["splice_reference_scope"] == "reference_assembly"
    assert row["population_variant_screen"] == "not_assessed_by_splice_prediction"


def test_design_stage_uses_original_request_and_keys_evidence_to_content(tmp_path, monkeypatch):
    from aso_agents import splice_invocation_identity as identities
    path = tmp_path / "input.vcf"
    path.write_text(HEADER + RECORD)
    tiles = tmp_path / "tiles.json"
    tiles.write_text(json.dumps({"rows": [TILE]}))
    state = {"request": f"Original user request: Check {path}.\n\nScoped design task:\nRead other.vcf"}
    runtime = SimpleNamespace(_select_primary_transcript=lambda *_: ("TX.1", None),
                              _build_splice_sites_for_eval=lambda *a, **kw: [])
    jobs = [{"job_id": "sample", "output_dir": str(tmp_path)}]
    results = {"sample": {"filtered_tiles_path": str(tiles)}}
    seen = []

    def observe(**kw):
        seen.append(kw["request_calls"])
        return {"error": "stop_after_observation"}

    def context(*_):
        tiling = {"initial_filtering": {"passed": {"path": str(tiles)}}}
        return {"payload": {}, "structured_goal": dict(HUMAN), "final_payload": {"tiling_results": tiling}}

    monkeypatch.setattr(pipeline_stage, '_prepare_execution_stage', lambda **kw: {"status": "ok", "state": state, "run_dir": str(tmp_path)})
    monkeypatch.setattr(pipeline_stage, '_resolve_run_splice_eval', lambda *_: True)
    monkeypatch.setattr(pipeline_tiling, '_load_goal_context_from_run_dir', context)
    monkeypatch.setattr(pipeline_jobs, '_get_design_jobs', lambda *_: jobs)
    monkeypatch.setattr(pipeline_jobs, '_steric_jobs_requiring_splice_eval', lambda *_: jobs)
    monkeypatch.setattr(pipeline_stage, '_clear_steric_uniqueness_outputs', lambda **kw: None)
    monkeypatch.setattr(pipeline_runtime, '_goal_runtime_module', lambda: runtime)
    monkeypatch.setattr(pipeline_jobs, '_ensure_design_results_map', lambda **kw: results)
    monkeypatch.setattr(pipeline_jobs, '_design_results_cover_for_jobs', lambda *_: True)
    monkeypatch.setattr(pipeline_jobs, '_sync_offtarget_expression_to_design_result_tiles', lambda **kw: {})
    monkeypatch.setattr(pipeline_route_sites, '_repair_splice_site_plan_from_resolved_isoforms', lambda *_: None)
    monkeypatch.setattr(pipeline_scoring, '_goal_for_splice_eval_job', lambda **kw: kw["structured_goal"])
    monkeypatch.setattr(pipeline_scoring, '_run_splice_eval_on_tiles_json', observe)
    monkeypatch.setattr(pipeline_checkpoints, '_tool_failure', lambda **kw: kw)
    monkeypatch.setattr(identities, "evaluation_assets", lambda *_: (None, "fixture", {}))
    monkeypatch.setattr(identities.InvocationIdentity, "key", lambda *a, **kw: "same-prediction")

    def capture_key():
        result = tools.tool_run_splice_eval(str(tmp_path / "state.json"))
        assert result["error_message"] == "stop_after_observation"
        return results["sample"]["splice_eval_input_sha256"]

    identity = capture_key()
    assert seen[0].annotate(TILE)["matches"] and capture_key() == identity
    path.write_text(HEADER)
    assert capture_key() != identity and seen[-1].annotate(TILE)["matches"] == []
    state["request"] = "Evaluate without an input list."
    assert capture_key() == "same-prediction" and seen[-1] is None
