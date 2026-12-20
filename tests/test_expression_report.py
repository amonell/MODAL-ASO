"""The optional expression lookup and the underlying match search are different steps."""
import copy
import json

import pytest

from aso_agents import html_report
from run_goal_intake import _build_pipeline_decisions

from aso_agents.pipeline import checkpoints as pipeline_checkpoints
from aso_agents.pipeline import recommendations as pipeline_recommendations
from aso_agents.pipeline import report_payload as pipeline_report_payload
from aso_agents.pipeline import report_tools as pipeline_report_tools
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import state as pipeline_state
from aso_agents.pipeline import tiling as pipeline_tiling


def record(expression, branch="tiling_results"):
    return {branch: {"initial_filtering": {"off_target_expression": expression}}}


def stages(goal, final):
    return [s for s in _build_pipeline_decisions(goal, final, [])
            if "expression" in s["title"].lower() or "cellxgene" in s["title"].lower()]


def alerts(goal, final):
    return html_report._collect_alerts({}, {}, goal, final)


@pytest.mark.parametrize("error,marker", [
    ("census_query_failed: https://service.invalid/?token=PRIVATE", "CELLxGENE"),
    ("cellxgene_census_not_available: PRIVATE", "CELLxGENE"),
    ("off_target_expression_timeout: exceeded 9s", "timed out"),
    ("off_target_expression_worker_exited_nonzero: 2", "unavailable"),
    ("other error PRIVATE", "unavailable"),
])
def test_failed_lookup_is_visible_and_never_claims_a_filter(error, marker):
    data = record({"error": error})
    original = copy.deepcopy(data)
    warning, = alerts(data, data)
    assert marker in warning and "Steric" in warning
    assert "off-target expression" in warning.lower() and "zero" in warning
    stage, = stages(data, data)
    assert stage["summary"] == warning
    assert "used for filtering" not in warning
    assert "PRIVATE" not in json.dumps([stage, warning])
    assert data == original


def test_saved_success_does_not_imply_a_filter_or_erase_a_measured_zero():
    saved = {"rows_processed": 12, "rows_with_expression": 12, "cells_total": 900, "cells_sampled": 0,
             "expression_source": "census", "selected_dataset": {"dataset_title": "Recorded dataset",
             "tissue": "test tissue", "cell_types": ["one", "two"]}}
    data = record(saved)
    assert not alerts({}, data)
    stage, = stages({}, data)
    fields = {item["label"]: item["value"] for item in stage["items"]}
    assert fields["Cells sampled"] == "0" and fields["Rows with expression"] == "12"
    assert fields["Dataset"] == "Recorded dataset" and fields["Tissue"] == "test tissue"
    assert fields["Cell types"] == "one, two"
    assert "filtering" not in stage["summary"]


@pytest.mark.parametrize("n", [0, 3])
def test_row_counts_describe_coverage_without_inventing_cause(n):
    data = record({"rows_processed": 12, "rows_with_expression": n}, "gapmer_tiling_results")
    item, = alerts(data, {})
    assert "Gapmer" in item and f"{n} of 12" in item and "zero" in item
    assert "failed" not in item and "low risk" not in item
    assert stages(data, {})[0]["summary"] == item


def test_branches_use_the_latest_record_independently():
    first = {**record({"error": "stale"}), **record({"error": "unavailable"}, "gapmer_tiling_results")}
    latest = record({"rows_processed": 2, "rows_with_expression": 2})
    assert len(stages(first, latest)) == 2
    message, = alerts(first, latest)
    assert "Gapmer" in message and "Steric" not in message
    assert not alerts(latest, {"off_target_expression": {"error": "configuration only"}})


@pytest.mark.parametrize("field", ["expression_by_species", "by_species"])
def test_completed_parent_does_not_hide_missing_species_or_confuse_mapping_status(field):
    data = record({"status": "complete", field: {
        "human": {"rows_processed": 4, "rows_with_expression": 4},
        "mouse": {"error": "census_query_failed: PRIVATE"},
        "rat": {"status": "not_applicable_no_ortholog"}},
        "status_by_species": {"human": "partial_junction_unavailable", "mouse": "expression_failed",
                              "rat": "not_applicable_no_ortholog"}})
    message, = alerts({}, data)
    assert "mouse" in message and "human" not in message and "rat" not in message
    items = stages({}, data)
    assert len(items) == 3 and "PRIVATE" not in json.dumps(items)
    assert any("human" in s["title"] and "4" in json.dumps(s["items"]) for s in items)


def test_failed_species_without_details_remains_visible():
    data = record({"by_species": {}, "status_by_species": {"mouse": "expression_failed",
                                                         "human": "not_run_no_candidates"}})
    warning, = alerts({}, data)
    assert "mouse" in warning and "human" not in warning


@pytest.mark.parametrize("expression", [
    {}, {"rows_processed": 0, "rows_with_expression": 0}, {"status": "not_run"},
    {"reason": "no_cross_species_eligible_candidates", "status_by_species": {"mouse": "not_run_no_candidates"}},
    {"status": "not_applicable_no_ortholog"}, {"rows_processed": "bad", "rows_with_expression": 0},
])
def test_no_failure_inferred_from_absence_or_no_eligible_rows(expression):
    data = record(expression)
    assert not alerts({}, data)
    assert "used for filtering" not in json.dumps(stages({}, data))


def test_static_and_interactive_reports_show_the_same_limitation(tmp_path):
    data = record({"error": "census_query_failed: PRIVATE"})
    payload = html_report.build_goal_intake_html_payload(
        run_dir=str(tmp_path), core_payload={"meta": {"pipeline_alerts": ["Existing note"]},
            "pipeline_decisions": _build_pipeline_decisions(data, data, [])},
        report_manifest={}, structured_goal=data, final_payload=data,
        qa_history=[], report_markdown="# Example", report_explainer={})
    old, note = payload["overview"]["alerts"]
    assert old == "Existing note" and "unavailable" in note
    html = html_report.render_goal_intake_html(payload)
    visible = html.split('id="quick-overview-alerts">', 1)[1].split("</div>", 1)[0]
    assert visible.count(note) == 1 and visible.count(old) == 1
    assert "Limitation" in visible and "PRIVATE" not in visible


def test_markdown_writer_includes_the_same_limit_without_changing_calls_or_existing_content(tmp_path, monkeypatch):
    from aso_agents import pipeline_tools as tools

    data = record({"error": "census_query_failed: PRIVATE"})
    monkeypatch.setattr(pipeline_stage, "_prepare_execution_stage", lambda **kw: {
        "status": "ok", "state": {}, "run_dir": str(tmp_path)})
    monkeypatch.setattr(pipeline_state, "_run_path", lambda root, name: tmp_path / name)
    monkeypatch.setattr(pipeline_tiling, "_load_goal_context_from_run_dir", lambda root: {
        "payload": {}, "final_payload": data, "structured_goal": {}})
    monkeypatch.setattr(pipeline_recommendations, "_emit_v2_generated_design_artifacts", lambda *a, **kw: {})
    monkeypatch.setattr(pipeline_report_payload, "_build_report_payload_manifest", lambda **kw: {"payload_kind": "report_manifest"})
    monkeypatch.setattr(pipeline_checkpoints, "_save_goal_payload", lambda *a: None)
    monkeypatch.setattr(pipeline_stage, "_promote_atomic_status", lambda **kw: kw)
    monkeypatch.setattr(pipeline_report_payload, "_generate_report_explainer", lambda **kw: {"explainer": {
        "summary": {"headline": "Example"}, "key_decisions": [{"title": "Decision"}]}})
    monkeypatch.setattr(pipeline_report_tools, "render_report_markdown", lambda *a: "# Results\n\nKeep this exact line.")
    result = tools.tool_write_markdown_report(str(tmp_path / "state.json"))
    assert result["status"] == "report_markdown_ready"
    md = (tmp_path / "report.md").read_text()
    warning, = alerts({}, data)
    assert md.startswith("# Results\n\nKeep this exact line.")
    assert md.count(warning) == 1 and "PRIVATE" not in md


def test_empty_or_already_annotated_report_is_preserved_and_alerts_are_distinct():
    from aso_agents.expression_report import with_expression_coverage

    data = record({"status": "partial"})
    assert with_expression_coverage("", {}, data) == ""
    assert with_expression_coverage("Keep", {}, {}) == "Keep"
    content = with_expression_coverage("# Results", {}, data)
    warning, = alerts({}, data)
    assert content.count(warning) == 1
    assert with_expression_coverage(content, {}, data) == content
    assert html_report._collect_alerts({"pipeline_alerts": [warning]}, {}, {}, data) == [warning]


def test_untrusted_species_is_not_a_link_or_markdown_heading():
    from aso_agents.expression_report import with_expression_coverage

    data = record({"by_species": {"[private](https://example.invalid)\n# title": {"error": "unavailable"}}})
    output = with_expression_coverage("# Results", {}, data)
    assert "unspecified species" in output and "private" not in output and "# title" not in output
