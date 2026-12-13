"""Give users an accurate reason when a checked selection returns no eligible entries."""
import csv
import json
from copy import deepcopy
from io import StringIO
from pathlib import Path

import pytest

from aso_agents.design_delivery import write_design_panel
from aso_agents.gui.presentation import result_message
from run_goal_intake import _CliNarrator


def example():
    shortage = "requested_candidate_count_not_delivered"
    return {
        "status": "fatal",
        "error": {"kind": "integrity_check_failed", "blocking_errors": [shortage]},
        "recommendation_review": {"status": "no_eligible_candidates", "panel_count": 0},
        "integrity": {
            "ok": False,
            "report_md_exists": True,
            "report_exists": True,
            "blocking_errors": [shortage],
            "design_delivery": {
                "status": "unfulfilled",
                "candidate_rows": 0,
                "selected_panel_distinct_molecules": 0,
                "complete_pool_distinct_molecules": 0,
                "errors": [shortage],
            },
        },
        "run_dir": "/reports/example",
        "artifacts": {"report_md": "/reports/example/report.md"},
        "decision_log_path": "/reports/decisions.txt",
    }


def terminal(payload):
    out = StringIO()
    _CliNarrator(stream=out, enable_stream=False, enable_spinner=False).show_failure(payload)
    return out.getvalue()


@pytest.mark.parametrize(
    "state_status,terminal_status", [("failed", None), ("completed", None), ("failed", "fatal")]
)
def test_saved_state_retains_blocker_in_structured_result(
    tmp_path, monkeypatch, state_status, terminal_status
):
    from aso_agents import agentic_runner as runner

    monkeypatch.setattr(
        runner, "_derive_next_actions", lambda payload: {"terminal_status": terminal_status}
    )
    p = example()
    record = tmp_path / "recommended_shortlist.json"
    record.write_text(json.dumps({"review": {"status": "no_eligible_candidates"}, "records": []}))
    state = {
        "run_dir": str(tmp_path),
        "status": state_status,
        "integrity": p["integrity"],
        "last_error": p["error"],
        "artifacts": {
            "paths": {"recommended_shortlist_json": str(record)},
            "exists": {"recommended_shortlist_json": True},
        },
    }
    path = tmp_path / "run_state.json"
    path.write_text(json.dumps(state))
    actual = runner._infer_status_from_state(path)
    assert actual["status"] == "fatal" and actual["integrity"] == state["integrity"]
    assert actual["error"]["blocking_errors"] == state["last_error"]["blocking_errors"]
    assert actual["error"]["kind"] == "integrity_check_failed"
    message = actual["error"]["message"]
    assert "requested minimum" in message
    assert result_message(actual) == message and terminal(actual).count(message) == 1
    assert json.loads(path.read_text()) == state
    record.write_text("{}")
    missing = runner._infer_status_from_state(path)
    assert missing["status"] == "fatal" and missing["error"] == p["error"]


def test_unfulfilled_count_keeps_failure_and_identifies_where_to_look():
    payload = example()
    before = deepcopy(payload)
    for text in [terminal(payload), result_message(payload)]:
        assert "No ASOs met all selection requirements." in text
        assert "requested minimum" in text
        assert "report" in text and "missing" in text
        assert "complete." not in text and "retry" not in text
    assert "/reports/example/report.md" in terminal(payload)
    assert "/reports/decisions.txt" in terminal(payload)
    assert before == payload


@pytest.mark.parametrize(
    "alter",
    [
        lambda r: r["error"].update(kind="transport_error"),
        lambda r: r["error"].update(message="Input missing"),
        lambda r: r["integrity"]["blocking_errors"].append("reference_error"),
        lambda r: r["error"]["blocking_errors"].append("missing_requested_output"),
        lambda r: r["integrity"]["design_delivery"].update(errors=[]),
        lambda r: r["integrity"]["design_delivery"].update(complete_pool_distinct_molecules=3),
        lambda r: r["integrity"]["design_delivery"].update(candidate_rows=False),
        lambda r: r["integrity"].update(ok=True),
        lambda r: r.pop("integrity"),
        lambda r: r.pop("recommendation_review"),
        lambda r: r["recommendation_review"].update(status="pending"),
        lambda r: r["recommendation_review"].update(panel_count=None),
        lambda r: r["recommendation_review"].update(panel_count=1),
        lambda r: r.update(status="interrupted"),
    ],
)
def test_never_explain_unrelated_or_partial_results_as_empty(alter):
    p = example()
    alter(p)
    for text in [terminal(p), result_message(p)]:
        assert "No ASOs met all selection requirements." not in text
    if p["error"].get("message"):
        assert "Input missing" in terminal(p) and "Input missing" in result_message(p)


def test_dont_advertise_unavailable_report():
    p = example()
    p["integrity"].update(report_md_exists=False, report_exists=False)
    for text in [terminal(p), result_message(p)]:
        assert "No ASOs met all selection requirements." in text
        assert "report.md" not in text
        assert "saved report" not in text


@pytest.mark.parametrize("source", [{"rows": []}, {"rows": None}, {}])
def test_header_only_panel_does_not_advertise_sequences(tmp_path, source):
    before = deepcopy(source)
    paths = write_design_panel(source, {"target_accessibility": True}, tmp_path)
    md = Path(paths["design_panel_md"]).read_text()
    assert "## Panel availability" in md
    assert "design_panel.csv" in md and "column headings only" in md
    assert "generated_aso_set.json" in md
    assert (
        "No ASOs were selected." if source.get("rows") == [] else "Selection records are unavailable."
    ) in md
    assert "No ASOs met" not in md and "no eligible" not in md
    for misleading in (
        "# Candidate panel",
        "ASO sequences are written",
        "| Candidate |",
        "0 of 0",
        "Preview:",
        "contains sequences",
        "Genome-search results include",
    ):
        assert misleading not in md
    with open(paths["design_panel_csv"]) as f:
        assert list(csv.reader(f)) == [["candidate", "antisense_5to3", "target_5to3"]]
    assert before == source


def test_empty_panel_does_not_drop_the_role_shortfall(tmp_path):
    source = {
        "rows": [],
        "candidate_selection": {
            "method": "ordered_role_local_lexicographic_selection",
            "status": "shortfall",
            "roles": [
                {"role_id": "first", "requested_count": 3, "selected_count": 0, "shortfall_count": 3}
            ],
        },
    }
    md = Path(write_design_panel(source, {}, tmp_path)["design_panel_md"]).read_text()
    assert "| first | 3 | 0 | 3 |" in md
    assert "No ASOs were selected." in md and "contains sequences" not in md
