"""Trace completed splice searches, including incomplete predictions, through the exported report."""
from copy import deepcopy
import importlib
import json

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.report_explainer import _build_design_output_summary_markdown
from aso_agents.route_checks import checked_counts, empty_route_reason, no_panel_reason

router = importlib.import_module("aso_agents.splice_strategy_router_agent")


def row(index, primary="-0.4", guard="0", other="0", **fields):
    return {
        "id": index,
        "delta_names": "donor@200,acceptor@310,donor@400",
        "delta_deletion": ",".join([primary, guard, other]),
        "delta_replacement": ",".join([primary, guard, other]),
        **fields,
    }


def run(tmp_path, rows, *, required=True, **kw):
    source = tmp_path / "input.json"
    source.write_text(json.dumps({"rows": rows}))
    dest = tmp_path / "result.json"
    guards = [
        {"label": label, "required": required, "max_abs_delta": 0.1}
        for label in ["acceptor@310", "donor@400"]
    ]
    result = router.auto_threshold_constrained_site_metrics(
        json_path=str(source),
        output_path=str(dest),
        primary_label="donor@200",
        primary_direction="decrease",
        safeguards_json=json.dumps(guards),
        min_count=1,
        start_threshold=0.5,
        min_threshold=0.05,
        step=0.05,
        **kw
    )
    assert "error" not in result
    payload = json.loads(dest.read_bytes())
    assert payload["threshold_checks"] == checked_counts(result)
    return result, payload


def mixed():
    return [
        row(1, guard="NA"),
        row(2, guard="0.3", other="0.4"),
        row(3, guard="NA", other="-0.4"),
        row(4, primary="0.2"),
        row(5, primary="NA"),
        row(6, shared_context_label="donor@150", shared_context_abs_delta=0.42),
        row(7, guard="0", delta_replacement="-0.4,NA,0"),
    ]


def test_differentiate_incomplete_checks_from_observed_limits_and_no_effect(tmp_path):
    result, payload = run(tmp_path, mixed())
    assert len(result["threshold_history"]) > 1
    assert result["count"] == 0 and payload["rows"] == []
    assert checked_counts(result) == {
        "examined": 7,
        "primary_pass": 4,
        "primary_below": 1,
        "primary_missing": 1,
        "shared_excluded": 1,
        "missing_only": 2,
        "failed_only": 1,
        "both": 1,
        "eligible": 0,
        "required_sites_missing": {"acceptor@310": 3},
        "required_sites_exceeded": {"acceptor@310": 1, "donor@400": 2},
    }
    reason = empty_route_reason(result)
    assert "Of 7 candidate rows, 4 met" in reason
    assert "For 2 rows, at least one required" in reason and "1 row, at least one" in reason
    assert "1 rows" not in reason
    assert pipeline._compact_route_goal_for_report(result)["warning"] == reason
    outcome = pipeline._build_branch_outcomes_for_report(
        {"intent": "splice_modulation"}, {"strategy_routing": {"goals": [result]}}
    )["steric"]
    assert outcome["status"] == "no_candidates_found" and outcome["reason"] == reason


def test_one_missing_and_one_exceeded_value_cannot_pass(tmp_path):
    result, _ = run(tmp_path, [row(1, guard="0.3", delta_replacement="-0.4,NA,0")])
    proof = checked_counts(result)
    assert proof["both"] == 1 and proof["eligible"] == 0
    assert proof["required_sites_missing"] == proof["required_sites_exceeded"] == {"acceptor@310": 1}


def test_zero_is_measured_and_optional_checks_are_not_required(tmp_path):
    result, payload = run(tmp_path, [*mixed(), row(8)])
    assert result["count"] == 1 and payload["rows"][0]["id"] == 8
    assert result["threshold_checks"]["eligible"] == 1 and not empty_route_reason(result)
    advisory, entries = run(tmp_path, mixed(), required=False)
    assert advisory["count"] == 4 and {r["id"] for r in entries["rows"]} == {1, 2, 3, 7}
    assert advisory["threshold_checks"]["eligible"] == 4


def test_count_at_threshold_is_separate_from_the_returned_fallback(tmp_path):
    result, selected = run(
        tmp_path, [row(1, primary="0"), row(2, primary="0", guard="NA")], allow_zero_delta_fallback=True
    )
    assert result["threshold_pass_count"] == checked_counts(result)["eligible"] == 0
    assert result["count"] == 1 and selected["rows"][0]["id"] == 1
    assert empty_route_reason(result) == ""


@pytest.mark.parametrize(
    "field,value",
    [
        ("examined", 0),
        ("missing_only", -1),
        ("primary_pass", True),
        ("both", "1"),
        ("primary_missing", 2),
        ("eligible", 1),
        ("failed_only", 4),
    ],
)
def test_bad_count_never_becomes_a_factual_claim(tmp_path, field, value):
    result, _ = run(tmp_path, mixed())
    result["threshold_checks"][field] = value
    assert checked_counts(result) is None and not empty_route_reason(result)
    assert "missing" not in no_panel_reason({"goals": [result]})


def test_report_avoids_a_winner_when_nothing_was_selected(tmp_path):
    result, _ = run(tmp_path, mixed())
    result.update(rank=1, goal_label="a", rationale="A winning candidate is available.")
    design = tmp_path / "artifacts/design"
    design.mkdir(parents=True)
    table = tmp_path / "artifacts/candidates/scored_tiles.json"
    table.parent.mkdir()
    table.write_text(json.dumps({"rows": mixed()}))

    def report(goals):
        summary = {"goals": goals}
        (design / "strategy_router_summary.json").write_text(json.dumps(summary))
        return _build_design_output_summary_markdown(
            {
                "structured_goal": {"intent": "splice_modulation", "gene_symbol": "EXAMPLE"},
                "tiling": {"scored_tiles_path": str(table)},
                "branch_outcomes": {
                    "steric": {"status": "no_candidates_found", "reason": no_panel_reason(summary)}
                },
            }
        )

    text = report([result])
    assert text.count("Of 7 candidate rows, 4 met") == 1
    assert "No EXAMPLE ASOs qualified" in text and "no qualifying splice candidates" in text
    assert "Why this predicted response ranked first" not in text
    assert "winning candidate" not in text and "top predicted-response candidate set" not in text
    other = deepcopy(result)
    other.update(rank=2, goal_label="b")
    both = report([result, other])
    assert both.count("Of 7 candidate rows, 4 met") == 2
    assert "14 candidate rows" not in both
    other["count"] = 1
    partial = report([result, other])
    assert "No EXAMPLE ASOs qualified" not in partial
    assert "winning candidate" not in partial and partial.count("Of 7 candidate rows, 4 met") == 1
