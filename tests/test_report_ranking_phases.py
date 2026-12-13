"""Planning and comparing measured candidate sets answer different questions."""
from copy import deepcopy
import pytest
from aso_agents.pipeline_tools import _collect_report_pipeline_alerts
from aso_agents.preservation import routing_conflicts
from aso_agents.report_explainer import render_report_markdown
from aso_agents.splice_priority_scope import no_priorities
from test_splice_priority_scope import same_record

EARLIER = (
    "No proposed splice site had an eligible direction after review. "
    "No site was ranked. Check the requested change and the transcript assignments."
)


def planned(legacy=False):
    error = no_priorities([{"unpublished": "decision log"}])
    if legacy:
        error["message"] = EARLIER
    return {"splice_strategy_analysis_error": error}


def ranked():
    return {
        "strategy_routing": {
            "goals": [
                {"rank": 2, "goal_label": "right", "measurement_count": 0},
                {"rank": 1, "goal_label": "left", "measurement_count": 4},
            ]
        }
    }


@pytest.mark.parametrize("legacy", [False, True])
def test_planning_note_and_later_ranking_are_consistent_in_saved_and_new_reports(legacy, monkeypatch):
    from aso_agents import report_explainer as report

    goal, final = planned(legacy), ranked()
    original = deepcopy((goal, final))
    (notice,) = routing_conflicts(goal, final)
    assert "initial" in notice.lower() and "transcript" in notice
    assert "later" in notice.lower() and "candidate sets" in notice
    assert "No site was ranked." not in notice
    assert _collect_report_pipeline_alerts(goal, final).count(notice) == 1
    assert "decision log" not in notice
    body = "# Summary\n\n| rank | set |\n|---|---|\n| 1 | left |\n| 2 | right |"
    monkeypatch.setattr(report, "_render_report_body", lambda *_: body)
    result = render_report_markdown({}, {"preservation_conflicts": [notice]})
    assert result.count(notice) == 1 and result.endswith(body.split("\n", 1)[1])
    assert (goal, final) == original


def test_preliminary_decision_does_not_prohibit_a_subsequent_ranking():
    message = no_priorities([])["message"]
    assert "initial" in message.lower()
    assert "No site was ranked." not in message
    assert "candidate sets" not in message
    assert routing_conflicts(planned(), {}) == [message]


@pytest.mark.parametrize(
    "routing",
    [
        {},
        None,
        {"goals": []},
        {"goals": "ranked"},
        {"goals": [None, {"rank": True}, {"rank": 0}, {"rank": 1.5}, {"rank": "1"}]},
    ],
)
def test_incomplete_or_superseded_routing_never_creates_a_claim_of_later_ranks(routing):
    goal = {**planned(), **ranked()}
    (note,) = routing_conflicts(goal, {"strategy_routing": routing})
    assert "candidate sets" not in note


def test_respect_skipped_route_and_preserve_separate_warnings():
    goal = {**planned(), **ranked()}
    final = {"strategy_routing_skipped": {"preservation_conflicts": ["Earlier site is protected."]}}
    note, other = routing_conflicts(goal, final)
    assert "candidate sets" not in note and other == "Earlier site is protected."


def test_previous_and_updated_planning_warnings_are_deduplicated():
    goal = planned(True)
    final = {**ranked(), **planned(), "pipeline_alerts": [EARLIER, "Different alert."]}
    (note,) = routing_conflicts(goal, final)
    alerts = _collect_report_pipeline_alerts(goal, final)
    assert alerts.count(note) == 1 and EARLIER not in alerts and "Different alert." in alerts


def test_never_imply_missing_measurements_or_unrelated_jobs_are_scored_splice_routes():
    final = ranked()
    for number in (0, None, True, "1", -1):
        final["strategy_routing"]["goals"][0]["measurement_count"] = number
        (note,) = routing_conflicts(planned(), final)
        assert "candidate sets" in note and "predicted" not in note
    final["strategy_routing"]["goals"][0]["measurement_count"] = 3
    assert "by predicted splice response" in routing_conflicts(planned(), final)[0]
    for item in final["strategy_routing"]["goals"]:
        item["modality"] = "gapmer"
    assert "candidate sets" not in routing_conflicts(planned(), final)[0]


def test_detailed_no_priority_reasons_survive_old_notice_repair():
    goal = planned()
    goal["splice_strategy_analysis_error"][
        "message"
    ] = "The requested junction was ambiguous. No site was ranked."
    (note,) = routing_conflicts(goal, ranked())
    assert "ambiguous" in note and "ranked during planning" in note and "later ranking" in note


def test_custom_priority_diagnostic_and_protection_conflict_remain_visible():
    item = {"error": "other", "status": "no_eligible_sites", "message": "This junction is shared."}
    assert routing_conflicts({"splice_strategy_analysis_error": item}, ranked()) == [
        "This junction is shared."
    ]
    goal = same_record("+")
    from test_splice_priority_scope import generate

    result = generate(goal)
    assert result["error"] == "indistinguishable_product_references"
    (notice,) = routing_conflicts({"splice_strategy_analysis_error": result}, ranked())
    assert "preserv" in notice and "same reference" in notice
    assert "No site was ranked." not in notice
    assert "later" in notice.lower() and "candidate sets" in notice
