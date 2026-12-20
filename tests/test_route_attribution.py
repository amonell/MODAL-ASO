"""Plan order, model rankings and automatic additions are different observations."""
from copy import deepcopy
import json

import pytest

from aso_agents import pipeline_tools as pipeline

from aso_agents.pipeline import route_planning as pipeline_route_planning


def entry(i):
    return dict(site="donor", position=i, decision_direction="increase",
                observed_directional_max_delta=1 / i, observed_directional_support=2,
                observed_max_abs_delta=.8, observed_support=4, routing_selection_source="anchor_candidate")


def example():
    options = [entry(i) for i in (100, 200, 300, 400)]
    context = {"routing_job": {"job_id": "window", "job_label": "example",
                               "targeting_policy": "explicit_user_region", "site_kind": "donor"},
               "per_site_window_program_preseed": {"status": "applied"},
               "splice_site_plan": deepcopy(options)}
    answer = {"ranking_summary": "Consider one option.",
              "ranked_routes": [{"rank": 1, "label": "donor@300", "direction": "increase",
                                 "rationale": "Reviewed first.", "confidence": "medium"}],
              "excluded_routes": [{"label": "donor@200", "direction": "increase", "reason": "Conflict."},
                                  {"label": "donor@100", "direction": "decrease", "reason": "Other direction."}]}
    return context, options, answer


def plan(monkeypatch, tmp_path, *, limit=4, fallback=False):
    context, options, answer = example()
    if fallback:
        answer["ranked_routes"] = []
    before = deepcopy((options, answer))
    monkeypatch.setattr(pipeline_route_planning, "_routing_target_entries", lambda *a, **k: options)
    monkeypatch.setattr(pipeline_route_planning, "rank_route_candidates_with_llm", lambda payload: answer)
    source = tmp_path / "scores.json"
    source.write_text('{"rows":[]}')
    result = pipeline._build_atomic_routing_plan(
        structured_goal=context, scored_path=str(source), run_dir=str(tmp_path),
        flags={"router_max_steps": limit}, debug_dir=str(tmp_path))
    assert before == (options, answer)
    assert "error" not in result
    return result["planner_plan"]


def test_only_entries_in_the_returned_ranking_receive_a_model_rank(monkeypatch, tmp_path):
    context, options, answer = example()
    monkeypatch.setattr(pipeline_route_planning, "rank_route_candidates_with_llm", lambda payload: answer)
    ranked = pipeline._rank_routing_entries_with_llm(
        structured_goal=context, routing_entries=options, debug_dir=str(tmp_path))
    rows = ranked["ranked_entries"]
    assert [r["position"] for r in rows] == [300, 100, 200, 400]
    assert [r.get("llm_route_rank") for r in rows] == [1, None, None, None]
    assert [r["model_disposition"] for r in rows] == ["ranked", "unranked", "excluded", "unranked"]
    assert [r.get("ranking_model") for r in rows] == [ranked["ranking_model"], None, None, None]
    assert rows[2]["model_exclusion_reason"] == "Conflict."
    assert not rows[1].get("model_exclusion_reason")
    assert all(r["routing_selection_source"] == "anchor_candidate" for r in rows)


@pytest.mark.parametrize("limit", [1, 3, 4])
def test_count_only_the_steps_in_the_plan(monkeypatch, tmp_path, limit):
    p = plan(monkeypatch, tmp_path, limit=limit)
    goals = [step["goal"] for step in p["steps"]]
    assert [step["args"]["primary_label"] for step in p["steps"]] == [
        "donor@300", "donor@100", "donor@200", "donor@400"][:limit]
    assert [g["rank"] for g in goals] == list(range(1, limit+1))
    assert p["ranking"]["candidate_count"] == 4
    assert p["ranking"]["model_ranked_count"] == 1
    assert p["ranking"]["rule_added_count"] == limit-1
    assert p["ranking"]["mode"] == ("llm" if limit == 1 else "mixed")
    assert [g["ranking_source"] for g in goals] == ["model"] + ["rule"] * (limit-1)
    assert goals[0]["llm_route_rank"] == 1 and goals[0]["ranking_model"]
    assert all("ranking_model" not in g and "llm_route_rank" not in g for g in goals[1:])
    assert all("LLM-ranked" not in g["notes"] for g in goals[1:])


def test_an_empty_model_list_stays_empty_in_the_decision_record(monkeypatch, tmp_path):
    p = plan(monkeypatch, tmp_path, fallback=True)
    stored = json.loads((tmp_path / "llm_route_ranking_output.json").read_text())
    assert stored["ranked_routes"] == []
    assert stored["review_routes"] and stored["explicit_user_requested_rescue_applied"]
    assert p["ranking"]["mode"] == "rules"
    assert p["ranking"]["model_ranked_count"] == 0
    assert p["ranking"]["rule_added_count"] == len(p["steps"]) > 0
    assert all(g["goal"]["ranking_source"] == "rule" for g in p["steps"])
    assert not any(g["goal"].get("ranking_model") for g in p["steps"])


@pytest.mark.parametrize("fallback", [True, False])
def test_report_and_summary_keep_each_decision(monkeypatch, tmp_path, fallback):
    import run_goal_intake as intake
    from aso_agents.report_approaches import approach_html, project_approaches
    from aso_agents.report_explainer import _build_design_output_summary_markdown

    p = plan(monkeypatch, tmp_path, fallback=fallback)
    goals = [dict(step["goal"], count=2, job_id="example") for step in p["steps"]]
    summary = pipeline._build_routing_job_summary(
        job_state={"goals": goals, "planner_plan": p}, flags={})
    assert summary["meta"]["llm_ranked_routes"] == (not fallback)
    assert summary["meta"]["model_ranked_count"] == int(not fallback)
    assert summary["meta"]["rule_added_count"] == len(goals) - int(not fallback)
    assert bool(summary["meta"]["ranking_model"]) == (not fallback)
    for compact in (pipeline._compact_strategy_routing_for_report, intake._compact_strategy_routing_for_html):
        small = compact(summary)
        assert small["planner_plan"]["ranking"]["rule_added_count"] == p["ranking"]["rule_added_count"]
        assert [r["model_disposition"] for r in small["goals"]] == [g["model_disposition"] for g in goals]
    groups = project_approaches({}, [], summary)
    document = approach_html({"kind": "design", "contexts": [], "approach_rankings": groups})
    assert ("Model rank 1" in document) == (not fallback)
    assert "Added by MODAL-ASO after the model excluded it" in document
    assert "Conflict." in document
    design = tmp_path / "artifacts/design"
    design.mkdir(parents=True, exist_ok=True)
    (design / "strategy_router_summary.json").write_text(json.dumps(summary))
    scores = tmp_path / "artifacts/candidates/scored_tiles.json"
    scores.parent.mkdir(exist_ok=True)
    scores.write_text('{"rows":[]}')
    md = _build_design_output_summary_markdown(
        {"structured_goal": {"intent": "splice_modulation"}, "tiling": {"scored_tiles_path": str(scores)}})
    assert "Added by MODAL-ASO after the model excluded it" in md
    assert ("Why MODAL-ASO included this option" in md) == fallback
    assert ("Model rank 1" in md) == (not fallback)


def test_saved_name_does_not_establish_who_ranked_an_earlier_entry():
    from aso_agents.route_attribution import decision_label, summary_metadata

    legacy = {"ranking_model": "some-model", "rank": 1, "llm_route_rank": 1}
    assert decision_label(legacy) == ""
    meta = summary_metadata([legacy])
    assert meta["unattributed_count"] == 1 and meta["ranking_mode"] == "unknown"
    assert not meta["llm_ranked_routes"]


@pytest.mark.parametrize("raw, expected", [(1, 1), (" 4 ", 4), (0, None), (-2, None), ("²", None),
                                            (1.25, None), (True, None), ("?", None), (None, None)])
def test_show_only_positive_model_ranks(raw, expected):
    from aso_agents.route_attribution import model_rank

    assert model_rank(raw) == expected


def test_rule_metadata_replaces_an_old_model_rank_in_a_reused_entry(monkeypatch, tmp_path):
    context, options, answer = example()
    options[0].update(llm_route_rank=7, ranking_source="model", ranking_model="older", model_exclusion_reason="Old")
    monkeypatch.setattr(pipeline_route_planning, "rank_route_candidates_with_llm", lambda payload: answer)
    ranked = pipeline._rank_routing_entries_with_llm(
        structured_goal=context, routing_entries=options, debug_dir=str(tmp_path))
    row = ranked["ranked_entries"][1]
    assert row["ranking_source"] == "rule" and row["model_disposition"] == "unranked"
    assert not any(row.get(key) for key in ("llm_route_rank", "ranking_model", "model_exclusion_reason"))
    assert options[0]["llm_route_rank"] == 7


def test_preview_limit_does_not_change_decision_totals(tmp_path):
    from aso_agents.report_explainer import _build_design_output_summary_markdown

    rows = [dict(rank=i, goal_label=f"option {i}", count=0 if i < 9 else 1,
                 ranking_source="model" if i < 3 else "rule",
                 model_disposition="ranked" if i < 3 else "unranked") for i in range(1, 13)]
    rows[-1].pop("count")
    design = tmp_path / "artifacts/design"
    design.mkdir(parents=True)
    (design / "strategy_router_summary.json").write_text(json.dumps({"goals": rows}))
    scores = tmp_path / "artifacts/candidates/scored_tiles.json"
    scores.parent.mkdir()
    scores.write_text('{"rows":[]}')
    md = _build_design_output_summary_markdown(
        {"structured_goal": {"intent": "splice_modulation"}, "tiling": {"scored_tiles_path": str(scores)}})
    assert "The model ranked 2 options. MODAL-ASO added 10 for review." in md
    assert "first 8 of 12" in md and "3 of 12" in md and "unavailable for 1" in md


def test_fallback_explanation_never_assigns_a_model_rank_to_a_rule():
    from aso_agents.report_explainer import build_fallback_report_explainer

    first = dict(goal_label="example", rank=1, model_disposition="excluded", ranking_source="rule")
    text = json.dumps(build_fallback_report_explainer({"routing_summary": {"top_goals": [first], "goal_count": 1}}))
    assert "Added by MODAL-ASO after the model excluded it" in text
    assert "candidate count unavailable" in text
    assert "top ranked route" not in text and "0 candidates" not in text


def test_html_escapes_the_saved_rejection():
    from aso_agents.report_approaches import approach_html, project_approaches

    goal = dict(rank=1, goal_label="one", ranking_source="rule", model_disposition="excluded",
                model_exclusion_reason="A < B")
    data = {"kind": "design", "contexts": [], "approach_rankings": project_approaches({}, [], {"goals": [goal]})}
    html = approach_html(data)
    assert "A &lt; B" in html and "A < B" not in html
    assert "Why it ranks first" not in html and "Approach rank 1" not in html
