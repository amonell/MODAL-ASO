"""A site in the scoped execution plan need not have come from the user."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from aso_agents import pipeline_tools as pipeline
from aso_agents.route_request import ranker_context, response_evidence, saved_request
from aso_agents.report_explainer import _build_design_output_summary_markdown

from aso_agents.pipeline import route_planning as pipeline_route_planning
from aso_agents.pipeline import route_sites as pipeline_route_sites
from aso_agents.pipeline import routing as pipeline_routing
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import tiling as pipeline_tiling


@pytest.mark.parametrize("source", ["saved_request", "child_task", "unavailable"])
def test_guard_review_uses_the_same_request_boundaries_and_rechecks_on_resume(
    tmp_path, monkeypatch, source
):
    from aso_agents import safeguard_review as review
    from test_safeguard_plan_review import case, reviewer

    instruction = "Preserve the named reference."
    saved = {"request_source": source}
    if source == "saved_request":
        saved["user_request"] = instruction
    elif source == "child_task":
        saved["scoped_task"] = instruction
    goal = {
        "_ranking_request": saved,
        "request_text": "Other task.",
        "user_request": "Obsolete request.",
    }
    prompts = []

    def capture(payload, traces):
        prompts.append(payload["context"])
        return reviewer(payload)

    monkeypatch.setattr(review, "_review_batch", capture)
    for _ in range(2):
        result = review.review_plan(goal, [case()], checkpoint_directory=tmp_path)
        assert result["status"] == "completed"
    (context,) = prompts
    assert context["request"] == (instruction if source == "saved_request" else "")
    assert context.get("scoped_task") == (instruction if source == "child_task" else None)
    assert context["request_source"] == source
    assert "Other task" not in str(context) and "Obsolete request" not in str(context)
    goal["_ranking_request"] = {"request_source": "saved_request", "user_request": "Changed request."}
    review.review_plan(goal, [case()], checkpoint_directory=tmp_path)
    assert len(prompts) == 2 and prompts[1]["request"] == "Changed request."


@pytest.mark.parametrize("source", ["payload", "envelope", "file", "direct", "child", "orphan", "none"])
def test_ranker_separates_user_words_and_child_task_from_execution_details(tmp_path, source):
    text = "Choose a site while preserving the other transcript."
    goal = {"routing_job": {"targeting_policy": "explicit_user_region", "site_kind": "donor"}}
    context = {}
    if source == "payload":
        context = {
            "payload": {"request": " " + text + " "},
            "request_envelope": {"request_text": "obsolete"},
        }
    elif source == "envelope":
        context = {"request_envelope": {"request_text": text}}
    elif source == "file":
        (tmp_path / "request.txt").write_text(text)
    elif source == "direct":
        goal["request_text"] = text
    elif source in ("child", "orphan"):
        tmp_path = tmp_path / "child_runs" / "one"
        tmp_path.mkdir(parents=True)
        secret = "unrelated parent instructions"
        goal["user_request"] = secret
        context = {"payload": {"request": secret}, "request_envelope": {"request_text": secret}}
        (tmp_path / "request.txt").write_text(secret)
        if source == "child":
            context["request_envelope"]["tasks"] = [{"label": text}]
    goal["_ranking_request"] = saved_request(tmp_path, context)
    original = deepcopy((goal, context))
    packet = pipeline._build_route_ranker_payload(
        structured_goal=goal, routing_entries=[], runtime=SimpleNamespace()
    )
    assert original == (goal, context)
    assert packet["job"]["targeting_policy"] == "fixed_region"
    assert packet["job"]["site_kind"] == "donor"
    assert goal["routing_job"]["targeting_policy"] == "explicit_user_region"
    assert "unrelated parent instructions" not in json.dumps(packet)
    if source in ("orphan", "none", "child"):
        assert packet["user_request"] is None
        assert packet.get("scoped_task") == (text if source == "child" else None)
    else:
        assert packet["user_request"] == text
        assert packet["request_source"] == ("structured_goal" if source == "direct" else "saved_request")


def test_request_fields_cannot_replace_the_candidate_data():
    context = ranker_context(
        {
            "_ranking_request": {
                "request_source": "saved_request",
                "candidates": ["extra"],
                "user_request": "Assess these records",
                "scope": "other",
            }
        },
        {"job_id": "one"},
    )
    assert set(context) == {"user_request", "request_source", "job"}


def test_pipeline_reads_saved_request_into_job_without_rewriting_the_goal(tmp_path, monkeypatch):
    text = "Choose the site and explain the choice."
    job = {"job_id": "one", "run_splice_router": True, "allow_full_copy": True}
    goal = {"steric_design_jobs": [job]}
    table = tmp_path / "table.json"
    table.write_text('{"rows":[]}')
    final = {
        "structured_goal": goal,
        **goal,
        "steric_tiling_results_by_job": {"one": {"scored_tiles_path": str(table)}},
    }
    monkeypatch.setattr(
        pipeline_stage,
        "_prepare_execution_stage",
        lambda **kw: {"status": "ok", "state": {}, "run_dir": str(tmp_path)},
    )
    monkeypatch.setattr(pipeline_stage, "_resolve_run_splice_router", lambda path: True)
    monkeypatch.setattr(pipeline_stage, "_artifact_markers_for_run", lambda path: {})
    monkeypatch.setattr(
        pipeline_tiling,
        "_load_goal_context_from_run_dir",
        lambda path: {
            "payload": {"request": text},
            "request_envelope": {},
            "final_payload": final,
            "structured_goal": goal,
        },
    )
    monkeypatch.setattr(
        pipeline_route_sites,
        "_goal_for_routing_job",
        lambda structured_goal, job: deepcopy({**structured_goal, "routing_job": job}),
    )

    class AtRanking(Exception):
        pass

    def plan(**kwargs):
        assert kwargs["structured_goal"]["_ranking_request"] == {
            "user_request": text,
            "request_source": "saved_request",
        }
        assert "_ranking_request" not in goal
        raise AtRanking()

    monkeypatch.setattr(pipeline_routing, "_build_atomic_routing_plan", plan)
    with pytest.raises(AtRanking):
        pipeline.tool_build_routing_plan(state_path="state.json")


@pytest.mark.parametrize(
    "attribution",
    [
        "This site was chosen by the user.",
        "This matches the requested exon-4 window.",
        "You asked to use this junction.",
        "This user-specified donor has an effect.",
        "This is your acceptor.",
    ],
)
def test_do_not_guess_who_selected_a_site(attribution):
    entry = {"observed_support": 9, "observed_directional_support": 4}
    assert "4 of 9" in response_evidence(entry, attribution)
    for n in (None, 0, 2, True, 4.8):
        assert "unverified" in response_evidence({**entry, "observed_support": n}, attribution)
    original = "The requested-direction change favors this donor site."
    assert response_evidence(entry, original) == original


@pytest.mark.parametrize("options", [1, 2])
def test_route_evidence_and_heading_keep_recorded_order_and_raw_result(tmp_path, monkeypatch, options):
    runtime = SimpleNamespace(_canonical_site_label=lambda e: f"{e['site']}@{e['position']}")
    monkeypatch.setattr(pipeline_runtime, "_goal_runtime_module", lambda: runtime)
    raw = "Matches the requested intronic donor region."
    entries = [
        {
            "site": "donor",
            "position": p,
            "decision_direction": "increase",
            "observed_support": 12,
            "observed_directional_support": 7,
            "observed_directional_max_delta": 0.5,
            "observed_opposite_max_delta": 0.2,
        }
        for p in (101, 301)[:options]
    ]
    order = [e["position"] for e in reversed(entries)]

    def rank(packet):
        assert packet["user_request"] == "Please select an intervention site."
        assert len(packet["candidates"]) == options
        return {
            "ranking_summary": raw,
            "ranked_routes": [
                {
                    "rank": i,
                    "label": f"donor@{p}",
                    "direction": "increase",
                    "confidence": "medium",
                    "rationale": raw,
                }
                for i, p in enumerate(order, 1)
            ],
        }

    monkeypatch.setattr(pipeline_route_planning, "rank_route_candidates_with_llm", rank)
    goal = {"request_text": "Please select an intervention site."}
    result = pipeline._rank_routing_entries_with_llm(
        structured_goal=goal, routing_entries=entries, debug_dir=str(tmp_path)
    )
    assert [r["position"] for r in result["ranked_entries"]] == order
    first = result["ranked_entries"][0]
    assert raw in Path(result["output_path"]).read_text()
    assert first["ranking_option_count"] == options
    assert "7 of 12" in first["ranking_rationale"] and "requested" not in result["ranking_summary"]
    design = tmp_path / "artifacts/design"
    design.mkdir(parents=True)
    row = {
        **first,
        "count": 1,
        "rank": 1,
        "goal_label": "example",
        "rationale": first["ranking_rationale"],
    }
    (design / "strategy_router_summary.json").write_text(json.dumps({"goals": [row]}))
    table = tmp_path / "artifacts/candidates/scored_tiles.json"
    table.parent.mkdir()
    table.write_text('{"rows":[]}')
    md = _build_design_output_summary_markdown(
        {"structured_goal": {"intent": "splice_modulation"}, "tiling": {"scored_tiles_path": str(table)}}
    )
    assert "7 of 12" in md and raw not in md and "ranked first" not in md
    assert ("Only one predicted response" in md) == (options == 1)
    assert ("Evidence for the first predicted response" in md) == (options == 2)
