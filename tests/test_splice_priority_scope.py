"""Do not rank the discarded site list, even when a broader catalog is present."""
from copy import deepcopy
import json

import pytest

import run_goal_intake as runtime
from aso_agents.preservation import routing_conflicts
from aso_agents.splice_priority_scope import unresolved_product_pair
from test_preservation_measurement_scope import fixture

from aso_agents.intake import strategy_report as intake_strategy_report


def same_record(strand):
    goal = fixture(strand)
    catalog = goal["isoform_transcripts"]
    catalog["normal"]["metadata"] = {"versioned_id": "TX_NORMAL.2", "assembly_name": "reference"}
    catalog["changed"] = deepcopy(catalog["normal"])
    del goal["preservation_targets"][0]["transcript_id"]
    for site in goal["splice_site_plan"]:
        if site["position"] == 250:
            site["position"] = 230
        site.update(present_in=["changed", "normal"], exon_indices={"changed": 2, "normal": 2})
    return goal


def generate(goal):
    return runtime._generate_splice_strategy_analysis(
        goal, goal["isoform_transcripts"], goal["splice_site_plan"],
        [{"isoform_label": "changed", "desired_abundance": "decrease"}],
        user_request="Reduce one product while preserving the other.",
    )


def unexpected(*args, **kwargs):
    pytest.fail("A model was offered a priority that the scope check had already ruled out.")


@pytest.mark.parametrize("strand", ["+", "-"])
def test_identical_resolved_reference_blocks_only_the_conflicting_plan(monkeypatch, strand):
    goal = same_record(strand)
    before = deepcopy(goal)
    monkeypatch.setattr(intake_strategy_report, "resolve_mixed_junction_directions", unexpected)
    monkeypatch.setattr(intake_strategy_report, "generate_splice_strategy_report", unexpected)
    result = generate(goal)
    assert result["error"] == "indistinguishable_product_references"
    assert result["status"] == "no_eligible_sites"
    assert len(result["excluded_suppression_sites"]) == 2
    assert result["reference_conflicts"] == [{"requested_product": "changed", "protected_products": ["normal"],
                                               "shared_transcript_id": "TX_NORMAL.2"}]
    assert "No site was ranked" in result["message"]
    assert goal == dict(before, safeguard_candidates=[])
    goal["splice_strategy_analysis_error"] = result
    assert routing_conflicts(goal, deepcopy(goal)) == [result["message"]]


@pytest.mark.parametrize("change", [
    "another_product", "increase", "alternate_boundary", "version", "other_chromosome",
    "other_strand", "assembly", "unresolved", "explicit_event", "different_id", "missing_exons",
])
def test_related_reference_does_not_by_itself_prove_conflict(change):
    goal = same_record("+")
    catalog, plan = goal["isoform_transcripts"], goal["splice_site_plan"]
    changed = catalog["changed"]
    if change == "increase":
        plan[0]["delta_direction"] = "increase"
    if change == "alternate_boundary":
        changed["exons_tx"][1]["end"] -= 1
    if change == "version":
        changed["metadata"]["versioned_id"] = "TX_NORMAL.3"
    if change == "other_chromosome":
        plan[1]["chrom"] = "chr9"
    if change == "other_strand":
        plan[1]["strand"] = "-"
    if change == "assembly":
        changed["metadata"]["assembly_name"] = "different"
    if change == "unresolved":
        goal["preservation_targets"] = []
    if change == "explicit_event":
        goal["explicit_splice_targets"] = [{"type": "event"}]
    if change == "different_id":
        changed["transcript_id"] = "OTHER"
    if change == "missing_exons":
        changed["exons_tx"] = []
    targets = {"changed", "another"} if change == "another_product" else {"changed"}
    assert unresolved_product_pair(goal, catalog, plan, targets, set(), {"normal"}) is None


def test_candidate_scope_after_mixed_review_cannot_repopulate_from_all_sites(monkeypatch):
    goal = same_record("+")
    goal["isoform_transcripts"]["changed"]["transcript_id"] = "DIFFERENT"

    def skip(_request, candidates, trace):
        assert len(candidates) == 2
        trace.append({"source": "fixture"})
        return {c["label"]: {"direction": "skip"} for c in candidates}

    monkeypatch.setattr(intake_strategy_report, "resolve_mixed_junction_directions", skip)
    monkeypatch.setattr(intake_strategy_report, "generate_splice_strategy_report", unexpected)
    result = generate(goal)
    assert result["status"] == "no_eligible_sites"
    assert result["error"] == "no_eligible_splice_priorities"
    assert result["agent_trace"] == [{"source": "fixture"}]
    assert len(goal["splice_site_plan"]) == 2


def test_distinct_product_still_reaches_review_with_structured_prompt(monkeypatch):
    goal = fixture()
    calls = []

    def review(prompt, context):
        calls.append(prompt)
        assert "no JSON" not in prompt
        assert json.loads(prompt.split("Context for analysis:\n", 1)[1]) == context
        # The reference exon list establishes that the acceptor is shared,
        # even though the short site record names just the changed RNA.
        assert [e["canonical_label"] for e in context["steric_site_candidates"]] == ["donor@250"]
        assert len(context["safeguard_candidates"]) == 2
        return "Review of eligible priorities", []

    monkeypatch.setattr(intake_strategy_report, "generate_splice_strategy_report", review)
    result = generate(goal)
    assert result.get("analysis") == "Review of eligible priorities", result.get("error")
    assert len(calls) == 1


def test_reference_conflict_reaches_recommendation_context_without_internal_trace():
    from aso_agents.shortlist_evidence import review_context

    goal = same_record("+")
    priority = generate(goal)
    priority["agent_trace"] = [{"note": "internal debug information"}]
    goal["splice_strategy_analysis_error"] = priority
    mock = review_context(goal)
    assert mock["unresolved_site_selection"] == [priority["message"]]
    assert "internal debug information" not in json.dumps(mock)


def test_preservation_only_sites_stay_in_monitoring_and_leave_primary_review(monkeypatch):
    goal = fixture()
    plan = goal["splice_site_plan"]
    plan[0]["present_in"] = ["normal"]
    plan[0]["exon_indices"] = {"normal": 2}
    before = deepcopy(plan)

    def review(prompt, context):
        assert [c["canonical_label"] for c in context["steric_site_candidates"]] == ["donor@250"]
        assert sorted(c["label"] for c in context["safeguard_candidates"]) == ["acceptor@201", "donor@250"]
        return "Reviewed the separate event", []

    monkeypatch.setattr(intake_strategy_report, "generate_splice_strategy_report", review)
    assert generate(goal)["analysis"] == "Reviewed the separate event"
    assert plan == before


@pytest.mark.parametrize("bad_at", ["identify", "rank"])
def test_correct_misidentified_or_reversed_priority_at_origin(monkeypatch, bad_at):
    from aso_agents import splice_strategy_agent as strategy
    from test_splice_plan_report import fixture as example

    context, priorities = example()
    context["steric_site_candidates"][0]["recommended_directions"] = [{"direction": "increase"}]
    calls = []

    def model(agent, payload, **kw):
        role = "identify" if agent is strategy._target_identifier_agent else "rank"
        calls.append(role)
        assert payload["permitted_site_directions"] == {"donor@812": ["increase"]}
        bad = role == bad_at and calls.count(role) == 1
        assert ("correction" in payload) == (role == bad_at and not bad)
        if role == "identify":
            return {"targets": [{"label": "acceptor@721" if bad else "donor@812", "desired_direction": "increase"}]}
        result = deepcopy(priorities)
        if bad:
            result[0]["bundle"][0]["desired_direction"] = "decrease"
        return {"ranked_targets": result}

    monkeypatch.setattr(strategy, "_call_agent_json", model)
    report, traces = strategy.generate_splice_strategy_report("Review the specified product.", context)
    assert calls.count(bad_at) == 2 and len(calls) == 3
    assert traces[0]["kind"] == "priority_validation"
    assert "donor@812 (increase)" in report and "donor@812 (decrease)" not in report


def test_repeated_invalid_list_stays_out_of_plan_and_keeps_rejections(monkeypatch):
    from aso_agents import splice_strategy_agent as strategy

    def invalid(agent, payload, **kw):
        assert agent is strategy._target_identifier_agent
        return {"targets": [{"label": "unknown", "desired_direction": "increase"}]}

    monkeypatch.setattr(strategy, "_call_agent_json", invalid)
    goal = fixture()
    result = generate(goal)
    assert result["status"] == "invalid_priorities"
    assert "analysis" not in result and "context_payload" not in result
    assert [d["kind"] for d in result["agent_trace"]] == ["priority_validation"] * 2
    assert routing_conflicts({"splice_strategy_analysis_error": result}, {}) == [result["message"]]


@pytest.mark.parametrize("bad", [
    [], [None], [{}], [{"bundle": []}], [{"bundle": ["not a site"]}],
    [{"bundle": [{"label": ["x"], "desired_direction": "increase"}]}],
    [{"bundle": [{"label": "x", "desired_direction": []}]}],
    [{"bundle": [{"label": "x", "desired_direction": "increase"}]}] * 2,
])
def test_malformed_or_duplicated_ranking_never_silently_promoted(bad):
    from aso_agents.splice_priority_scope import priority_errors
    assert priority_errors(bad, {"x": {"increase"}}, ranking=True)
