"""A reference or requested observation must not acquire a direction in transit."""
from copy import deepcopy

import pytest

import run_goal_intake as intake
from aso_agents import pipeline_tools as pipeline
from aso_agents.goal_contract import evaluation_target_direction_issues


def declared(role, **extra):
    return dict(target_type="exon", objective_type=role, chrom="chr1", start=20, end=29,
                strand="+", reference_transcript_id="TX.1", **extra)


@pytest.mark.parametrize("role", ["identity_anchor", "monitoring_safeguard"])
@pytest.mark.parametrize("effect", ["inclusion", "skipping", None])
def test_background_keeps_its_role_through_conversion_and_normalization(role, effect):
    target = declared(role)
    assert evaluation_target_direction_issues(target) == []
    goal = dict(intent="splice_modulation", desired_effect=effect, evaluation_targets=[target],
                splice_isoform_objectives=[{"transcript_id": "OTHER.1", "desired_abundance": "increase"}])
    original = deepcopy(goal)
    converted, = intake._evaluation_targets_to_explicit_splice_targets(goal)
    assert goal == original
    assert not converted.get("desired_delta")
    assert converted["objective_type"] == role
    assert converted["reference_transcript_id"] == "TX.1"
    goal["explicit_splice_targets"] = [converted]
    normalized, = intake._normalize_explicit_splice_targets(goal, {})
    assert not normalized.get("desired_delta")
    assert normalized["objective_type"] == role
    assert normalized["reference_transcript_id"] == "TX.1"


@pytest.mark.parametrize("role", ["primary_outcome", "route_target"])
@pytest.mark.parametrize("direction", ["increase", "decrease"])
def test_declared_direction_survives_unrelated_global_default(role, direction):
    target = declared(role, desired_delta=direction)
    goal = dict(intent="splice_modulation", desired_effect="inclusion", evaluation_targets=[target])
    converted, = intake._evaluation_targets_to_explicit_splice_targets(goal)
    assert converted["desired_delta"] == direction
    assert converted["objective_type"] == role


def test_legacy_untyped_span_keeps_the_original_default():
    target = declared("identity_anchor")
    target.pop("objective_type")
    goal = dict(intent="splice_modulation", desired_effect="skipping", evaluation_targets=[target])
    converted, = intake._evaluation_targets_to_explicit_splice_targets(goal)
    assert converted["desired_delta"] == "decrease"


@pytest.mark.parametrize("role", ["identity_anchor", "monitoring_safeguard"])
def test_overlay_must_preserve_the_same_role_and_reference(role):
    ctx = {"evaluation_targets": [declared(role)]}
    goal = pipeline._overlay_request_context_on_goal(
        {"intent": "splice_modulation", "desired_effect": "inclusion"}, ctx, ""
    )
    target, = goal["explicit_splice_targets"]
    assert target["objective_type"] == role
    assert target["reference_transcript_id"] == "TX.1"
    assert intake._resolve_explicit_desired_delta(goal, target) is None


@pytest.mark.parametrize("role,raw", [
    ("identity_anchor", "increase"),
    ("monitoring_safeguard", "decrease"),
    ("primary_outcome", None),
    ("route_target", "unknown"),
    ("undeclared_role", "decrease"),
])
def test_invalid_role_or_direction_cannot_be_completed_by_an_unrelated_default(role, raw):
    target = declared(role, desired_delta=raw)
    goal = dict(intent="splice_modulation", desired_effect="skipping", evaluation_targets=[target])
    issues = evaluation_target_direction_issues(target)
    assert issues
    converted, = intake._evaluation_targets_to_explicit_splice_targets(goal)
    assert not converted.get("desired_delta")
    assert evaluation_target_direction_issues(goal["evaluation_targets"][0]) == issues


def test_matching_coordinates_do_not_merge_distinct_roles_or_references():
    background = declared("monitoring_safeguard")
    outcome = declared("primary_outcome", desired_delta="increase")
    other_reference = {**background, "reference_transcript_id": "TX.2"}
    goal = dict(intent="splice_modulation",
                evaluation_targets=[background, outcome, other_reference, deepcopy(background)])
    converted = intake._evaluation_targets_to_explicit_splice_targets(goal)
    assert [(t["objective_type"], t["reference_transcript_id"], t.get("desired_delta"))
            for t in converted] == [
        ("monitoring_safeguard", "TX.1", None),
        ("primary_outcome", "TX.1", "increase"),
        ("monitoring_safeguard", "TX.2", None),
    ]


def test_a_numbering_reference_does_not_become_a_transcript_lock():
    target = declared("identity_anchor", exon_numbering_reference_transcript_id="REF.1")
    goal = pipeline._overlay_request_context_on_goal(
        {"intent": "splice_modulation"}, {"evaluation_targets": [target]}, ""
    )
    normalized, = intake._normalize_explicit_splice_targets(goal, {})
    assert normalized["exon_numbering_reference_transcript_id"] == "REF.1"
    assert normalized["reference_transcript_id"] == "TX.1"
    assert not normalized.get("transcript_id")
    assert not goal.get("transcript_lock")


def test_target_and_numbering_reference_can_differ():
    target = declared("primary_outcome", desired_delta="increase", transcript_id="PRODUCT.2",
                      exon_numbering_transcript_id="REF.3")
    goal = dict(intent="splice_modulation", evaluation_targets=[target])
    goal["explicit_splice_targets"] = intake._evaluation_targets_to_explicit_splice_targets(goal)
    normalized, = intake._normalize_explicit_splice_targets(goal, {})
    assert normalized["transcript_id"] == "PRODUCT.2"
    assert normalized["reference_transcript_id"] == "TX.1"
    assert normalized["exon_numbering_transcript_id"] == "REF.3"
    assert normalized["desired_delta"] == "increase"


def test_overlay_keeps_original_conflict_for_validation_and_omits_unsupported_action():
    target = declared("monitoring_safeguard", desired_delta="increase")
    goal = pipeline._overlay_request_context_on_goal(
        {"intent": "splice_modulation"}, {"evaluation_targets": [target]}, ""
    )
    assert evaluation_target_direction_issues(goal["evaluation_targets"][0]) == ["desired_delta"]
    assert "desired_delta" not in goal["explicit_splice_targets"][0]
