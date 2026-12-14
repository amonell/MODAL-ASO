"""A recorded zero, missing data and an effect in the other direction are distinct."""

from copy import deepcopy

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.report_explainer import _render_route_goal_table, _route_goal_rows
from aso_agents.route_measurements import directional_evidence, measured_fields, review_note


def option(**changes):
    entry = dict(site="acceptor", position=200, decision_direction="increase", source_delta_direction="context",
                 delta_per_isoform={"first": "decrease", "second": "increase"},
                 exon_indices={"first": 7, "second": 7}, covers_all_isoforms=True,
                 observed_support=5, candidate_count_assessed=10,
                 observed_directional_support=1, observed_opposite_support=3,
                 observed_max_abs_delta=.8, observed_mean_effect=-.1,
                 observed_directional_max_delta=.1, observed_opposite_max_delta=.8)
    entry.update(changes)
    return entry


def add_options(entry):
    goal = {"desired_effect": "inclusion", "exon_label": 7, "splice_isoform_objectives": [
        {"isoform_label": "first", "desired_abundance": "decrease"},
        {"isoform_label": "second", "desired_abundance": "increase"}]}
    args = dict(structured_goal=goal, routing_entries=[entry], runtime=pipeline._goal_runtime_module())
    return (pipeline._aligned_contextual_rescue_ranked_routes(**args),
            pipeline._omitted_objective_route_entries(**args, seen_keys=set(), excluded_routes=[]))


@pytest.mark.parametrize("changes", [
    {"observed_directional_support": 0, "observed_directional_max_delta": 0},
    {"observed_directional_support": 0}, {"observed_directional_max_delta": 0},
    {"observed_directional_support": None}, {"observed_directional_max_delta": None},
    {"observed_directional_support": 1.5}, {"observed_directional_support": True},
    {"observed_directional_support": 6}, {"observed_directional_max_delta": "NaN"},
    {"observed_directional_max_delta": -1}, {"observed_directional_max_delta": float("inf")},
    {"observed_support": "0"}, {"measurement_count": 0}, {"measurement_count": 4},
    {"observed_support": False}, {"measurement_count": "unknown"},
    {"candidate_count_assessed": 4}, {"observed_directional_support": 3, "observed_opposite_support": 3},
])
def test_no_directional_addition_from_unsigned_or_opposite_effect(changes):
    entry = option(**changes)
    saved = deepcopy(entry)
    assert directional_evidence(entry) is None
    assert add_options(entry) == ([], [])
    assert entry == saved


def test_real_positive_measurement_uses_the_right_count_and_magnitude():
    entry = option()
    assert directional_evidence(entry) == (.1, 1)
    contextual, omitted = add_options(entry)
    assert contextual and omitted
    assert "One prediction" in contextual[0]["rationale"]
    assert "maximum 0.1" in contextual[0]["rationale"]
    assert "strong" not in contextual[0]["rationale"]
    assert "1 of 5" in review_note(entry)
    entry.pop("observed_support")
    assert directional_evidence(entry) == (.1, 1)
    assert "unavailable" in review_note(entry)


def previews(entry):
    import run_goal_intake as intake
    return [entry, pipeline._compact_route_goal_for_report(entry),
            intake._compact_route_goal_for_html(entry),
            intake._compact_route_goal_for_html(pipeline._compact_route_goal_for_report(entry))]


@pytest.mark.parametrize("total", [0, "0", "0.0"])
@pytest.mark.parametrize("name", ["measurement_count", "observed_support"])
def test_missing_site_predictions_remove_zero_placeholders_in_every_copy(name, total):
    entry = option(observed_support=None, rank=1, count=3,
                   observed_directional_max_delta=0, observed_opposite_max_delta=0)
    entry[name] = total
    for goal in previews(entry):
        metrics = measured_fields(goal)
        assert metrics["measurement_count"] == 0 and metrics["candidate_count_assessed"] == 10
        assert all(k not in metrics for k in ("observed_max_abs_delta", "observed_directional_max_delta",
                                             "observed_opposite_max_delta", "observed_mean_effect"))
        rows = _route_goal_rows({"goals": [goal]}, None)
        text = "\n".join(_render_route_goal_table(rows))
        assert "No recorded prediction" in text and "0/10 | NA | NA" in text and "0.0000" not in text
    payload = pipeline._serialize_routing_candidate_for_llm(entry, runtime=pipeline._goal_runtime_module())
    assert payload["measurement_count"] == 0 and "observed_directional_max_delta" not in payload


def test_a_measured_zero_and_opposite_change_survive_both_report_formats():
    entry = option(rank=1, count=3, observed_directional_support=0, observed_directional_max_delta=0)
    assert add_options(entry) == ([], [])
    for goal in previews(entry):
        assert goal["observed_directional_support"] == 0 and goal["observed_opposite_support"] == 3
        rows = _route_goal_rows({"goals": [goal]}, None)
        assert "5/10 | 0.0000 | 0.8000" in _render_route_goal_table(rows)[-1]
    assert "0 of 5" in review_note(entry)


def test_inconsistent_saved_counts_cannot_become_measurements_after_compacting():
    for goal in previews(option(measurement_count="0", rank=1)):
        row, = _route_goal_rows({"goals": [goal]}, None)
        assert row["measurement_count"] is None and row["directional_delta"] is None
        assert "conflicting" in row["measurement_notice"] and "conflicting" in review_note(goal)


def test_absent_counts_cannot_turn_zero_placeholders_into_predicted_values():
    entry = dict(rank=1, observed_directional_max_delta=0, observed_opposite_max_delta=0)
    for goal in previews(entry):
        row, = _route_goal_rows({"goals": [goal]}, None)
        assert row["directional_delta"] is row["opposite_delta"] is None


def test_named_site_remains_visible_for_review_without_invented_effects():
    entry = option(measurement_count=0, observed_support=0, explicit_objective_fallback=True)
    args = dict(routing_entries=[entry], runtime=pipeline._goal_runtime_module())
    goal = {"routing_job": {"targeting_policy": "explicit_user_region"}}
    fixed = pipeline._explicit_user_requested_rescue_ranked_routes(structured_goal=goal, excluded_routes=[], **args)
    fallback = pipeline._explicit_objective_fallback_rescue_ranked_routes(**args)
    for result in (fixed, fallback):
        row, = result
        assert row["confidence"] == "low"
        assert "No recorded prediction" in row["rationale"]
        assert "flat" not in row["rationale"] and "0/0" not in row["rationale"]


def test_html_summary_shows_both_directions_and_a_distinct_empty_state():
    from aso_agents.report_approaches import approach_html, project_approaches

    first = option(rank=1, count=3, observed_directional_support=0, observed_directional_max_delta=0)
    second = option(rank=2, count=0, observed_support=0)
    summary = project_approaches({}, [], {"goals": [first, second]})
    html = approach_html({"kind": "design", "contexts": [], "approach_rankings": summary})
    assert "5 of 10 input rows" in html
    assert "0 supported the planned change" in html
    assert "0 in the planned direction and 0.8 in the opposite direction" in html
    assert "No recorded prediction" in html


def test_true_zero_and_very_small_prediction_are_separately_readable():
    goal = option(rank=1, observed_directional_max_delta=.000002, observed_opposite_support=0,
                  observed_opposite_max_delta=0)
    rows = _route_goal_rows({"goals": [goal]}, None)
    assert "2e-06 | 0.0000" in _render_route_goal_table(rows)[-1]
