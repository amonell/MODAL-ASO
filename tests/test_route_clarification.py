"""A missing match and conflicting mappings need different questions."""
from copy import deepcopy

import pytest

from aso_agents import pipeline_tools as pipeline

from aso_agents.pipeline import exploratory as pipeline_exploratory


@pytest.mark.parametrize(("scope", "directions", "issue"), [
    ([], {"increase"}, "no_matching_entry"),
    ([], {"increase", "decrease"}, "conflicting_directions"),
    ([{"site": "donor"}], {"increase"}, "no_matching_site_type"),
])
def test_failed_mapping_keeps_the_block_and_records_where_the_match_was_lost(monkeypatch, scope, directions, issue):
    plan = {"program_id": "plan-one", "label": "First proposal", "site_kind": "acceptor"}
    monkeypatch.setattr(pipeline_exploratory, "_collect_exploratory_splice_site_entries", lambda g: ([{}, {}], "provided"))
    monkeypatch.setattr(pipeline_exploratory, "_scope_exploratory_sites_to_program", lambda **kw: deepcopy(scope))
    monkeypatch.setattr(pipeline_exploratory, "_program_isoform_identity_aliases", lambda g, p: {"one"})
    monkeypatch.setattr(pipeline_exploratory, "_program_isoform_abundance_directions", lambda g, p: directions)
    entries, record = pipeline._derive_exploratory_steric_programs(structured_goal={}, base_program=plan)
    assert entries == []
    assert record["status"] == "unresolved_named_route_scope"
    assert record["mapping_issue"] == issue
    assert record["sites_considered"] == 2
    assert record["matches_before_site_type"] == len(scope)
    assert record["label"] == "First proposal"


@pytest.mark.parametrize(("issue", "clue"), [
    ("no_matching_entry", "We checked 2 sites. None matched"),
    ("no_matching_site_type", "site type"),
    ("conflicting_directions", "both an increase and a decrease"),
])
def test_ask_for_the_missing_link_in_the_proposal_only(issue, clue):
    from aso_agents.route_clarification import describe_mapping_problem

    problems = [{"program_id": "opaque", "label": "First proposal", "mapping_issue": issue,
                 "site_kind": "donor", "matches_before_site_type": 1, "sites_considered": 2}]
    original = deepcopy(problems)
    message = describe_mapping_problem(problems, [])
    question, = message["questions"]
    assert "First proposal" in question and "opaque" not in question
    assert clue in question
    assert "opposite" not in message["why_this_matters"]
    assert "each named" not in question and "user requested" not in question
    assert problems == original


def test_actual_conflicts_name_both_proposals_and_keep_separate_missing_evidence():
    from aso_agents.route_clarification import describe_mapping_problem

    pair = {"left_label": "Alpha", "right_label": "Beta"}
    blocked = describe_mapping_problem([], [pair])
    question, = blocked["questions"]
    assert all(x in question for x in ("Alpha", "Beta", "same site"))
    assert "opposite" in blocked["why_this_matters"]
    both = describe_mapping_problem([{"program_id": "Gamma"}], [pair])
    assert len(both["questions"]) == 2
    assert "Gamma" in both["questions"][0] and question == both["questions"][1]


def test_empty_labels_and_repeated_alternatives_preserve_distinct_questions():
    from aso_agents.route_clarification import describe_mapping_problem

    message = describe_mapping_problem([{"label": "One", "program_id": "left"},
                                        {"label": "One", "program_id": "right"}, {}], [])
    questions = message["questions"]
    assert len(set(questions)) == 3
    assert "left" in questions[0] and "right" in questions[1]
    assert "None" not in questions[-1]


@pytest.mark.parametrize("direction", ["increase", "decrease"])
def test_context_only_is_explained_without_authorizing_the_proposal(monkeypatch, direction):
    from aso_agents.route_clarification import describe_mapping_problem

    program = {"program_id": "first", "label": "First plan", "desired_delta": direction}
    sites = [{"delta_per_isoform": {"Ref.2": "context", "unrelated": "increase"}},
             {"delta_per_isoform": {"ref.2": " Context "}}]
    original = deepcopy(sites)
    monkeypatch.setattr(pipeline_exploratory, "_collect_exploratory_splice_site_entries", lambda g: (sites, "provided"))
    monkeypatch.setattr(pipeline_exploratory, "_program_isoform_identity_aliases", lambda g, p: {"ref.2"})
    monkeypatch.setattr(pipeline_exploratory, "_program_isoform_abundance_directions", lambda g, p: {direction})
    entries, record = pipeline._derive_exploratory_steric_programs(structured_goal={}, base_program=program)
    assert not entries and record["status"] == "unresolved_named_route_scope"
    assert record["matches_before_site_type"] == 0 and record["context_only_sites"] == 2
    message = describe_mapping_problem([record], [])
    question, = message["questions"]
    assert all(word in question for word in ("First plan", "Ref.2", "2 sites", "reference only"))
    assert "None matched" not in question and "unrelated" not in question
    assert "reference only" in message["reason"]
    assert sites == original


@pytest.mark.parametrize("records", [
    [], [{}], [{"delta_per_isoform": []}],
    [{"delta_per_isoform": {"other": "context"}}],
    [{"delta_per_isoform": {"r": "context"}}, {"delta_per_isoform": {"r": "decrease"}}],
    [{"delta_per_isoform": {"r": "context", "alias": "increase"}}],
    [{"delta_per_isoform": {"r": "context", "alias": ""}}],
    [{"delta_per_isoform": {"r": "context"}}, {"delta_per_isoform": {"r": None}}],
])
def test_context_reason_requires_explicit_unambiguous_role(records):
    from aso_agents.route_clarification import context_only_scope

    assert context_only_scope(records, {"r", "alias"}) == {}


def test_context_reason_limits_claim_to_the_named_sites_and_handles_mixed_errors():
    from aso_agents.route_clarification import context_only_scope, describe_mapping_problem

    details = context_only_scope([{"delta_per_isoform": {"R": "context"}}, {}], {"r"})
    assert details["context_only_sites"] == 1
    record = {"mapping_issue": "no_matching_entry", "sites_considered": 2, "label": "First", **details}
    unrelated = {"label": "Second", "mapping_issue": "no_matching_entry", "sites_considered": 3}
    message = describe_mapping_problem([record, unrelated], [])
    first, second = message["questions"]
    assert "1 of 2 sites" in first and "reference only" in first
    assert "None matched" in second and "reference only" not in second
    assert "reference only" in message["reason"] and "could not verify" in message["reason"]
    for issue in ("no_matching_site_type", "conflicting_directions"):
        alternative = describe_mapping_problem([{**record, "mapping_issue": issue}], [])
        assert "reference only" not in alternative["questions"][0]


def test_single_site_and_legacy_records_do_not_imply_extra_evidence():
    from aso_agents.route_clarification import context_only_scope, describe_mapping_problem

    details = context_only_scope([{"delta_per_isoform": {"R": "context", "R2": "context"}}], {"r", "r2"})
    assert details == {"context_only_sites": 1}
    blocked = {"mapping_issue": "no_matching_entry", "sites_considered": 1, **details}
    question, = describe_mapping_problem([blocked], [])["questions"]
    assert "the one site" in question and "keep this site for reference" in question
    for count in (None, 0, True, 2, "1"):
        message = describe_mapping_problem([{**blocked, "context_only_sites": count}], [])
        assert "reference only" not in message["questions"][0] and "reference only" not in message["reason"]
