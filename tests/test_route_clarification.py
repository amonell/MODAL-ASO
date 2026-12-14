"""A missing match and conflicting mappings need different questions."""
from copy import deepcopy

import pytest

from aso_agents import pipeline_tools as pipeline


@pytest.mark.parametrize(("scope", "directions", "issue"), [
    ([], {"increase"}, "no_matching_entry"),
    ([], {"increase", "decrease"}, "conflicting_directions"),
    ([{"site": "donor"}], {"increase"}, "no_matching_site_type"),
])
def test_failed_mapping_keeps_the_block_and_records_where_the_match_was_lost(monkeypatch, scope, directions, issue):
    plan = {"program_id": "plan-one", "label": "First proposal", "site_kind": "acceptor"}
    monkeypatch.setattr(pipeline, "_collect_exploratory_splice_site_entries", lambda g: ([{}, {}], "provided"))
    monkeypatch.setattr(pipeline, "_scope_exploratory_sites_to_program", lambda **kw: deepcopy(scope))
    monkeypatch.setattr(pipeline, "_program_isoform_identity_aliases", lambda g, p: {"one"})
    monkeypatch.setattr(pipeline, "_program_isoform_abundance_directions", lambda g, p: directions)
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
