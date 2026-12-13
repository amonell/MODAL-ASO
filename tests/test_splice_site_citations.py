"""A planner's labels must remain distinct from checked measurements in shortlist prose."""
from copy import deepcopy

import pytest

from aso_agents.shortlist_facts import audit_reference_errors, resolve_citations
from aso_agents.splice_reference_scope import scoped_splice_evidence


@pytest.mark.parametrize("root", [
    "/contexts/0",
    "/contexts/2/source_annotations/primary_targets/1",
    "/contexts/1/candidate_assessment/splice_safeguards/reports/3",
])
@pytest.mark.parametrize("field", [
    "present_in", "present_in/0", "absent_in", "uniqueness", "covers_all_isoforms",
])
def test_unverified_labels_cannot_be_cited_as_checked_evidence(root, field):
    planned = root + "/selected_transcript_context/"
    observed = root + "/reference_scope/present_in"
    pointer = planned + field
    catalog = {"x": {"facts": {planned + "reference_verified": False,
                                 planned + "present_in": ["one"], planned + "absent_in": ["two"],
                                 planned + "uniqueness": "unique", planned + "covers_all_isoforms": False,
                                 observed: ["one", "two"]}}}
    item = {"candidate_id": "x", "evidence_paths": [observed, "f_3"], "comparison_evidence": []}
    original = deepcopy(item)
    errors = resolve_citations(item, catalog, lambda key: pointer if key == "f_3" else key, {pointer: "f_3"})
    assert len(errors) == 1 and "evidence_paths/1" in errors[0]
    assert "planner" in errors[0] and "splice site" in errors[0]
    assert item == original


def test_reviewed_edits_and_comparisons_check_the_referenced_owner():
    prefix = "/contexts/0/selected_transcript_context/"
    planned = prefix + "absent_in"
    other = {"candidate_id": "b", "path": planned}
    catalog = {key: {"facts": {prefix + "reference_verified": verified, planned: ["other"]}}
               for key, verified in (("a", True), ("b", False))}
    item = {"candidate_id": "a", "evidence_paths": [planned], "comparison_evidence": [other]}
    errors = resolve_citations(item, catalog, str, {})
    assert len(errors) == 1 and "comparison_evidence/0" in errors[0]
    findings = audit_reference_errors([{"sources": [other]}], catalog, str, {})
    assert len(findings) == 1 and "review_corrections/0/sources/0" in findings[0]


def test_measured_zero_checked_scope_and_explicit_uncertainty_remain_citable():
    prefix = "/contexts/0/"
    facts = {prefix + "selected_transcript_context/reference_verified": False,
             prefix + "reference_scope/present_in": ["one"],
             prefix + "reference_scope/absent_in": ["two"],
             prefix + "measured/count": 0, prefix + "other/present_in": ["three"]}
    item = {"candidate_id": "a", "evidence_paths": list(facts), "comparison_evidence": []}
    assert not resolve_citations(item, {"a": {"facts": facts}}, str, {})
    assert item["evidence_paths"] == list(facts)


def test_saved_reference_description_says_what_was_checked():
    evidence = scoped_splice_evidence({"present_in": ["first"], "absent_in": ["second"]}, {}, {})
    scope = evidence["reference_scope"]
    assert scope["membership_unit"] == "annotated_splice_site"
    assert "splice site" in scope["description"] and "binding interval" in scope["description"]
    assert "mature RNA" in scope["description"]
    assert "unverified" in evidence["selected_transcript_context"]["interpretation"]
    assert scope["status"] == "specificity_unresolved"
    assert not scope["present_in"] and not scope["absent_in"]
