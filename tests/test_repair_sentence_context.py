"""A proposed correction can be too long even when it contains no phrase markers."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_facts as facts
from aso_agents import shortlist_review as review


def repair():
    tail = "The inventory was incomplete. Results for the second group remain unknown."
    return {
        "repair_mode": "evidence",
        "previous_draft": {
            "recommendations": [
                {"candidate_id": "one", "tradeoff": "The value was 1.2. " + tail},
                {"candidate_id": "two", "tradeoff": "Only part of the dataset was available."},
            ]
        },
        "review_corrections": [
            {"candidate_id": "one", "field": "tradeoff", "selection_impact": "text_only",
             "replacement": "Abc " * 110 + "was measured. " + tail},
        ],
    }


def test_length_and_shared_sentences_without_any_phrase_markers():
    payload = repair()
    before = deepcopy(payload)
    advice = facts.phrase_space(payload)
    text = payload["review_corrections"][0]["replacement"]
    assert advice["over_limit"] == [{
        "source": "review_corrections", "candidate_id": "one", "field": "tradeoff",
        "expanded_characters": len(text), "shorten_by": len(text) - 450, "remaining_for_other_text": 450,
    }]
    kept = "The inventory was incomplete. Results for the second group remain unknown."
    assert advice["shared_sentences"] == [{
        "candidate_id": "one", "field": "tradeoff", "text": kept,
        "other_characters_if_kept": 450 - len(kept) - 1,
    }]
    assert "shared_sentences" in review._request_instructions("repair", payload)
    assert payload == before


def test_include_only_whole_sentences_common_to_every_proposed_edit_and_the_original_field():
    payload = repair()
    issue = payload["review_corrections"][0]
    payload["review_corrections"].append({
        **issue, "replacement": "The value was 1.2. The inventory was incomplete. The interpretation changed.",
    })
    # Another member's suggested wording must not affect this comparison.
    payload["review_corrections"].append({**issue, "candidate_id": "two", "replacement": "The value was 1.2."})
    kept, = facts.phrase_space(payload)["shared_sentences"]
    assert kept["candidate_id"] == "one"
    assert kept["text"] == "The inventory was incomplete."
    assert kept["other_characters_if_kept"] == 450 - len(kept["text"]) - 1


@pytest.mark.parametrize("other", [
    {"selection_impact": "uncertain"}, {"selection_impact": "reconsider"},
    {"replacement": None}, {"replacement": "Nothing overlaps."},
    {"replacement": "The inventory was incomplete. [[F99]]"},
])
def test_no_shared_advice_when_a_proposal_is_unresolved_or_disagrees(other):
    payload = repair()
    payload["review_corrections"].append({**payload["review_corrections"][0], **other})
    advice = facts.phrase_space(payload)
    assert "over_limit" in advice and "shared_sentences" not in advice


def test_never_change_ordinary_unflagged_or_malformed_inputs():
    payload = repair()
    payload["review_corrections"][0]["replacement"] = "y" * 450
    assert facts.phrase_space(payload) == {}
    payload["review_corrections"][0].update(replacement="y" * 451, candidate_id=[])
    assert facts.phrase_space(payload) == {}
    assert facts.phrase_space({"review_corrections": [{}]}) == {}


def test_source_page_reviewer_sees_the_limits_used_when_applying_edits():
    instructions = review._request_instructions("evidence_audit", {})
    assert "450 characters" in instructions and "500 characters" in instructions
    assert "900 characters" in instructions and "limitations" in instructions
