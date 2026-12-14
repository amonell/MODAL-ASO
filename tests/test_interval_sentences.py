"""Keep the exact measurement and citations when an author supplies the verb."""
from copy import deepcopy
import pytest

from aso_agents import shortlist_facts as facts, shortlist_review as review
from test_shortlist_coordinate_labels import placement
from test_shortlist_interval_phrases import candidate, setup_interval, intervals


def example():
    catalog, (key,), geometry = setup_interval(placement())
    phrases = facts.verified_phrases(catalog, [key], geometry)
    (token, record), = intervals(phrases).items()
    assert record["text"].startswith("covers ")
    return candidate(key, token), phrases, token, record["text"][7:], geometry


@pytest.mark.parametrize("start,verb", [
    ("The candidate binds at ", ""), ("Binds at ", ""), ("Binds the target strand at ", ""),
    ("It spans ", ""), ("At ", ""), ("It covers ", ""),
    ("Adds a second interval ", "at "), ("It samples the proximal window ", "at "),
    ("Binds in the first window ", "at "), ("It includes an internal region ", "at "),
    ("", "Covers "), (" It ", "covers "), ("The interval ", "covers "),
    ("The window ", "covers "), ("The region it targets ", "covers "),
    ("Binds the target and ", "covers "), ("It ", "covers "),
])
def test_interval_position_in_a_sentence_preserves_sources(start, verb):
    row, phrases, token, span, _ = example()
    before = deepcopy(phrases)
    row["why_chosen"] = start + token + "."
    assert not facts.render_phrases(row, phrases)
    assert row["why_chosen"] == start + verb + span + "."
    assert row["evidence_paths"] == [ref["path"] for ref in before[token]["sources"]]
    assert not row["comparison_evidence"] and before == phrases


def test_keep_unrelated_phrases_and_bad_handles_untouched():
    row, phrases, token, span, _ = example()
    entry = phrases[token]
    row["why_chosen"] = "At " + token + "."
    original = deepcopy(row)
    entry["candidate_id"] = "different"
    assert facts.render_phrases(row, phrases) and original == row
    entry["candidate_id"] = row["candidate_id"]
    entry["text"] = "covers bases 3–7 of the target in RNA order"
    assert not facts.render_phrases(row, phrases)
    assert row["why_chosen"] == "At " + entry["text"] + "."


@pytest.mark.parametrize("length", [449, 450, 451, 470])
def test_length_checks_count_the_actual_rendering_of_each_occurrence(length):
    row, phrases, token, span, _ = example()
    text = "Binds at " + token + ". It " + token[1:-1] + "."
    expanded = "Binds at " + span + ". It covers " + span + "."
    end = "x" * (length - len(expanded))
    row["why_chosen"] = text + end
    before = deepcopy(row)
    note = facts.phrase_space({"verified_phrases": phrases, "previous_response": {"recommendations": [row]}})
    issues = facts.render_phrases(row, phrases)
    if length > 450:
        assert row == before and f"expands to {length} characters" in issues[0]
        problem, = note["over_limit"]
        assert problem["expanded_characters"] == length
        assert problem["shorten_by"] == length - 450
        assert problem["remaining_for_other_text"] == 450 - 2 * len(span) - len("covers ")
    else:
        assert not issues and row["why_chosen"] == expanded + end
        assert "over_limit" not in note


@pytest.mark.parametrize("kind", ["explain", "repair"])
def test_writing_guide_explains_the_verb(kind):
    _, phrases, _, _, geometry = example()
    message = review._request_instructions(kind, {"binding_geometry": geometry, "verified_phrases": phrases})
    assert "starts with “covers”" in message
