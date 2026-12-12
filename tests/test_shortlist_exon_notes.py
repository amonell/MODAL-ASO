"""Display the physical assignment before the recommendation, without renaming it."""
from copy import deepcopy

import pytest

from aso_agents.report_assessment import render_shortlist_markdown
from aso_agents.report_exon_names import shortlist_exon_notes
from aso_agents.report_recommendations import recommendations_html
from test_curated_exon_nomenclature import fixture
from test_report_clarity import record


def goal_with_confirmation(negative=False):
    _, entry = fixture(negative=negative)
    transcript = entry["metadata"]["versioned_id"]
    rule = {"status": "resolved", "selected_transcript_id": transcript,
            "numbering_instruction": {"quote": "Use its exon numbering", "exons": [2], "transcript": transcript,
                                      "ordinal_confirmation": {"ordinal": 3, "quote": "Use ordinal 3"}}}
    feature = {"exon_label": 2, "exon_index": 3, "transcript_id": transcript}
    return {"design_programs": [feature], "evaluation_targets": [deepcopy(feature)],
            "isoform_transcripts": {"selected": entry}, "transcript_rule_resolution": rule}


@pytest.mark.parametrize("negative", [False, True])
def test_confirmed_number_and_version_appear_before_the_summary_once(negative):
    goal = goal_with_confirmation(negative)
    saved = deepcopy(goal)
    entry = goal["isoform_transcripts"]["selected"]
    exon = entry["exons_tx"][2]
    note, = shortlist_exon_notes(goal)
    assert "Requested exon 2 corresponds to confirmed ordinal 3" in note
    assert entry["metadata"]["versioned_id"] in note
    assert f"chr3:{exon['start']}–{exon['end']}, 1-based inclusive" in note
    assert "Use ordinal 3" not in note
    review = {"status": "completed", "summary": "Exon 2 summary"}
    panel = {"review": review, "records": [record()]}
    md = render_shortlist_markdown(panel, 3, goal=goal)
    rich = recommendations_html({"id": "test", "records": [{"id": "m1", "aso": "A", "chemistry": {"label": "example"},
                                  "panel_rank": 1}], "recommendation_review": review, "shortlist_exon_notes": [note]})
    for text in (md, rich):
        assert text.count(note) == 1 and text.index(note) < text.index(review["summary"])
    assert goal == saved


def test_unresolved_feature_and_wrong_reference_do_not_produce_numbering_claims():
    goal = goal_with_confirmation()
    for category in ("design_programs", "evaluation_targets"):
        goal[category][0]["transcript_id"] = "ENST00000000049.3"
    assert shortlist_exon_notes(goal) == []
    assert shortlist_exon_notes({}) == []
    assert shortlist_exon_notes(None) == []


def test_explicit_index_alone_is_not_called_a_user_confirmation():
    goal = goal_with_confirmation()
    del goal["transcript_rule_resolution"]
    note, = shortlist_exon_notes(goal)
    assert "transcript ordinal 3" in note and "confirmed" not in note


def test_html_content_is_escaped_and_disclosure_stays_out_of_empty_panels():
    data = {"id":"test", "shortlist_exon_notes":["<unsafe>"], "records":[],
            "recommendation_review":{"status":"completed"}}
    assert "unsafe" not in recommendations_html(data)
    data["records"] = [{"id":"m1","aso":"A", "chemistry":{"label":"example"}, "panel_rank":1}]
    html = recommendations_html(data)
    assert "&lt;unsafe&gt;" in html and "<unsafe>" not in html
