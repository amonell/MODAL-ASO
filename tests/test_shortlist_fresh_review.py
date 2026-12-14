"""Keep earlier editorial opinions out of a fresh evidence check."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_paging as paging
from aso_agents import shortlist_review as review
from test_shortlist_paging import large_rows, select_evidence
from test_shortlist_review import run


def test_original_records_survive_without_a_previous_verdict_or_replacement():
    entry = {"id": 7, "path": "/x", "value": [1, False, None]}
    first = dict(
        source_molecule="a",
        sources=[{"candidate_id": "a", "path": "/x"}],
        field="tradeoff",
        problem="old critique",
        replacement="suggested change",
        source_records=[entry],
        selection_impact="uncertain",
    )
    # Keep the same page ID from two entries separate. Different values
    # at the same ID must never be collapsed by a grouping operation.
    second = dict(first, source_molecule="b", sources=[])
    later = dict(first, source_records=[dict(entry, value=[True, False, None])])
    data = [first, deepcopy(first), second, later]
    before = json.dumps(data)
    pages = paging.page_observations(data)
    assert json.dumps(pages) == json.dumps(
        [
            dict(
                source_molecule="a",
                source_records=[entry, later["source_records"][0]],
                sources=first["sources"],
            ),
            dict(source_molecule="b", source_records=[entry], sources=[]),
        ]
    )
    assert before == json.dumps(data)
    assert paging.page_observations([]) == []


@pytest.mark.parametrize("extended", [False, True])
def test_only_the_editor_gets_the_current_page_findings(tmp_path, monkeypatch, extended):
    rows = large_rows(1)
    if extended:
        # Keep a genuine multi-page review as well as the now joinable example.
        rows[0]["long_text_evidence"] *= 5
    rows[0]["late_note"] = {"recorded_value": -0.99, "condition": "second observation"}
    checks, edits, pages = [], [], []
    first = "Every record agrees."
    second = "One record reports an opposing result."
    final = "The second observation disagrees with the first."
    critique = "The earlier description overlooked the second observation."

    def reply(kind, payload, schema):
        answer, metadata = select_evidence(kind, payload, schema)
        if kind == "explain":
            answer["recommendations"][0]["why_chosen"] = first
        if kind == "evidence_audit":
            pages.append((payload["draft"]["why_chosen"], payload["page"]))
            record = next((r for r in payload["records"] if "late_note" in str(r)), None)
            if record and payload["draft"]["why_chosen"] == first:
                answer["issues"] = [
                    dict(field="why_chosen", record_ids=[record["id"]], problem=critique)
                ]
        if kind == "audit":
            checks.append(deepcopy(payload))
            if payload["draft"]["recommendations"][0]["why_chosen"] == second:
                key = payload["selected_ids"][0]
                answer["issues"] = [dict(candidate_id=key, problem="Identify which record differs.")]
                for detail in answer["field_reviews"]:
                    if detail["candidate_id"] == key and detail["field"] == "why_chosen":
                        detail["supported"] = False
        if kind == "repair":
            edits.append(deepcopy(payload))
            row = answer["recommendations"][0]
            row["why_chosen"] = second if len(edits) == 1 else final
            if len(edits) == 1:
                row["evidence_paths"].append("/contexts/0/late_note/recorded_value")
        return answer, metadata

    monkeypatch.setattr(review, "_model_call", reply)
    _, _, receipt = run(rows, tmp_path, {"candidate_limit": 1})
    assert receipt["status"] == "completed", receipt
    assert len(checks) == 3 and len(edits) == 2
    assert edits[0]["source_page_findings"][0]["problem"] == critique
    evidence = edits[0]["source_page_findings"][0]["source_records"]
    assert "additional_page_evidence" not in checks[0]
    for message in (checks[1], edits[1], checks[2]):
        assert "source_page_findings" not in message
        assert critique not in json.dumps(message)
        assert message["additional_page_evidence"][0]["source_records"] == evidence
    assert "-0.99" in json.dumps(checks[1]["cited_measurements"])
    assert edits[1]["review_corrections"][0]["problem"] == "Identify which record differs."
    passes = [sorted(i for t, i in pages if t == text) for text in (first, second, final)]
    assert passes[0] == passes[1] == passes[2]
    if extended:
        assert len(passes[0]) > 1
    else:
        assert passes[0] == [1]
        assert next(iter(receipt["source_evidence_reviews"].values()))["source_pages_before_join"] == 2
    assert next(iter(receipt["recommendations"].values()))["why_chosen"] == final
