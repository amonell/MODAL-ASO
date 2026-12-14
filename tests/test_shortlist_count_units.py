"""Location counts and annotations must stay attached to their own rows."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_facts as facts, shortlist_paging as pages, shortlist_review as review
from aso_agents.reporting_contracts import report_field_definitions
from test_shortlist_review import model, pool, run

ROOT = "/contexts/0/"
SCREEN = ROOT + "candidate_assessment/off_target/"
IDS = ROOT + "source_annotations/Off_target_gene_ids_by_mismatch/"


def record(**updates):
    values = {
        SCREEN + "unit": "loci",
        SCREEN + "status": "complete_within_declared_scope",
        SCREEN + "search_status": "complete",
        SCREEN + "mismatch_budget": 2,
        SCREEN + "counts_by_mismatch": [1, 4.0, 3, None],
        IDS + "0mm": ["a", "b", "a"],
        IDS + "1mm": ["d"],
        IDS + "2mm": ["a", "b", "c"],
        IDS + "3mm": ["z"],
    }
    values.update(updates)
    return {"id": "first", "row_indices": [42], "facts": values}


def test_counts_distinguish_ids_from_locations_in_both_directions():
    entry = record()
    saved = deepcopy(entry)
    guide = facts.match_count_context([entry])
    assert guide == {
        "match_count_context": {
            "first": [
                dict(context=0, mismatches=0, reported_loci=1, distinct_listed_gene_ids=2),
                dict(context=0, mismatches=1, reported_loci=4, distinct_listed_gene_ids=1),
            ]
        }
    }
    assert entry == saved
    assert facts.match_count_context([]) == {}
    for role in ("audit", "repair", "explain", "evidence_audit"):
        cue = review._request_instructions(role, guide)
        assert "distinct_listed_gene_ids" in cue and "reported_loci" in cue
        assert "distinct_listed_gene_ids" not in review._request_instructions(role, {})
    assert "distinct_listed_gene_ids" not in review._request_instructions("rank", guide)
    assert "gene labels" in report_field_definitions()["Off-target counts"]


@pytest.mark.parametrize(
    "change",
    [
        {SCREEN + "unit": "genes"},
        {SCREEN + "status": "incomplete"},
        {SCREEN + "search_status": "capped"},
        {SCREEN + "incomplete_reasons": ["failed"]},
        {SCREEN + "mismatch_budget": True},
        {SCREEN + "mismatch_budget": -1},
        {SCREEN + "mismatch_budget": 7},
        {SCREEN + "counts_by_mismatch": [0, None, None]},
        {SCREEN + "counts_by_mismatch": [True, False]},
        {SCREEN + "counts_by_mismatch": [1.1, -1, None]},
        {SCREEN + "counts_by_mismatch": "1,2,3"},
    ],
)
def test_no_context_from_unusable_counts(change):
    assert not facts.match_count_context([record(**change)])


@pytest.mark.parametrize(
    "value", ["a,b", ["na", "a"], [False, "b"], [["a"], "b"], [None, "b"], [], ["", "b"], ["a", "a"]]
)
def test_no_guess_from_placeholder_or_non_array(value):
    entry = record(
        **{IDS + "0mm": value, SCREEN + "mismatch_budget": 0, SCREEN + "counts_by_mismatch": [1]}
    )
    assert not facts.match_count_context([entry])


def test_different_rows_and_owners_cannot_supply_missing_fields():
    entry = record()
    f = entry["facts"]
    for key in list(f):
        if key.startswith(IDS):
            f[key.replace(ROOT, "/contexts/1/")] = f.pop(key)
    entry["row_indices"] = [42, 51]
    other = dict(record(), id="second")
    assert facts.match_count_context([entry, other]) == facts.match_count_context([other])
    for k, v in record()["facts"].items():
        if k.startswith(SCREEN):
            f[k.replace(ROOT, "/contexts/1/")] = v
    both = facts.match_count_context([entry, other])["match_count_context"]
    assert both["first"] == [dict(v, context=1) for v in both["second"]]


def test_incomplete_or_unequal_bins_are_never_inferred_from_the_list():
    values = {
        SCREEN + "counts_by_mismatch": [None, 2, 3.0, 1],
        IDS + "0mm": ["a", "b"],
        IDS + "1mm": ["a", " a "],
        IDS + "2mm": ["x", "y"],
        IDS + "3mm": ["a", "b"],
    }
    entry = record(**values)
    assert facts.match_count_context([entry])["match_count_context"]["first"] == [
        dict(context=0, mismatches=1, reported_loci=2, distinct_listed_gene_ids=1),
        dict(context=0, mismatches=2, reported_loci=3, distinct_listed_gene_ids=2),
    ]


def test_count_guide_only_supplements_full_page_review():
    entry = record()
    draft = dict(
        summary="Same summary.",
        size_reason="Requested.",
        recommendations=[dict(candidate_id="first", tradeoff="Details.")],
    )
    requests = list(pages.source_audit_requests(entry, {}, draft))
    assert requests and all("match_count_context" in r for r in requests)
    for request in requests:
        assert request["record_count"] == len(request["records"])
        assert (
            request["match_count_context"] == facts.match_count_context([entry])["match_count_context"]
        )
        assert not any("match_count_context" in record for record in request["records"])


def test_report_context_does_not_change_ranking_or_require_extra_reviews(monkeypatch, tmp_path):
    rows = pool(1)
    rows[0]["source_annotations"] = {"Off_target_gene_ids_by_mismatch": {"0mm": ["a", "b", "c"]}}
    rows[0]["candidate_assessment"]["off_target"].update(
        status="complete_within_declared_scope",
        search_status="complete",
        unit="loci",
        counts_by_mismatch=[1, 0, None, None],
        mismatch_budget=1,
    )
    saved = deepcopy(rows)
    calls = []

    def capture(role, payload, schema):
        calls.append((role, deepcopy(payload)))
        return model(role, payload, schema)

    monkeypatch.setattr(review, "_model_call", capture)
    selected, _, result = run(rows, tmp_path, {"candidate_limit": 1})
    assert result["status"] == "completed" and len(selected) == 1
    assert [role for role, p in calls if p.get("match_count_context")] == ["explain", "audit"]
    expected = [dict(context=0, mismatches=0, reported_loci=1, distinct_listed_gene_ids=3)]
    for role, p in calls:
        if role in ("audit", "explain"):
            assert p["match_count_context"] == {p["selected_ids"][0]: expected}
    assert selected[0]["candidate_assessment"] == saved[0]["candidate_assessment"]
