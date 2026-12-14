"""Retain local gene annotations alongside cited exact matches."""
from copy import deepcopy
import pytest

from aso_agents.shortlist_evidence import citation
from aso_agents import shortlist_facts as facts
from aso_agents.shortlist_facts import resolve_citations

ROOT = "/contexts/0/"
SCREEN = ROOT + "candidate_assessment/off_target/"
BINS = SCREEN + "counts_by_mismatch"
GENES = ROOT + "source_annotations/Off_target_0mm_genes"
ARRAY = ROOT + "source_annotations/Off_target_genes_by_mismatch/0mm"


def entry(key, name, index):
    return {
        "id": key,
        "identity": [key],
        "row_indices": [index],
        "facts": {
            BINS: [1.0, 3.0, None],
            SCREEN + "status": "complete_within_declared_scope",
            SCREEN + "search_status": "complete",
            SCREEN + "unit": "loci",
            GENES: name,
            ARRAY: [name],
        },
    }


def resolve(current, paths):
    item = {"candidate_id": current["id"], "evidence_paths": paths, "comparison_evidence": []}
    assert not resolve_citations(item, {current["id"]: current}, lambda x: x, {})
    return item["evidence_paths"]


@pytest.mark.parametrize("path", [BINS, BINS + "/0"])
def test_exact_gene_source_comes_from_each_counted_row(path):
    for current, expected in [(entry("one", "X1", 14), "X1"), (entry("two", "Y2", 37), "Y2")]:
        original = deepcopy(current)
        result = resolve(current, [path])
        assert result == [path, GENES]
        assert resolve(current, result) == result
        ref = citation(current, result[-1])
        assert ref["candidate_id"] == current["id"] and ref["value"] == expected
        assert (
            ref["source_pointer"]
            == f"/rows/{current['row_indices'][0]}/source_annotations/Off_target_0mm_genes"
        )
        assert current == original


def test_use_saved_array_without_fabricating_a_scalar_or_a_gene_count():
    current = entry("one", "X1", 11)
    del current["facts"][GENES]
    current["facts"][ARRAY] = ["X1", "X2"]
    assert resolve(current, [BINS]) == [BINS, ARRAY]
    assert citation(current, ARRAY)["value"] == ["X1", "X2"]
    current["facts"][GENES] = "X1,X2"
    assert resolve(current, [BINS, ARRAY]) == [BINS, ARRAY]
    assert resolve(current, [BINS]) == [BINS, GENES]


def test_report_joins_saved_labels_and_location_counts_without_guessing_gene_coverage():
    first = entry("first", "A1", 1)
    first["facts"].update({GENES: "A1,A2", ARRAY: ["A2", "A1"]})
    second = entry("other", "B1", 7)
    del second["facts"][GENES]
    second["facts"][BINS][0] = 2
    second["row_indices"].append(8)
    second["facts"].update({k.replace("/0/", "/1/"): v for k, v in entry("z", "K1", 3)["facts"].items()})
    rows = [first, second]
    before = deepcopy(rows)
    data = facts.screening_context(rows)["exact_match_annotations"]
    assert data["first"] == [dict(context=0, reported_loci=1, source=GENES, listed_labels=["A1", "A2"])]
    assert data["other"] == [
        dict(context=0, reported_loci=2, source=ARRAY, listed_labels=["B1"]),
        dict(context=1, reported_loci=1, source=GENES.replace("/0/", "/1/"), listed_labels=["K1"]),
    ]
    assert before == rows


def test_long_lists_retain_a_pointer_without_duplication_or_claiming_an_empty_list():
    row = entry("a", "unused", 2)
    del row["facts"][GENES]
    row["facts"][ARRAY] = [f"Label{i}" for i in range(200)]
    item, = facts.screening_context([row])["exact_match_annotations"]["a"]
    assert item == dict(context=0, reported_loci=1, source=ARRAY)
    assert len(citation(row, item["source"])["value"]) == 200


def test_labels_stay_out_of_ranking_and_do_not_replace_evidence_on_source_pages(tmp_path, monkeypatch):
    from aso_agents import shortlist_evidence, shortlist_paging, shortlist_review
    from test_shortlist_review import model, pool, run

    rows = pool(1)
    rows[0]["source_annotations"] = {"Off_target_genes_by_mismatch": {"0mm": ["A1", "A2"]}}
    rows[0]["candidate_assessment"]["off_target"].update(
        unit="loci", counts_by_mismatch=[1, 0, None], status="complete_within_declared_scope",
        search_status="complete", mismatch_budget=1)
    key, = shortlist_evidence.evidence_catalog(rows)
    observed = []

    def capture(role, payload, schema):
        if "exact_match_annotations" in payload:
            observed.append(role)
            assert payload["exact_match_annotations"][key][0]["listed_labels"] == ["A1", "A2"]
        return model(role, payload, schema)

    monkeypatch.setattr(shortlist_review, "_model_call", capture)
    _, _, report = run(rows, tmp_path, {"candidate_limit": 1})
    assert report["status"] == "completed"
    assert observed == ["explain", "audit"]
    full = shortlist_evidence.evidence_catalog(rows)[key]
    draft = dict(summary="Summary.", size_reason="Requested.", recommendations=[dict(candidate_id=key)])
    batch = list(shortlist_paging.source_audit_requests(full, {}, draft))
    assert batch
    for page in batch:
        assert page["exact_match_annotations"][key][0]["source"] == ARRAY
        assert page["record_count"] == len(page["records"])
        assert all("exact_match_annotations" not in record for record in page["records"])
        for role in ("explain", "audit", "evidence_audit", "repair"):
            cue = shortlist_review._request_instructions(role, page)
            assert "exact_match_annotations" in cue and "gene labels" in cue
            assert "exact_match_annotations" not in shortlist_review._request_instructions(role, {})


@pytest.mark.parametrize("updates", [
    {GENES: "unknown", ARRAY: ["unknown"]}, {GENES: "A1", ARRAY: ["B1"]},
    {GENES: "   ", ARRAY: None}, {SCREEN + "search_status": "failed"}, {BINS: [False]}, {BINS: [0]},
    {SCREEN + "unit": "genes"}, {SCREEN + "status": "partial"}, {SCREEN + "incomplete_reasons": ["capped"]},
])
def test_missing_conflicting_or_incommensurate_records_supply_no_annotation_guide(updates):
    row = entry("x", "A1", 1)
    row["facts"].update(updates)
    assert "exact_match_annotations" not in facts.screening_context([row])


@pytest.mark.parametrize(
    "values",
    [
        {GENES: None, ARRAY: []},
        {GENES: "X1", ARRAY: ["other"]},
        {GENES: " ", ARRAY: []},
        {GENES: "NA", ARRAY: ["NA"]},
        {GENES: "N/A", ARRAY: None},
        {GENES: True, ARRAY: None},
        {BINS: [0, 3]},
        {BINS: [None, 3]},
        {BINS: [True, 3]},
        {BINS: [1.5, 3]},
        {BINS: [1, 3], SCREEN + "status": "incomplete"},
        {SCREEN + "search_status": "unavailable"},
        {SCREEN + "incomplete_reasons": ["truncated"]},
    ],
)
def test_no_annotation_from_partial_missing_or_inconsistent_evidence(values):
    current = entry("one", "X1", 11)
    current["facts"].update(values)
    assert resolve(current, [BINS]) == [BINS]


def test_exact_gene_citations_do_not_attach_to_unrelated_bins_or_contexts():
    current = entry("one", "X1", 11)
    other = BINS.replace("/0/", "/1/")
    current["facts"][other] = [1.0, 2.0]
    current["row_indices"].append(99)
    assert resolve(current, [BINS + "/1", other]) == [BINS + "/1", other]
    assert resolve(current, [GENES]) == [GENES]


def test_aliases_are_resolved_before_adding_original_citations_and_errors_are_atomic():
    current = entry("one", "X1", 11)
    item = {"candidate_id": "one", "evidence_paths": ["R1", "missing"], "comparison_evidence": []}
    original = deepcopy(item)

    def expand(path):
        return {"R1": BINS}.get(path, path)

    assert resolve_citations(item, {"one": current}, expand, {})
    assert item == original
    item["evidence_paths"].pop()
    assert not resolve_citations(item, {"one": current}, expand, {})
    assert item["evidence_paths"] == [BINS, GENES]
