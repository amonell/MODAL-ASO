"""Retain local gene annotations alongside cited exact matches."""
from copy import deepcopy
import pytest

from aso_agents.shortlist_evidence import citation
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
