"""Check saved aliases once and make their scope clear across independent report checks."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_paging as paging, shortlist_review as review
from aso_agents.shortlist_evidence import evidence_catalog
from test_shortlist_coordinate_labels import placement


def example():
    row = placement()
    row["observations"] = [f"Observation {i}" for i in range(320)]
    target = row["sequence"]
    antisense = row["synthesized_antisense_sequence"]
    row.update(sequence_role="transcript_oriented_target_binding_site", sequence_direction="5prime_to_3prime",
               target_binding_sequence=target, reverse_complement_sequence=antisense)
    row["candidate_assessment"]["duplex_reference"] = {
        "status": "unmodified_reference_proxy",
        "reference_antisense_dna_5to3": antisense,
        "complementary_reference_rna_5to3": target.replace("T", "U"),
    }
    return row


def requests(rows, monkeypatch, *, split=True):
    (entry,) = evidence_catalog(rows).values()
    before = deepcopy(entry)
    draft = {"recommendations": [{"candidate_id": entry["id"], "why_chosen": "An observation."}],
             "summary": "Results.", "size_reason": "Count."}
    if split:
        monkeypatch.setattr(paging, "_source_pages", lambda records, *_: ([[r] for r in records], None))
    pages = list(paging.source_audit_requests(entry, {}, draft))
    if split:
        assert len(pages) > 1
    assert entry == before
    assert [r for p in pages for r in p["records"]] == paging.review_fragments(entry["facts"])
    return pages


@pytest.mark.parametrize("strand", ["+", "-"])
def test_same_record_context_on_every_page_with_its_own_citations(monkeypatch, strand):
    row = example()
    row["strand"] = row["source_annotations"]["Strand"] = strand
    pages = requests([row], monkeypatch)
    for page in pages:
        assert page["record_count"] == 1
        assert page["saved_row_identity"] == {
            "context": 0, "chrom": "chr3", "strand": strand,
            "interval_1based_inclusive": [1, 16], "length_nt": 16,
            "same_antisense_as_duplex_reference": True,
            "same_target_as_duplex_reference_after_u_t_normalization": True,
        }
        note = review._request_instructions("evidence_audit", page)
        assert "saved_row_identity" in note and "cite only" in note
        assert "saved_row_identity" not in review._request_instructions("evidence", page)
        assert "saved_row_identity" not in paging.page_schema("evidence_audit", page["records"])


@pytest.mark.parametrize("problem", [
    "multiple", "width", "missing", "length", "coordinate", "target", "reference", "antisense",
    "role", "direction", "not_reference", "source_copy", "conflicting_alias", "invalid_length",
])
def test_no_inference_when_inputs_are_missing_ambiguous_or_inconsistent(monkeypatch, problem):
    row = example()
    ref = row["candidate_assessment"]["duplex_reference"]
    other = row["sequence"][::-1]
    if problem == "multiple":
        rows = [row, deepcopy(row)]
    else:
        rows = [row]
    if problem == "width":
        row["end"] = row["source_annotations"]["End"] = 20
    if problem == "coordinate":
        row["source_annotations"]["Start"] = 1
    if problem == "missing":
        del row["length"]
    if problem == "length":
        row["length"] = 15
    if problem == "invalid_length":
        row["length"] = True
    if problem == "target":
        row["target_binding_sequence"] = other
    if problem == "antisense":
        row["reverse_complement_sequence"] = other
    if problem == "role":
        row.pop("sequence_role")
    if problem == "direction":
        row.pop("sequence_direction")
    if problem == "not_reference":
        ref.pop("status")
    if problem == "reference":
        ref["reference_antisense_dna_5to3"] = other
    if problem == "source_copy":
        row["source_annotations"]["Sequence"] = other
    if problem == "conflicting_alias":
        ref["complementary_reference_rna_5to3"] = other
    for page in requests(rows, monkeypatch):
        assert "saved_row_identity" not in page
        assert "saved_row_identity" not in review._request_instructions("evidence_audit", page)


def test_a_single_page_needs_no_cross_page_context(monkeypatch):
    (page,) = requests([example()], monkeypatch, split=False)
    assert "saved_row_identity" not in page
