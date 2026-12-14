"""Audit comparisons with both endpoints in the same genomic coordinate system."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_paging as pages, shortlist_review as review
from aso_agents.shortlist_evidence import evidence_catalog, molecule_id, panel_binding_geometry
from test_shortlist_review import pool


def example(strand="+", second_chrom="chr2", second_strand=None):
    rows = pool(2)
    for row, left, right, chrom, sign in zip(
        rows, (52, 28), (68, 45), ("chr2", second_chrom), (strand, second_strand or strand)
    ):
        row.pop("binding_intervals_bed0_half_open")
        row.update(chrom=chrom, start=str(left), end=str(right), strand=sign,
                   source_annotations={"Chrom": chrom, "Start": str(left), "End": str(right), "Strand": sign})
    rows[1]["sequence"] += "A"
    rows[1]["synthesized_antisense_sequence"] += "T"
    rows[1]["length"] += 1
    catalog = evidence_catalog(rows)
    first, other = map(molecule_id, rows)
    numbers = {first: 1, other: 2}
    geometry = panel_binding_geometry(catalog, [first, other])
    # A different explanation batch contains the anchor.
    draft = {"recommendations": [{"candidate_id": other, "why_chosen": "An observation."}],
             "summary": "The second entry.", "size_reason": "Two entries."}
    ctx = dict(panel_numbers=numbers, explanation_scope={"panel_count": 2, "draft_ids": [other]})
    return catalog[other], draft, ctx, geometry


def packets(entry, draft, ctx, geometry):
    return list(pages.source_audit_requests(entry, {}, draft, binding_geometry=geometry, **ctx))


@pytest.mark.parametrize("strand,expected", [("+", (-24, -23)), ("-", (23, 24))])
def test_every_page_shows_verified_positions_and_signed_distances(monkeypatch, strand, expected):
    entry, draft, ctx, geometry = example(strand)
    entry["facts"]["/contexts/0/description"] = "value " * 900
    before = deepcopy((entry, draft, ctx, geometry))
    monkeypatch.setattr(pages, "_source_pages", lambda records, *_: ([[r] for r in records], None))
    original = list(pages.source_audit_requests(entry, {}, draft, **ctx))
    result = packets(entry, draft, ctx, geometry)
    assert len(result) == len(original) > 1
    for old, new in zip(original, result):
        assert "panel_genomic_offsets" in review._request_instructions("evidence_audit", new)
        assert "panel_genomic_offsets" not in review._request_instructions("evidence", new)
        assert new.pop("panel_genomic_offsets") == {
            "chrom": "chr2", "strand": strand, "anchor_panel_order": 1, "candidate_panel_order": 2,
            "anchor_1based_inclusive": [53, 68], "candidate_1based_inclusive": [29, 45],
            "start_shift_genomic_bp": expected[0], "end_shift_genomic_bp": expected[1],
        }
        assert new == old
    assert (entry, draft, ctx, geometry) == before


@pytest.mark.parametrize("change", [
    "other chromosome", "other strand", "missing anchor", "missing geometry",
    "unverified anchor", "unverified candidate", "renumbered", "unknown scope", "wrong anchor",
])
def test_unconfirmed_comparisons_add_no_claim(change):
    entry, draft, ctx, geometry = example(second_chrom="chr9" if change == "other chromosome" else "chr2",
                                          second_strand="-" if change == "other strand" else "+")
    first, other = ctx["panel_numbers"]
    if change == "missing anchor":
        geometry.pop(first)
    elif change == "missing geometry":
        geometry = {}
    elif change == "unverified anchor":
        geometry[first].pop("source_coordinates")
    elif change == "unverified candidate":
        geometry[other].pop("source_coordinates")
    elif change == "renumbered":
        ctx["panel_numbers"] = {other: 1, first: 2}
    elif change == "unknown scope":
        ctx = {}
    elif change == "wrong anchor":
        geometry[first]["relative_to_candidate_id"] = other
    for page in packets(entry, draft, ctx, geometry):
        assert "panel_genomic_offsets" not in page
        assert "panel_genomic_offsets" not in review._request_instructions("evidence_audit", page)


def test_offsets_reach_the_page_reviewer_without_becoming_citations(tmp_path, monkeypatch):
    entry, draft, ctx, geometry = example()
    entry["facts"]["/contexts/0/description"] = "data " * 56000
    original = list(pages.source_audit_requests(entry, {}, draft, **ctx))
    entry["evidence_review"] = {"source_pages_reviewed": len(original)}
    seen = set()

    def capture(kind, payload, schema, check, *args):
        assert kind == "evidence_audit" and payload["panel_genomic_offsets"]["anchor_panel_order"] == 1
        assert "panel_genomic_offsets" not in schema["properties"]
        number = payload["page"]
        assert payload["records"] == original[number - 1]["records"]
        seen.add(number)
        result = {"issues": [], "reviewed_count": len(payload["records"])}
        assert not check(result)
        assert check({**result, "issues": [{"record_ids": ["panel_genomic_offsets"]}]})
        return result

    monkeypatch.setattr(review, "_call", capture)
    fields, sources = review._audit_draft(["field"], lambda i, p: p, [entry], {}, draft, tmp_path, {},
                                         binding_geometry=geometry, **ctx)
    assert fields == ["field"]
    assert len(seen) == len(original) == sources[0][2]["source_pages_checked"] > 1
    assert not sources[0][1]
