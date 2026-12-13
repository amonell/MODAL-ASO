"""The same bases can have different starts in the tile table and the report."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_review as review
from aso_agents import shortlist_paging as paging
from aso_agents.shortlist_evidence import evidence_catalog, molecule_id, panel_binding_geometry
from test_shortlist_review import pool


def placement():
    (row,) = pool(1)
    row.pop("binding_intervals_bed0_half_open")
    row.update(
        chrom="chr3",
        start="0",
        end="16",
        strand="-",
        source_annotations={"Chrom": "chr3", "Start": "0", "End": "16", "Strand": "-"},
    )
    return row


def geometry(*rows):
    catalog = evidence_catalog(rows)
    original = deepcopy(catalog)
    key = molecule_id(rows[0])
    result = panel_binding_geometry(catalog, [key]).get(key, {})
    assert original == catalog
    return result


@pytest.mark.parametrize("strand", ["+", "-"])
def test_native_interval_labels_the_exact_fields_used_by_the_report(strand):
    row = placement()
    row["strand"] = row["source_annotations"]["Strand"] = strand
    data = geometry(row)
    assert data["binding_interval_1based_inclusive"] == [1, 16]
    assert data["source_coordinates"] == {
        "fields": ["source_annotations/Start", "source_annotations/End"],
        "bed0_half_open": [0, 16],
        "width_bp": 16,
    }
    assert data["start_shift_genomic_bp"] == 0


@pytest.mark.parametrize(
    "system",
    [
        "bed0_half_open",
        "genomic_0based_half_open",
        "0based_half_open",
        "genomic_1based_inclusive",
        "1based_inclusive",
    ],
)
def test_explicit_conventions_govern_generic_fields_and_single_base_intervals(system):
    row = placement()
    row.pop("source_annotations")
    inclusive = "inclusive" in system
    row.update(coordinate_system=system, start=9 if inclusive else 8, end=9, length=1)
    data = geometry(row)
    assert data["binding_interval_1based_inclusive"] == [9, 9]
    assert data["source_coordinates"] == {
        "fields": ["start", "end"],
        "one_based_inclusive" if inclusive else "bed0_half_open": [row["start"], 9],
        "width_bp": 1,
    }


def test_explicit_one_based_coordinates_override_title_case_default():
    row = placement()
    row["start"] = row["source_annotations"]["Start"] = "1"
    row["source_annotations"]["genomic_coordinate_system"] = "1based_inclusive"
    data = geometry(row)
    assert data["source_coordinates"]["one_based_inclusive"] == [1, 16]
    assert data["source_coordinates"]["width_bp"] == 16


@pytest.mark.parametrize(
    "changes",
    [
        {"start": "1"},
        {"end": "15"},
        {"strand": "+"},
        {"chrom": "chr9"},
        {"coordinate_system": "unknown"},
        {"coordinate_system": "bed0_half_open", "genomic_coordinate_system": "1based_inclusive"},
        {"binding_intervals_bed0_half_open": [["chr3", 0, 16]]},
        {"binding_intervals_bed0_half_open": [["chr3", 0, 8], ["chr3", 20, 28]]},
        {
            "coordinate_system": "1based_inclusive",
            "Genomic_segments": [{"chrom": "chr3", "start": 1, "end": 16}],
        },
    ],
)
def test_mismatches_and_other_coordinate_sources_do_not_get_a_flat_field_label(changes):
    row = placement()
    row.update(changes)
    assert "source_coordinates" not in geometry(row)


def test_a_nested_segment_without_flat_columns_is_not_a_tile_table():
    (row,) = pool(1)
    row.pop("binding_intervals_bed0_half_open")
    row.update(
        coordinate_system="1based_inclusive",
        strand="+",
        genomic_segments=[{"chrom": "chr3", "start": 11, "end": 26}],
    )
    data = geometry(row)
    assert data["binding_interval_1based_inclusive"] == [11, 26]
    assert "source_coordinates" not in data


def test_missing_source_fact_preserves_geometry_without_verifying_the_field():
    row = placement()
    catalog = evidence_catalog([row])
    key = molecule_id(row)
    catalog[key]["facts"].pop("/contexts/0/source_annotations/Start")
    data = panel_binding_geometry(catalog, [key])[key]
    assert data["binding_interval_1based_inclusive"] == [1, 16]
    assert "source_coordinates" not in data


@pytest.mark.parametrize("bad", [False, 0.5, "0.9", "NaN", "1e-4", "-1", "", None])
def test_a_noninteger_or_missing_start_cannot_be_confirmed_by_rounding(bad):
    row = placement()
    row["start"] = row["source_annotations"]["Start"] = bad
    assert "source_coordinates" not in geometry(row)


def test_do_not_attribute_one_sources_convention_to_another():
    row = placement()
    duplicate = deepcopy(row)
    assert "source_coordinates" not in geometry(row, duplicate)
    duplicate.pop("source_annotations")
    assert geometry(duplicate) == {}
    row["coordinate_system"] = "unrecognized"
    assert "source_coordinates" not in geometry(row)


def test_interval_width_is_genomic_and_never_derived_from_the_molecule_length():
    row = placement()
    row["length"] = 19
    assert geometry(row)["source_coordinates"]["width_bp"] == 16


@pytest.mark.parametrize("role", ["explain", "audit", "repair"])
def test_writer_and_reviewer_get_the_same_coordinate_rule(role):
    text = review._request_instructions(role, {"binding_geometry": {"x": geometry(placement())}})
    assert "source_coordinates" in text and "end - start" in text
    assert "end - start + 1" in text
    assert "source_coordinates" not in review._request_instructions(
        role, {"binding_geometry": {"x": {}}}
    )


@pytest.mark.parametrize("source", [False, True])
@pytest.mark.parametrize("bundle", [False, True])
def test_source_pages_label_only_complete_pairs_copied_from_verified_fields(source, bundle):
    (entry,) = evidence_catalog([placement()]).values()
    prefix = "/contexts/0/"
    names = ["source_annotations/Start", "source_annotations/End"] if source else ["start", "end"]
    paths = [prefix + n for n in names]
    records = paging.evidence_fragments({key: entry["facts"][key] for key in paths})
    if bundle:
        records = paging.bundle_fragments(records)
    before = deepcopy(records)
    info = paging.source_coordinate_guide(entry, records)
    assert records == before
    assert info == {
        "source_coordinates": {
            "fields": paths,
            "bed0_half_open": [0, 16],
            "one_based_inclusive": [1, 16],
            "width_bp": 16,
        }
    }
    for role in ("evidence", "evidence_audit"):
        instructions = review._request_instructions(role, info)
        assert "source_coordinates" in instructions
        assert "end - start + 1" in instructions
    assert paging.source_coordinate_guide(entry, []) == {}


def test_pages_with_partial_unrelated_or_changed_data_do_not_get_coordinate_labels():
    (entry,) = evidence_catalog([placement()]).values()
    start, end = paging.evidence_fragments({"/contexts/0/start": "0", "/contexts/0/end": "16"})
    for records in (
        [start],
        [end],
        [start, dict(end, value="17")],
        [start, dict(end, kind="string_slice", start=0, stop=2, total=4)],
        [start, dict(end, path="/contexts/1/end")],
        [start, dict(end, path="/contexts/0/other/end")],
    ):
        assert paging.source_coordinate_guide(entry, records) == {}
    entry["facts"]["/contexts/0/start"] = "1"
    assert paging.source_coordinate_guide(entry, [start, end]) == {}


def test_audit_and_evidence_selection_have_original_page_numbers_and_identical_records():
    (entry,) = evidence_catalog([placement()]).values()
    original = deepcopy(entry)
    draft = {
        "summary": "Draft",
        "size_reason": "One record.",
        "recommendations": [{"candidate_id": entry["id"], "why_chosen": "Check the span."}],
    }
    (page,) = paging.source_audit_requests(entry, {}, draft)
    assert page["page"] == page["page_count"] == 1
    assert page["records"] == paging.review_fragments(entry["facts"])
    assert page["record_count"] == len(page["records"])
    assert page["source_coordinates"]["width_bp"] == 16
    assert set(page["source_coordinates"]["fields"]) == {
        "/contexts/0/start",
        "/contexts/0/end",
        "/contexts/0/source_annotations/Start",
        "/contexts/0/source_annotations/End",
    }
    captured = []

    def capture(*args, **kwargs):
        payload = next(a for a in args if isinstance(a, dict) and "records" in a)
        captured.append(deepcopy(payload))
        return {"selected_ids": [0], "reviewed_count": len(payload["records"])}

    paging.review_large_entry(entry, {}, None, {}, capture)
    first = captured[0]
    assert first["records"] == page["records"]
    assert first["source_coordinates"] == page["source_coordinates"]
    assert entry == original
