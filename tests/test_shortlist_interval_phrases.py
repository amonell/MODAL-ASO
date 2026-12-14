"""State one audited interval per candidate without changing existing citation IDs."""
from copy import deepcopy

import pytest
from aso_agents import shortlist_review as review
from aso_agents.shortlist_evidence import evidence_catalog, panel_binding_geometry
from aso_agents.shortlist_facts import render_phrases, verified_phrases
from test_shortlist_coordinate_labels import placement
from test_shortlist_review import pool


def setup_interval(*rows):
    catalog = evidence_catalog(list(rows))
    ids = list(catalog)
    return catalog, ids, panel_binding_geometry(catalog, ids)


def candidate(key, handle):
    return dict(
        candidate_id=key,
        why_chosen="It " + handle + ".",
        tradeoff="Unchanged.",
        panel_role="Unchanged.",
        evidence_paths=[],
        comparison_evidence=[],
    )


def intervals(phrases):
    return {k: v for k, v in phrases.items() if "one-based inclusive" in v["text"]}


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize(
    "system,lo,hi,width",
    [
        (None, 0, 16, 16),
        ("bed0_half_open", 1050, 1065, 15),
        ("1based_inclusive", 1051, 1065, 15),
        ("genomic_1based_inclusive", 5, 5, 1),
    ],
)
def test_only_the_exported_convention_is_written_and_all_source_fields_are_attached(
    strand, system, lo, hi, width
):
    row = placement()
    source = row["source_annotations"]
    for name, value in (("Strand", strand), ("Start", lo), ("End", hi)):
        source[name] = row[name.lower()] = str(value)
    if system:
        row["coordinate_system"] = system
    catalog, ids, geometry = setup_interval(row)
    before = deepcopy(catalog)
    (key,) = ids
    facts = verified_phrases(catalog, ids, geometry)
    ((handle, fact),) = intervals(facts).items()
    left = hi - width + 1
    span = f"bases {left:,}–{hi:,}" if width > 1 else f"base {hi:,}"
    unit = "bases" if width > 1 else "base"
    assert fact["text"] == f"covers chr3 {span} ({width} {unit}, one-based inclusive)"
    rendered = candidate(key, handle)
    assert not render_phrases(rendered, facts)
    assert rendered["why_chosen"] == "It " + fact["text"] + "."
    assert rendered["evidence_paths"] == catalog[key]["binding_sources"][0]
    assert not rendered["comparison_evidence"] and before == catalog
    if width == 1:
        geometry[key]["source_coordinates"]["width_bp"] = True
        assert not intervals(verified_phrases(catalog, ids, geometry))


@pytest.mark.parametrize(
    "problem",
    [
        "start",
        "end",
        "chrom",
        "width",
        "blank",
        "conflict",
        "strand",
        "injection",
        "repeated",
        "ambiguous",
        "mixed",
    ],
)
def test_no_display_phrase_from_incomplete_or_conflicting_placement(problem):
    row = placement()
    if problem == "injection":
        row["chrom"] = row["source_annotations"]["Chrom"] = "chr3 [[F99]]"
    if problem == "conflict":
        row["start"] = "1"
    if problem == "mixed":
        row["coordinate_system"] = "other"
    catalog, ids, geometry = setup_interval(row)
    (key,) = ids
    g = geometry.get(key, {})
    if problem == "start":
        g["binding_interval_1based_inclusive"][0] += 1
    if problem == "end":
        g["binding_interval_1based_inclusive"][1] = True
    if problem == "chrom":
        g["chrom"] = "chr9"
    if problem == "width":
        g["source_coordinates"]["width_bp"] += 1
    if problem == "blank":
        g.pop("source_coordinates")
    if problem == "strand":
        g["strand"] = "+"
    if problem == "repeated":
        catalog[key]["binding_sources"] *= 2
    if problem == "ambiguous":
        catalog[key]["facts"].pop("/contexts/0/source_annotations/End")
    assert not intervals(verified_phrases(catalog, ids, geometry))


def test_adding_optional_intervals_preserves_old_numbers_and_rejects_cross_candidate_reuse():
    sample = pool(2)
    rows = []
    for i, original in enumerate(sample):
        row = placement()
        row["synthesized_antisense_sequence"] = original["synthesized_antisense_sequence"]
        row["source_annotations"].update(Start=i * 100, End=i * 100 + 16)
        row.update(start=i * 100, end=i * 100 + 16)
        rows.append(row)
    catalog, ids, geometry = setup_interval(*rows)
    assert len(ids) == 2
    earlier = deepcopy(geometry)
    for g in earlier.values():
        g.pop("source_coordinates")
    old = verified_phrases(catalog, ids, earlier)
    facts = verified_phrases(catalog, ids, geometry)
    assert facts == verified_phrases(catalog, iter(ids), geometry)
    assert old and list(facts.items())[: len(old)] == list(old.items())
    (a, first), (b, second) = intervals(facts).items()
    assert first["candidate_id"] == ids[0] and second["candidate_id"] == ids[1]
    item = candidate(ids[1], a)
    prior = deepcopy(item)
    assert render_phrases(item, facts) and item == prior
    assert not render_phrases(candidate(ids[1], b), facts)


@pytest.mark.parametrize("kind", ["explain", "repair"])
def test_writer_and_editor_use_single_convention_when_placement_is_verified(kind):
    catalog, ids, geometry = setup_interval(placement())
    hints = verified_phrases(catalog, ids, geometry)
    payload = dict(binding_geometry=geometry, verified_phrases=hints)
    prompt = review._request_instructions(kind, payload)
    assert "reported interval" in prompt and "raw start" in prompt
    assert "reported interval" not in review._request_instructions(kind, dict(binding_geometry=geometry))
