"""Only exact, source-backed copies can expand to a saved citation."""
from copy import deepcopy
import pytest
from aso_agents.overview_sources import attach_overview_sources, overview_sources
from aso_agents.shortlist_evidence import compact_packet, digest, evidence_catalog, fact_value
from aso_agents.shortlist_facts import resolve_citations
from test_shortlist_review import pool


FIELD = "/contexts/0/binding_and_objective/primary_objective_delta_deletion"
LIMIT = "/contexts/0/unavailable_evidence"
NATIVE = "/contexts/0/selected_effect_evidence/"


def cases():
    rows = pool(3)
    for i, row in enumerate(rows):
        row.update(
            route_label="event",
            selected_effect_evidence=[
                {"label": "other", "prediction": {"values": [0.0, 0.3]}},
                {"label": "event", "prediction": {"values": [0.0, 0.4], "direction": "decrease"}},
            ],
        )
        if i == 1:
            row["selected_effect_evidence"].reverse()
    return rows


def directory(catalog):
    packet = compact_packet(list(catalog.values()), citation_numbers=True, include_overviews=True)
    refs = {key: path for fact in packet["facts"] for key, path in fact["paths"].items()}

    def expand(pointer):
        head, sep, tail = pointer.partition("/")
        return refs.get(head, head) + sep + tail

    return packet, expand, {v: k for k, v in refs.items()}


def test_link_depends_on_the_original_record_not_a_matching_number():
    rows = cases()
    rows.append(deepcopy(rows[0]))
    rows[3]["selected_effect_evidence"].reverse()
    saved = deepcopy(rows)
    catalog = evidence_catalog(rows)
    a, b, c = catalog
    packet, expand, refs = directory(catalog)
    original = deepcopy((packet, catalog))
    links = overview_sources(packet, catalog)
    assert rows == saved and original == (packet, catalog)
    assert expand(links[a][FIELD]) == NATIVE + "1/prediction/values/0"
    assert expand(links[b][FIELD]) == NATIVE + "0/prediction/values/0"
    assert (
        expand(links[a][FIELD.replace("contexts/0", "contexts/1")])
        == NATIVE.replace("contexts/0", "contexts/1") + "0/prediction/values/0"
    )
    assert expand(links[c][LIMIT]) == "/contexts/0/candidate_assessment/unavailable_evidence"
    for key, paths in links.items():
        assert all(fact_value(catalog[key], expand(ref)) is not None for ref in paths.values())
    draft = {
        "candidate_id": a,
        "evidence_paths": [FIELD, LIMIT],
        "comparison_evidence": [{"candidate_id": b, "path": FIELD}],
    }
    before = deepcopy(draft)
    assert len(resolve_citations(draft, catalog, expand, refs)) == 3 and draft == before
    assert resolve_citations(draft, catalog, expand, refs, overview_links=links) == []
    assert draft["evidence_paths"] == [
        NATIVE + "1/prediction/values/0",
        "/contexts/0/candidate_assessment/unavailable_evidence",
    ]
    assert draft["comparison_evidence"] == [
        {"candidate_id": b, "path": NATIVE + "0/prediction/values/0"}
    ]


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "null",
        "new-value",
        "type",
        "sparse",
        "removed",
        "context",
        "projection",
        "missing-index",
    ],
)
def test_alias_hidden_when_provenance_or_value_does_not_match(fault):
    rows = cases()
    member = rows[0]
    if fault == "missing":
        member.pop("selected_effect_evidence")
    if fault == "duplicate":
        member["selected_effect_evidence"][0]["label"] = "event"
    if fault == "null":
        member["selected_effect_evidence"][1]["prediction"]["values"][0] = None
    catalog = evidence_catalog(rows)
    a, b, c = catalog
    entry = catalog[a]
    path = NATIVE + "1/prediction/values"
    if fault == "projection":
        entry["review_facts"] = {k: v for k, v in entry["facts"].items() if k != path}
    if fault == "missing-index":
        entry.pop("overview_effect_indices")
    packet, expand, refs = directory(catalog)
    packet = deepcopy(packet)
    context = packet["candidate_overviews"][0]["contexts"][0]
    if fault == "context":
        context["context"] = 1
    if fault in {"sparse", "removed", "new-value", "type"}:
        (column,) = [col for col in packet["facts"] if path in col["paths"].values()]
        if fault == "sparse":
            column["available_for"] = [1, 2]
        if fault == "removed":
            del column["paths"][refs[path]]
        if fault in {"new-value", "type"}:
            context["binding_and_objective"]["primary_objective_delta_deletion"] = (
                False if fault == "type" else 0.1
            )
    links = overview_sources(packet, catalog)
    assert FIELD not in links.get(a, {})
    assert FIELD in links[b]
    draft = {
        "candidate_id": b,
        "evidence_paths": [FIELD],
        "comparison_evidence": [{"candidate_id": a, "path": FIELD}],
    }
    before = deepcopy(draft)
    errors = resolve_citations(draft, catalog, expand, refs, overview_links=links)
    assert errors and draft == before


def test_exclude_real_fields_computed_values_and_group_names():
    rows = cases()
    rows[0].update(unavailable_evidence=None)
    rows[1].update(unavailable_evidence=["different"])
    catalog = evidence_catalog(rows)
    a, b, c = catalog
    packet, expand, refs = directory(catalog)
    links = overview_sources(packet, catalog)
    # A sparse original column reserves its name for the whole table, including a missing cell.
    assert all(LIMIT not in links[key] for key in (a, b, c))
    assert all(
        "/contexts/0/off_target" not in item and "/contexts/0/binding_and_objective/start" not in item
        for item in links.values()
    )
    draft = {"candidate_id": b, "evidence_paths": [LIMIT], "comparison_evidence": []}
    assert not resolve_citations(draft, catalog, expand, refs, overview_links=links)
    assert draft["evidence_paths"] == [LIMIT] and fact_value(catalog[b], LIMIT) == ["different"]
    draft["candidate_id"] = a
    assert resolve_citations(draft, catalog, expand, refs, overview_links=links)


def paged():
    catalog = evidence_catalog(cases())
    a, b, c = catalog
    entry = catalog[a]
    entry["review_facts"] = {
        k: v for k, v in entry["facts"].items() if k in {"/contexts/0/length", "/contexts/0/route_label"}
    }
    entry["evidence_review"] = {
        "method": "paged_source_evidence_selection",
        "source_sha256": digest(entry["facts"]),
        "source_fact_count": len(entry["facts"]),
        "source_fragment_count": 10,
        "source_pages_reviewed": 3,
        "selected_fragment_count": 2,
    }
    return catalog, directory(catalog)


def test_shortened_selection_preserves_the_references_of_displayed_copies():
    catalog, (packet, expand, refs) = paged()
    a, b, c = catalog
    original = deepcopy((packet, catalog))
    blank = attach_overview_sources(packet, catalog, 1)
    assert not blank and (packet, catalog) == original
    links = attach_overview_sources(packet, catalog, 180000)
    assert links[a][FIELD] == NATIVE + "1/prediction/values/0"
    assert links[c][FIELD].startswith("f_")
    assert links[a][LIMIT] == "/contexts/0/candidate_assessment/unavailable_evidence"
    assert packet["facts"] == original[0]["facts"] and catalog == original[1]
    listed = {
        (packet["ids"][i], item["overview"]): item["cite"]
        for item in packet["overview_sources"]
        for i in item["available_for"]
    }
    assert listed == {(k, p): s for k, v in links.items() for p, s in v.items()}
    draft = {
        "candidate_id": b,
        "evidence_paths": [FIELD],
        "comparison_evidence": [{"candidate_id": a, "path": FIELD}],
    }
    assert resolve_citations(draft, catalog, expand, refs, overview_links=links) == []
    assert draft["comparison_evidence"] == [
        {"candidate_id": a, "path": NATIVE + "1/prediction/values/0"}
    ]


@pytest.mark.parametrize(
    "issue",
    ["sha", "count", "method", "missing", "duplicate", "stale", "not-reviewed", "no-record", "conflict"],
)
def test_uncertain_source_cannot_restore_a_link_in_a_shortened_table(issue):
    catalog, (packet, _, _) = paged()
    a, b, c = catalog
    (review,) = packet["source_page_reviews"]
    if issue == "sha":
        review["source_sha256"] = "stale"
    if issue == "count":
        review["source_fact_count"] += 1
    if issue == "method":
        review["method"] = "not-recorded"
    if issue == "missing":
        packet["source_page_reviews"] = []
    if issue == "duplicate":
        packet["source_page_reviews"].append(review)
    if issue == "stale":
        packet = deepcopy(packet)
        packet["candidate_overviews"][0]["contexts"][0]["length"] += 1
    if issue == "not-reviewed":
        review["source_pages_reviewed"] = 0
    if issue == "no-record":
        del catalog[a]["facts"][NATIVE + "1/prediction/values"]
        review["source_fact_count"] -= 1
        review["source_sha256"] = digest(catalog[a]["facts"])
    if issue == "conflict":
        (column,) = [
            col for col in packet["facts"] if NATIVE + "1/prediction/values" in col["paths"].values()
        ]
        column["available_for"].append(0)
    links = attach_overview_sources(packet, catalog, 180000)
    assert FIELD not in links.get(a, {}) and FIELD in links[c]
