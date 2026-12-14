"""A sparse projection must identify each measurement from its own source record."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_evidence as evidence


def member(name, shown, other):
    return {
        "id": name,
        "identity": ("fictional",),
        "overview": [],
        "facts": {**shown, **other},
        "review_facts": shown,
        "evidence_review": {
            "method": "paged_source_evidence_selection",
            "source_sha256": evidence.digest({**shown, **other}),
            "source_fact_count": len(shown) + len(other),
            "source_fragment_count": 2,
            "source_pages_reviewed": 2,
            "selected_fragment_count": 1,
        },
    }


guard = "/contexts/0/candidate_assessment/splice_safeguards/reports/0"


def packet(mode, entries):
    if mode == "detail":
        return evidence.compact_packet(entries, citation_numbers=True, include_overviews=True)
    raw = evidence.screening_packet(
        entries, include_provenance=mode == "audit", local_ids=mode != "audit"
    )
    return evidence.compact_screening_rows(raw) if mode == "packed" else raw


modes = ["detail", "audit", "screen", "packed"]


@pytest.mark.parametrize("mode", modes)
def test_columns_keep_their_ids_and_distinct_owners_even_if_values_repeat(mode):
    delta = guard + "/delta_deletion"
    fields = guard + "/label"
    entries = [
        member("molecule-A", {delta: 0}, {fields: "donor@123"}),
        member("molecule-B", {delta: 0}, {fields: "acceptor@124"}),
        member("molecule-C", {delta: 0}, {fields: "donor@123"}),
    ]
    before = deepcopy(entries)
    out = packet(mode, entries)
    ids = out["ids"]
    assert ids == ([0, 1, 2] if mode in ("screen", "packed") else [r["id"] for r in entries])
    assert out["measurement_context"] == [
        {
            "ids": [ids[0], ids[2]],
            "path": guard,
            "measurements": ["delta_deletion"],
            "fields": {"label": "donor@123"},
        },
        {
            "ids": [ids[1]],
            "path": guard,
            "measurements": ["delta_deletion"],
            "fields": {"label": "acceptor@124"},
        },
    ]
    assert "same" in out["measurement_guide"].lower()
    assert entries == before
    if mode in ("packed", "screen"):
        assert all("molecule-" not in json.dumps(v) for v in out["measurement_context"])
    assert out["source_page_reviews"][0]["selected_fragment_count"] == 1


@pytest.mark.parametrize(
    "root,field",
    [
        ("safeguard_report/3", "delta_replacement"),
        ("candidate_assessment/splice_safeguards/reports/0", "values"),
        ("source_annotations/primary_targets/1", "delta_deletion"),
        ("selected_effect_evidence/2", "prediction/directional_mean"),
        ("selected_effect_evidence/2", "prediction/values"),
    ],
)
def test_record_path_must_match_the_measurement_exactly(root, field):
    base = "/contexts/5/" + root
    other = base.replace("/5/", "/2/")
    x = member(
        "record",
        {base + "/" + field: [0, 0] if field.endswith("values") else -0.01},
        {
            base + "/label": "acceptor@82",
            other + "/label": "donor@93",
            base + "/free_text": "unrelated",
            base + "/position": 82,
            base + "/status": "available",
        },
    )
    (note,) = packet("detail", [x])["measurement_context"]
    assert note["fields"]["label"] == "acceptor@82"
    assert set(note["fields"]) <= {"label", "position", "site_kind", "status"}
    assert note["path"] == base and note["measurements"] == [field]


def test_opposite_endpoint_and_missing_observation_stay_explicit():
    base = "/contexts/5/source_annotations/splice_site_deltas/0"
    x = member(
        "x",
        {base + "/delta_donor_deletion": 0, base + "/delta_acceptor_replacement": None},
        {
            base + "/canonical_label": "acceptor@88",
            base + "/site_kind": "acceptor",
            base + "/donor/position": 113,
            base + "/acceptor/position": 88,
            base + "/evaluation_status": "unmeasured",
        },
    )
    out = packet("detail", [x])
    (note,) = out["measurement_context"]
    assert note["fields"] == {
        "canonical_label": "acceptor@88",
        "site_kind": "acceptor",
        "donor/position": 113,
        "acceptor/position": 88,
        "evaluation_status": "unmeasured",
    }
    assert note["measurements"] == ["delta_acceptor_replacement", "delta_donor_deletion"]
    assert "endpoint" in out["measurement_guide"]
    assert out["facts"][1]["values_in_id_order"] == [None]


@pytest.mark.parametrize(
    "data,names",
    [
        ("NA,0,0.23", "donor@5,acceptor@9,donor@18"),
        ([None, 0, 0.23], ["donor@5", "acceptor@9", "donor@18"]),
        (["NA", 0, "0.23"], "donor@5, acceptor@9, donor@18"),
    ],
)
def test_parallel_arrays_keep_the_exact_name_order_and_nulls(data, names):
    base = "/contexts/10/source_annotations"
    x = member("x", {base + "/delta_replacement": data}, {base + "/delta_names": names})
    out = packet("detail", [x])
    (note,) = out["measurement_context"]
    assert note["fields"] == {"delta_names": names}
    assert note["measurements"] == ["delta_replacement"]
    assert out["facts"][0]["values_in_id_order"] == [data]
    if type(names) is list:
        note["fields"]["delta_names"].reverse()
        assert x["facts"][base + "/delta_names"][0] == "donor@5"


@pytest.mark.parametrize(
    "names,data",
    [
        ("donor@1", ["0", "0"]),
        ("donor@1,donor@1", "0,0"),
        ("donor@1,", "0,1"),
        ("donor@1,acceptor@2", {"representation": "selected_source_excerpts"}),
        ([["donor@1"], "acceptor@2"], [0, 1]),
        (["donor@1", "acceptor@2"], ["0,1", None]),
        (["donor@1", None], [0, 1]),
        ("donor@1, donor@1", [0, 1]),
    ],
)
def test_mismatched_duplicate_or_partial_arrays_never_supply_locations(names, data):
    base = "/contexts/10/source_annotations"
    x = member("x", {base + "/delta_deletion": data}, {base + "/delta_names": names})
    assert "measurement_context" not in packet("detail", [x])


@pytest.mark.parametrize(
    "change",
    [
        "other_source",
        "other_item",
        "other_context",
        "lookalike",
        "unknown_root",
        "already_shown",
        "not_selected",
        "mixed_value",
        "boolean_zero",
        "no_projection",
        "no_label",
        "empty_label",
        "nontext",
        "excerpt",
    ],
)
def test_never_guess_at_missing_identity_or_repair_a_changed_value(change):
    base = guard
    if change == "lookalike":
        base = base.replace("/0/", "/00/")
    if change == "unknown_root":
        base = base.replace("candidate_assessment", "notes")
    pointer = base + "/delta_deletion"
    label = base + "/label"
    x = member("x", {pointer: 0}, {label: "acceptor@987"})
    if change in ("other_source", "other_item", "other_context"):
        wrong = {
            "other_source": "/other" + base,
            "other_item": base + "1",
            "other_context": base.replace("contexts/0", "contexts/1"),
        }[change]
        x["facts"][wrong + "/label"] = x["facts"].pop(label)
    if change == "already_shown":
        x["review_facts"][label] = x["facts"][label]
    if change == "not_selected":
        x["review_facts"] = {}
    if change == "mixed_value":
        x["facts"][pointer] = -1
    if change == "boolean_zero":
        x["facts"][pointer] = False
    if change == "no_projection":
        x.pop("review_facts")
    if change == "no_label":
        x["facts"].pop(label)
    if change == "empty_label":
        x["facts"][label] = " "
    if change == "nontext":
        x["facts"][label] = []
    if change == "excerpt":
        x["review_facts"][pointer] = {"representation": "selected_source_excerpts"}
    for mode in modes:
        response = packet(mode, [x])
        assert "measurement_context" not in response and "measurement_guide" not in response


def test_existing_citation_handles_and_sparse_availability_stay_fixed():
    value = guard + "/delta_replacement"
    source = guard + "/label"
    x = member("x", {value: 0}, {source: "acceptor@33"})
    y = member("y", {source: "donor@22", "/metadata/extra": 0}, {value: 1})
    annotated = packet("detail", [x, y])
    (note,) = annotated.pop("measurement_context")
    assert note["ids"] == ["x"] and note["fields"] == {"label": "acceptor@33"}
    annotated.pop("measurement_guide")
    assert [(c["paths"], c["available_for"]) for c in annotated["facts"]] == [
        ({"f_1": value}, [0]),
        ({"f_2": source}, [1]),
        ({"f_3": "/metadata/extra"}, [1]),
    ]
    assert "measurement_context" not in packet("detail", [y])
