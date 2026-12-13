"""Prove the streaming hashes match the original canonical review inputs."""
from copy import deepcopy
from hashlib import sha256
import json
import math

import pytest

from aso_agents import shortlist_evidence as evidence


def reference(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("attributes", [
    {},
    {"version": "example"},
    {"goal": {"a": "≤", "b": 2}},
    {"goal": {}, "implementation_basis": "worker_import_snapshot", "version": "v", "review_strategy": "auto",
     "implementation": {"code": "f00d"}, "quote\"": "é", "😀": True},
])
@pytest.mark.parametrize("pool", [
    [],
    ({"flag": False, "trailing": None},),
    [{"word": "5′\tπ\n\"\\", "observations": [None, True, -0.0, 1.4e-30, 10**28]}],
    [{"é": {"p": math.nan, "_recommendation_review": "private"}, 17: (math.inf, -math.inf, False)},
     {"nested": [{"b": 0, "é": 3}, {"_recommendation_order": 4}], "same": 17}],
])
def test_both_checksums_preserve_canonical_bytes(pool, attributes):
    before = deepcopy((pool, attributes))
    cleaned = evidence.clean(pool)
    combined, library = evidence.review_digests(pool, **attributes)
    assert (combined, library) == (reference({**attributes, "pool": cleaned}), reference(cleaned))
    assert before == (pool, attributes)


def test_pool_rows_are_encoded_once_without_assembling_the_whole_library(monkeypatch):
    items = [{"id": i, "a": [i, None]} for i in range(1200)]
    expected = reference(items)
    visits = []
    clean = evidence.clean

    def watch(value):
        assert value is not items
        if isinstance(value, dict):
            visits.append(value['id'])
        return clean(value)

    monkeypatch.setattr(evidence, "clean", watch)
    identity, library = evidence.review_digests(items, goal="Read unchanged inputs")
    assert library == expected
    assert identity == reference({"goal": "Read unchanged inputs", "pool": items})
    assert visits == list(range(len(items)))


def test_review_keeps_source_order_and_separates_settings():
    first = [{"id": "b"}, {"id": "a"}]
    a, p = evidence.review_digests(first, version="v")
    b, q = evidence.review_digests(first, version="v2")
    c, r = evidence.review_digests(first[::-1], version="v")
    assert a != b and p == q
    assert a != c and p != r
    assert evidence.review_digests([dict(row, _recommendation_order=1) for row in first], version="v") == (a, p)


def test_metadata_rejects_nonfinite_values():
    with pytest.raises(ValueError, match='Out of range'):
        evidence.review_digests([], goal={"value": math.nan})


@pytest.mark.parametrize("catalog", [{}, {
    "seq_β": {"facts": {"/b": None, "/a": [0, 1.25], "/s": "β"}, "unrelated": False},
    "seq_\"\\": {"facts": {"why": "a,b", "where": ["line\n2"]}},
}])
def test_only_facts_in_sorted_key_order_contribute_to_exploration_hash(catalog):
    expected = reference({k: v["facts"] for k, v in catalog.items()})
    assert evidence.catalog_digest(catalog) == expected
    assert evidence.catalog_digest(dict(reversed(list(catalog.items())))) == expected


@pytest.mark.parametrize("pointer", [
    "", "/facts/0/β😀", '/~1/\\/"\n\t', "/\u0000\u001f\u007f", "/record" * 500,
])
def test_fact_citations_keep_the_original_json_hash(pointer):
    assert evidence.fact_id(pointer) == "f_" + reference(pointer)[:12]


@pytest.mark.parametrize("numbered", [False, True])
def test_single_review_aliases_match_canonical_column_groups(numbered):
    facts = {"/quoted": "a\tb", "/missing": None, "/false": False, "/number": 0,
             "/decimal": 0.0, "/negative": -0.0, "/repeat": "a\tb", "/array": [2, None],
             "/first": {"z": [1, 2], "α": "note"}, "/second": {"α": "note", "z": [1, 2]}}
    item = {"id": "m", "facts": facts}
    original = deepcopy(item)
    groups = {}
    for path, value in facts.items():
        group = groups.setdefault(reference({"m": value}), {"paths": [], "value": value})
        group["paths"].append(path)
    desired = []
    i = 0
    for group in groups.values():
        paths = {}
        for path in group["paths"]:
            i += 1
            paths["f_" + (str(i) if numbered else reference(path)[:12])] = path
        desired.append({"paths": paths, "values_in_id_order": [group["value"]]})
    got = evidence.compact_packet([item], citation_numbers=numbered)
    assert json.dumps(got["facts"]) == json.dumps(desired)
    assert item == original


def test_sparse_values_in_a_shared_packet_do_not_fill_missing_observations():
    items = [{"id": "a", "facts": {"/value": 0, "/flag": False}},
             {"id": "b", "facts": {"/flag": False, "/other": "value"}}]
    packet = evidence.compact_packet(items, citation_numbers=True)
    assert packet["facts"] == [
        {"paths": {"f_1": "/value"}, "values_in_id_order": [0, None], "available_for": [0]},
        {"paths": {"f_2": "/flag"}, "shared": False, "overrides": {}},
        {"paths": {"f_3": "/other"}, "values_in_id_order": [None, "value"], "available_for": [1]},
    ]


@pytest.mark.parametrize("numbered", [False, True])
def test_explanation_packet_keeps_missing_distinct_from_explicit_null_and_zero(numbered):
    # Sparse paths can share values, differ for every observed row, or only
    # appear as one explicit null. The source mask is required in all cases.
    items = [
        {"id": "d", "facts": {"/one": None, "/variable": 0, "/shared": False, "/full": None}},
        {"id": "b", "facts": {"/shared": False, "/full": True}},
        {"id": "a", "facts": {"/variable": None, "/full": 0}},
        {"id": "c", "facts": {"/variable": 2, "/shared": True, "/full": 0.0}},
    ]
    packet = evidence.compact_packet(items, citation_numbers=numbered)
    assert packet["ids"] == ["d", "b", "a", "c"]
    facts = {path: group for group in packet["facts"] for path in group["paths"].values()}
    assert facts["/one"]["available_for"] == [0]
    assert facts["/variable"]["available_for"] == [0, 2, 3]
    assert facts["/variable"]["values_in_id_order"] == [0, None, None, 2]
    assert facts["/shared"]["available_for"] == [0, 1, 3]
    assert "available_for" not in facts["/full"]
    for index, row in enumerate(items):
        restored = {}
        for path, fact in facts.items():
            if index not in fact.get("available_for", range(len(items))):
                continue
            if "shared" in fact:
                restored[path] = fact["overrides"].get(str(index), fact["shared"])
            else:
                restored[path] = fact["values_in_id_order"][index]
        assert json.dumps(restored, sort_keys=True) == json.dumps(row["facts"], sort_keys=True)


def test_individual_paging_uses_the_exact_serialized_size_and_review_view():
    from aso_agents.shortlist_paging import encoded_size, needs_paging
    item = {"id": "x", "identity": ["x"], "facts": {"/large": "β" * 50_000},
            "review_facts": {"/small": None}, "overview": [{"question": "where?"}]}
    threshold = encoded_size(evidence.compact_packet([item], include_overviews=True))
    assert not needs_paging(item, threshold)
    assert needs_paging(item, threshold - 1)
    item.pop("review_facts")
    assert needs_paging(item, threshold)


@pytest.mark.parametrize("value", [math.nan, {"nested": [math.inf]}])
def test_single_review_preserves_nonfinite_value_rejection(value):
    with pytest.raises(ValueError):
        evidence.compact_packet([{"id": "m", "facts": {"/measure": value}}])
