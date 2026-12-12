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
