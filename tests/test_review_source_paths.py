"""Round-trip the source locations in a wide comparison without changing any evidence."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from agents import Runner

from aso_agents import shortlist_review as review
from aso_agents.shortlist_review import _model_call
from aso_agents.response_context import decode_response_context, render_response_context


def comparison(n=420):
    prefix = "/group~01/0/a recorded source with many detailed fields/measurements Δ~1/"
    other = prefix + "more/"
    shared = [{"paths": [prefix + str(k), "/other/" + str(k)], "value": "A/literal"} for k in range(n // 3)]
    rows = [
        [str(i), [other + str(i), prefix + "field~0~1" + str(i)],
         [None, 0, False, -0.0, 0.0], [0, 2, 3, 4, 5]]
        for i in range(n)
    ]
    rows.append(["A/0", ["/unchanged", prefix, prefix + "/"], ["A/0"] * 6, None])
    return {
        "goal": {"source_prefixes": {"A": "user value"}, "paths": ["A/0"], "text": prefix},
        "evidence": {
            "ids": list(range(6)), "shared_facts": shared, "shared_values": {"a": {"$ref": "A/1"}},
            "field_table": {"columns": ["name", "source_paths", "values", "id_indices"], "rows": rows},
            "reading_guide": "Original guide.",
        },
        "output_schema": {"title": "A/0", "example": [prefix + "0"]},
    }


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
def test_only_the_final_comparison_shares_large_source_prefixes(provider, monkeypatch):
    captured = []

    def collect(agent, input, **kwargs):
        captured.append(input)
        return SimpleNamespace(final_output="{}", responses=[])

    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setattr(Runner, "_run_sync", collect)
    packet = comparison()
    original = canonical(packet)
    normal = render_response_context(packet)
    _model_call("select", packet, packet["output_schema"])
    wire, = captured
    assert len(wire.encode()) * 10 <= 9 * len(normal.encode())
    doc = json.loads(wire)
    assert 1 <= len(doc["source_prefixes"]) <= 8
    assert "source_paths" in doc["decoding"] and "shared_facts" in doc["decoding"]
    assert canonical(decode_response_context(doc)) == canonical(packet) == original
    assert wire == render_response_context(packet, share_source_paths=True)
    assert "source_prefixes" not in json.loads(normal)
    _model_call("nominate", packet, packet["output_schema"])
    assert json.loads(captured[-1]) == packet
    _model_call("audit", packet, review.AUDIT_SCHEMA)
    assert "source_prefixes" not in json.loads(captured[-1])


@pytest.mark.parametrize("case", ["small", "wrong_shape", "custom", "uses_alias", "sparse", "low_saving"])
def test_keep_original_representation_unless_the_whole_request_benefits(case):
    packet = comparison(10 if case == "small" else 350)
    table = packet["evidence"]["field_table"]
    if case == "wrong_shape":
        table["columns"].reverse()
    if case == "custom":
        table["rows"][2].append("extra")
    if case == "uses_alias":
        table["rows"][7][1] = ["A/1"]
    if case == "sparse":
        del packet["evidence"]["shared_facts"][2]["paths"]
    if case == "low_saving":
        packet["goal"]["text"] = "q" * 1_000_000
    before = deepcopy(packet)
    assert render_response_context(packet, share_source_paths=True) == render_response_context(before)
    assert packet == before


def test_invalid_or_missing_source_locations_are_rejected():
    doc = json.loads(render_response_context(comparison(), share_source_paths=True))
    for invalid in ({}, {"A": "nonlocal"}, {"A": "/x"}, [], {"B": 5}, {"AA": "/x/"}):
        with pytest.raises(ValueError):
            decode_response_context({**doc, "source_prefixes": invalid})
    del doc["source_prefixes"][next(iter(doc["source_prefixes"]))]
    with pytest.raises(ValueError):
        decode_response_context(doc)


def test_nested_paths_share_only_whole_segments_and_keep_literal_marker_values():
    packet = comparison()
    rows = packet["evidence"]["field_table"]["rows"]
    prefix = "/parent with spaces/quoted~1segment/same root/"
    for i, row in enumerate(rows):
        row[1] = [prefix + f"diverges_{i}/a", prefix + f"diverges_{i}/b", "/single"]
    rows[0][1].extend([prefix, prefix + "/", prefix + "name~01", prefix.rstrip("/") + "_2/value"])
    packet["goal"]["duplicate"] = rows[0][1]
    packet["evidence"]["field_table"]["rows"][1][2] = [0, 0.0, False, None, {"$ref": "A/8"}]
    packet["evidence"]["shared_facts"] = []
    packet["extra"] = {"context_encoding": "lossless_shared_json_v4", "source_prefixes": {"A": "literal"}}
    frozen = canonical(packet)
    doc = json.loads(render_response_context(packet, share_source_paths=True))
    assert list(doc["source_prefixes"].values()) == [prefix]
    assert canonical(decode_response_context(doc)) == canonical(packet) == frozen


def test_prefix_wrapper_preserves_reserved_literals_and_nested_references():
    packet = comparison()
    packet["context_encoding"] = "lossless_shared_json_v4"
    packet["$literal"] = {"source_prefixes": {"A": "not an abbreviation"}}
    packet["mixed"] = [{"other": k, "value" * 40: "A/8"} for k in range(40)] + [{"odd": None}]
    frozen = canonical(packet)
    doc = json.loads(render_response_context(packet, share_source_paths=True))
    assert "source_prefixes" in doc
    assert canonical(decode_response_context(doc)) == frozen
    assert canonical(decode_response_context(json.loads(render_response_context(packet)))) == frozen
