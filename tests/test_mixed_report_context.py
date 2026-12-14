"""Keep ordered input records and their exact fields across report encodings."""
from copy import deepcopy
import json

import pytest

from aso_agents.response_context import (
    ENCODING, SEGMENTED_ENCODING, decode_response_context, encode_response_context,
    evaluation_response_batches, render_response_context,
)


def _records():
    rows = []
    for i in range(210):
        # Include several isolated irregular rows between the two large tables.
        d = {"ordinal": i, "explicit_null": None, "measured_zero": 0,
             "retained_measurement_annotation": "unicode 雪", "row_was_measured": False,
             "local_citation_identifier": f"r{i:04d}", "note": "duplicate citation context "*6}
        if i < 80:
            d['left_only'] = []
        elif i < 85:
            d[f'field_{i}'] = True
        else:
            d['right_only'] = "0"
        if i % 2:
            d = dict(reversed(d.items()))
        rows.append(d)
    return rows


def _canonical(o):
    return json.dumps(o, ensure_ascii=False, sort_keys=True, allow_nan=False)


def test_mixed_records_use_own_columns_and_keep_ordinal_null_absence_and_type():
    source = {"items": _records()}
    frozen = _canonical(source)
    previous = render_response_context(source, group_mixed=False)
    new = render_response_context(source)
    assert len(new.encode()) < len(previous.encode())
    doc = json.loads(new)
    assert doc["context_encoding"] == SEGMENTED_ENCODING
    assert "$concat" in doc["decoding"]
    first, plain, last = doc["context"]["items"]["$concat"]
    assert len(first["$table"]["rows"]) == 80
    assert len(plain) == 5 and plain[0]["ordinal"] == 80
    assert len(last["$table"]["rows"]) == 125
    assert 'right_only' not in first["$table"]["columns"] and 'left_only' not in last["$table"]["columns"]
    assert _canonical(decode_response_context(doc)) == frozen == _canonical(source)
    assert _canonical(decode_response_context(json.loads(previous))) == frozen


def test_marker_lookalikes_do_not_expand_when_supplied_as_data():
    source = {"data": _records(), "literal": {"$concat": [[True, False], ["abc"]]},
              "citation": {"$ref": "#/shared_values/E00001"}, "plain": {"$table": 101}}
    doc = encode_response_context(source)
    assert doc["context_encoding"] == SEGMENTED_ENCODING
    assert _canonical(decode_response_context(doc)) == _canonical(source)


def test_repeated_whole_parent_still_decodes_when_shared_value_contains_segments():
    records = _records()
    doc = encode_response_context({"one": records, "two": deepcopy(records)})
    assert doc["context"]["one"] == doc["context"]["two"] == {"$ref":"#/shared_values/E00001"}
    assert "$concat" in doc["shared_values"]["E00001"]
    assert _canonical(decode_response_context(doc)["two"]) == _canonical(records)


def test_legacy_dollar_concat_is_ordinary_data_and_small_runs_do_not_opt_in():
    original = {"$concat": ["string", 4]}
    old = {"context_encoding": ENCODING, "shared_values": {}, "context": original}
    assert decode_response_context(old) == original
    tiny = [{"a": 3}, {"a": 4}, {"b": 0}]
    assert render_response_context(tiny) == json.dumps(tiny, separators=(',', ':'))
    assert encode_response_context(tiny)["context_encoding"] == ENCODING


@pytest.mark.parametrize("version", [ENCODING, SEGMENTED_ENCODING])
def test_small_literal_encoding_envelope_cannot_be_mistaken_for_internal_data(version):
    raw = {"context_encoding": version, "context": {"$ref": "#/shared_values/X"}, "shared_values": {}}
    assert decode_response_context(json.loads(render_response_context(raw))) == raw


@pytest.mark.parametrize("parts", [None, [], 0, "string", [{}], [{"$ref":"#/shared_values/X"}],
                                   [{"$table":{"columns":["a"],"rows":[[]]}}]])
def test_invalid_segments_are_rejected(parts):
    doc = {"context_encoding": SEGMENTED_ENCODING, "context":{"$concat": parts}, "shared_values":{}}
    with pytest.raises(ValueError):
        decode_response_context(doc)


def test_rectangular_and_plain_records_remain_unchanged():
    for records in (_records()[:80], _records()[85:], [0, None, [], False, {"x": "a"}]):
        assert render_response_context(records) == render_response_context(records, group_mixed=False)


def test_smaller_encoding_does_not_shift_panel_batch_boundaries():
    raw = {"task_type": "evaluate_existing_aso_set",
           "evaluation_summary": {"provided_asos": [{"input_row_id":"row1","observations":_records()},
                                                     {"input_row_id":"row2"}]}}
    old = len(render_response_context(raw, group_mixed=False).encode())
    new = len(render_response_context(raw).encode())
    assert new < old
    batches = evaluation_response_batches(raw, target_context_bytes=(old+new)//2)
    assert [p["evaluation_summary"]["provided_asos"][0]["input_row_id"] for p in batches] == ["row1","row2"]
