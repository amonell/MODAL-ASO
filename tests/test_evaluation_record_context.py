"""Use column sharing only when a large evidence request becomes materially smaller."""
from copy import deepcopy
import asyncio
import json
from types import SimpleNamespace

import pytest
from aso_agents import response_context as rc
from aso_agents.response_artifacts import implementation_identity
from aso_agents.response_records import RECORD_ENCODING, compact_records


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def panel(n=1200):
    return {
        "task_type": "evaluate_existing_aso_set",
        "evaluation_summary": {
            "provided_asos": [
                {
                    "input_row_id": f"obs/{i}",
                    "reference": "same explicit reference across records",
                    "identity": {
                        "reference_position_first_coordinate": i,
                        "reference_position_last_coordinate": i + 9,
                        "reference_version_status_for_this_observation": "known",
                        "alignment_has_measured_overlapping_windows": i % 3 == 0,
                        "scope_of_count_for_this_observation": ["A", None, "β"][i % 3],
                    },
                    "value": [False, 0, 0.0, -0.0, True, 1, 1.0, None, "0"][i % 9],
                    "description": "αβδ" * 50,
                    "citation": "{{record-" + str(i) + "}}",
                }
                for i in range(n)
            ]
        },
    }


def rows(x):
    return x["evaluation_summary"]["provided_asos"]


def view(source):
    return compact_records(rc.encode_response_context(source))


def assert_matching(source):
    original = canonical(source)
    doc = view(source)
    assert canonical(rc.decode_response_context(json.loads(json.dumps(doc)))) == original
    assert canonical(source) == original
    return doc


def test_roundtrip_and_size_on_large_evaluation():
    source = panel()
    previous = rc.render_response_context(source)
    new = rc.render_response_context(source, share_records=True)
    assert len(new.encode()) < len(previous.encode()) * 0.75
    doc = json.loads(new)
    assert doc["context_encoding"] == RECORD_ENCODING and "$record" in new
    table = rows(doc["context"])["$table"]
    assert "reference" in table["common"] and "value" in table["columns"]
    assert len(table["rows"]) == len(rows(source))
    assert all(
        canonical(rc.decode_response_context(json.loads(text))) == canonical(source)
        for text in (new, previous)
    )
    assert rc.render_response_context(source) == previous
    assert rc.render_response_context(source, share_records=True) == new
    assert "response_records.py" in implementation_identity()


def test_keys_can_be_absent_or_present_with_a_null():
    source = panel(30)
    for i, r in enumerate(rows(source)):
        if i < 10:
            r["extra"] = None
        if 10 <= i < 20:
            r["identity"]["different"] = "α"
    doc = assert_matching(source)
    assert "$concat" in rows(doc["context"])
    back = rows(rc.decode_response_context(doc))
    assert "extra" in back[9] and "extra" not in back[10]
    assert "different" in back[19]["identity"] and "different" not in back[20]["identity"]


def test_repeated_rows_and_local_pointers_are_independent_values():
    source = panel(40)
    entry = deepcopy(rows(source)[0])
    for i in range(40):
        rows(source)[i] = deepcopy(entry)
    source["also"] = deepcopy(rows(source))
    doc = assert_matching(source)
    result = rc.decode_response_context(doc)
    assert len(rows(result)) == 40
    rows(result)[0]["identity"].clear()
    assert rows(result)[1] == result["also"][0] == entry


@pytest.mark.parametrize("marker", ["$table", "$ref", "$literal", "$concat", "$record"])
def test_literal_marker_keys_do_not_acquire_operator_meaning(marker):
    data = panel(60)
    data["user_text"] = {marker: [{"$ref": "#/shared_values/E00001"}, None]}
    data["another"] = {"$literal": {marker: "inert value"}}
    doc = assert_matching(data)
    if marker == "$record":
        assert doc == rc.encode_response_context(data)
    else:
        assert doc["context_encoding"] == RECORD_ENCODING


@pytest.mark.parametrize(
    "original", [True, 1, 1.0, False, 0, 0.0, -0.0, None, "0", ["x"], {"x": []}, []]
)
def test_last_value_is_never_coerced_to_the_common_column(original):
    source = panel(55)
    for i, row in enumerate(rows(source)):
        row["varying"] = 0.0 if i < 54 else original
    doc = assert_matching(source)
    common = rows(doc["context"])["$table"].get("common", {})
    assert ("varying" in common) == (canonical(original) == "0.0")


@pytest.mark.parametrize(
    "record", [[], ["Q"], ["X", 1, 2], ["Q", 1], ["Q", 1, 2, 3], ["Q", 1, 2, 3, 4], 42, [{}]]
)
def test_malformed_width_and_unknown_record_names_fail_closed(record):
    doc = {
        "context_encoding": RECORD_ENCODING,
        "record_columns": {"Q": ["a", "b"]},
        "shared_values": {},
        "context": {"$record": record},
    }
    with pytest.raises(ValueError):
        rc.decode_response_context(doc)


@pytest.mark.parametrize("names", [[], ["a", "a"], ["a", None], ["a", "$ref"], ["$literal", "x"], True])
def test_no_forged_columns(names):
    doc = {
        "context_encoding": RECORD_ENCODING,
        "record_columns": {"Q": names},
        "shared_values": {},
        "context": {"$record": ["Q", 1, 2]},
    }
    with pytest.raises(ValueError):
        rc.decode_response_context(doc)


@pytest.mark.parametrize("common", [42, [], None, {"id": None}, {"z": {"$ref": "https://invalid.test"}}])
def test_common_table_columns_cannot_conflict_or_reference_remote_data(common):
    doc = {
        "context_encoding": RECORD_ENCODING,
        "shared_values": {},
        "context": {"$table": {"columns": ["id"], "common": common, "rows": [[1], [2]]}},
    }
    with pytest.raises(ValueError):
        rc.decode_response_context(doc)


def test_literal_encoding_version_and_old_markers_remain_readable():
    source = {"context_encoding": RECORD_ENCODING, "$record": ["Q", 1, 2]}
    assert rc.decode_response_context(json.loads(rc.render_response_context(source))) == source
    for version in (rc.ENCODING, rc.SEGMENTED_ENCODING):
        assert rc.decode_response_context(
            {"context_encoding": version, "shared_values": {}, "context": {"$record": ["Q", 1, 2]}}
        ) == {"$record": ["Q", 1, 2]}


def test_small_inputs_and_batch_planning_are_unchanged():
    for data in (panel(3), panel(90), {"x": "n" * 241000}):
        assert rc.render_response_context(data, share_records=True) == rc.render_response_context(data)
    large = panel(900)
    assert rc.render_response_context(
        large, group_mixed=False, share_records=True
    ) == rc.render_response_context(large, group_mixed=False)


def test_bad_local_ref_in_an_encoded_record_fails():
    doc = {
        "context_encoding": RECORD_ENCODING,
        "record_columns": {"Q": ["one", "two"]},
        "shared_values": {"R": {"$record": ["Q", 1, {"$ref": "#/shared_values/R"}]}},
        "context": {"$ref": "#/shared_values/R"},
    }
    with pytest.raises(ValueError, match="Cyclic"):
        rc.decode_response_context(doc)


def test_composer_and_reviewer_receive_the_same_original_record(monkeypatch):
    from aso_agents import pipeline_tools
    from aso_agents.workbench_response_agent import (
        workbench_response_agent,
        evaluation_evidence_audit_agent,
    )
    from test_evaluation_response_batches import answer, panel as observation_panel

    payload = observation_panel(1)
    payload["evidence_samples"] = rows(panel(1400))
    before = canonical(payload)
    calls = []

    async def receive(agent, **kwargs):
        document = json.loads(kwargs["input"])
        assert document["context_encoding"] == RECORD_ENCODING
        sent = rc.decode_response_context(document)
        if agent.name == workbench_response_agent.name:
            sent.pop("output_schema", None)
            assert canonical(sent) == before
            response = answer(rows(sent)[0])
        else:
            assert agent.name == evaluation_evidence_audit_agent.name
            assert canonical(sent["source"]) == before
            assert sent["draft_response"]["evaluation_assessments"][0]["input_row_id"] == "row_0"
            response = {"findings": []}
        calls.append(agent.name)
        return SimpleNamespace(final_output=json.dumps(response))

    monkeypatch.setattr(pipeline_tools.Runner, "run", receive)
    result = asyncio.run(pipeline_tools._compose_workbench_response_batch(payload))
    assert (
        canonical(payload) == before and result["evaluation_assessments"][0]["input_row_id"] == "row_0"
    )
    assert calls == [workbench_response_agent.name, evaluation_evidence_audit_agent.name]
