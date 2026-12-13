from copy import deepcopy
import json

import jsonschema
import pytest

from aso_agents.schema_prompt import compact_audit_input, compact_schema_for_prompt
from aso_agents import llm_provider


def edit_choices():
    def branch(op, path, value):
        return {
            "type": "object", "additionalProperties": False,
            "properties": {
                "op": {"const": op}, "path": {"const": path}, "value": {"type": value},
                "source": {"enum": ["first", "second"]}, "reason": {"type": "string"},
            },
            "required": ["op", "path", "value", "source"],
        }
    return {"anyOf": [branch("add", "/first", "string"), branch("replace", "/second", "number"),
                      branch("remove", "/third", "null")]}


def test_factored_alternatives_do_not_mix_fields_or_weaken_validation():
    from itertools import product
    original = edit_choices()
    before = deepcopy(original)
    compact = compact_schema_for_prompt(original, share_choices=True)
    assert original == before and len(json.dumps(compact)) < len(json.dumps(before))
    initial, final = (jsonschema.Draft202012Validator(x) for x in (original, compact))
    for op, path, value, source in product(("add", "replace", "remove"), ("/first", "/second", "/third"),
                                           ("text", 1, None, True), ("first", "second", "invalid")):
        sample = dict(op=op, path=path, value=value, source=source)
        missing = {k: v for k, v in sample.items() if k != "value"}
        for row in (sample, missing, dict(sample, unknown="field"), dict(sample, reason=1)):
            assert initial.is_valid(row) == final.is_valid(row)
    for row in ([], None, 42, True):
        assert not final.is_valid(row)


@pytest.mark.parametrize("change", ["keys", "required", "open", "reference", "literal"])
def test_factoring_leaves_unsafe_or_non_schema_locations_alone(change):
    schema = edit_choices()
    first = schema["anyOf"][0]
    if change == "keys":
        first["properties"].pop("reason")
    elif change == "required":
        first["required"].append("reason")
    elif change == "open":
        first["additionalProperties"] = True
    elif change == "reference":
        first["properties"]["reason"] = {"$ref": "#/$defs/reason"}
    elif change == "literal":
        schema = {"const": schema}
    assert compact_schema_for_prompt(schema, share_choices=True) == schema


def test_shared_closed_records_round_trip_with_nested_enums_and_literal_aliases():
    label = {"type": "string", "enum": [f"label_{i}" for i in range(90)]}
    field = {"type": "object", "additionalProperties": False, "required": ["label"],
             "properties": {"label": label, "source": {"type": "string", "minLength": 4}}}
    record = {"type": "object", "additionalProperties": False, "required": ["evidence"],
              "properties": {"evidence": field, "items": {"type": "array", "items": field}}}
    original = {"type": "object", "required": ["x", "y"], "additionalProperties": False,
                "properties": {"x": record, "y": record}, "examples": [record]}
    before = deepcopy(original)
    schema = compact_schema_for_prompt(original, share_choices=True)
    assert original == before and schema["examples"] == original["examples"]
    assert len(json.dumps(schema)) < len(json.dumps(original))
    assert sum(k.startswith("shared_object_") for k in schema["$defs"]) == 2

    def expand(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return expand(schema["$defs"][node["$ref"].split("/")[-1]])
            return {k: expand(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [expand(v) for v in node]
        return node

    assert expand(schema) == original
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    good = {"evidence": {"label": "label_12"}}
    assert validator.is_valid({"x": good, "y": good})
    for invalid in ({"label": "other"}, {"label": "label_12", "source": "a"},
                    {"label": "label_12", "extra": 1}, {}, 2, None):
        assert not validator.is_valid({"x": good, "y": {"evidence": invalid}})
        assert not validator.is_valid({"x": dict(good, items=[invalid]), "y": good})


def test_closed_record_sharing_keeps_variants_and_preexisting_scopes_separate():
    nested = {"type": "object", "additionalProperties": False, "required": ["name"],
              "properties": {"name": {"type": "string", "description": "only this property " * 20}}}
    other = dict(nested, required=[])
    schema = {"properties": {"a": nested, "b": nested, "c": other}}
    compact = compact_schema_for_prompt(schema, share_choices=True)
    assert compact["properties"]["a"] == compact["properties"]["b"]
    assert compact["properties"]["c"] == other
    assert compact_schema_for_prompt(schema) == schema
    nested["$id"] = "https://example.invalid/isolated"
    assert compact_schema_for_prompt(schema, share_choices=True) == schema


@pytest.mark.parametrize("indent", [None, 2])
def test_audit_compaction_preserves_exact_evidence_and_retry_prefix(indent):
    data = {"current_request_envelope": {"name": "λ\n  requested spelling  ", "number": 43.5},
            "evidence_sources": ["{'input': 'quoted'}", "x\n\n  y"]}
    prefix = "Validation notes\n\nOriginal prompt\n\n"
    text = prefix + json.dumps(data, ensure_ascii=False, indent=indent)
    compact = compact_audit_input(text)
    assert len(compact) < len(text)
    assert compact.startswith(prefix) and json.loads(compact[len(prefix):]) == data
    assert compact_audit_input(compact) == compact
    for raw in (text + "\n", prefix + "{\ninvalid", prefix + json.dumps({"other": "text"}, indent=2),
                prefix + '{"evidence_sources": [], "current_request_envelope": NaN}',
                prefix + '{"evidence_sources": [], "current_request_envelope": {}, "evidence_sources": [1]}'):
        assert compact_audit_input(raw) == raw


@pytest.mark.parametrize("form", ["text", "message", "parts"])
def test_live_audit_shape_compacts_identically_for_both_providers(form):
    from aso_agents.anthropic_messages import prepare_messages
    from aso_agents.model_defaults import DEFAULT_ANTHROPIC_MODEL
    data = {"evidence_sources": [{"evidence_id": "request", "text": 'x:  4   λ\n\n{"a": 2}',
             "evidence_quote_spans": [{"span_id": "request.span.0", "text": "x:  4   λ"}]}],
            "current_request_envelope": {"tasks": [{"path": "/escaped~1key", "result": None}]}}
    prefix = "Check every quote.\n\n"
    prompt = prefix + json.dumps(data, ensure_ascii=False)
    expected = prefix + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    content = prompt if form == "message" else [{"type": "input_text", "text": prompt}]
    items = prompt if form == "text" else [{"role": "user", "content": content}]
    payload = {"model": "modal-default", "input": items, "text": {"format": {
        "type": "json_schema", "name": "aso_goal_contract_audit_evidence_bound", "schema": edit_choices()}}}
    original = deepcopy(payload)
    config = llm_provider.get_provider_config({"OPENROUTER_MODEL": "deepseek/deepseek-v4.1-flash-1017"},
                                              require_credentials=False)
    deepseek, _ = llm_provider.prepare_responses_payload(payload, config)
    wire = deepseek["input"][-1]["content"]
    assert (wire if isinstance(wire, str) else wire[0]["text"]) == expected
    anthropic = llm_provider.get_provider_config({"ASO_LLM_PROVIDER": "anthropic"}, require_credentials=False)
    claude = prepare_messages({**payload, "model": DEFAULT_ANTHROPIC_MODEL}, anthropic)
    assert claude["messages"][-1]["content"][0]["text"] == expected
    assert payload == original


def test_only_deepseek_goal_audit_uses_factored_choices():
    schema = edit_choices()
    payload = {"model": "modal-default", "input": "Request",
               "text": {"format": {"type": "json_schema", "name": "aso_goal_contract_audit_evidence_bound",
                                   "schema": schema}}}
    for model, factor in (("deepseek/deepseek-v4.1-flash-1017", True), ("vendor/other", False)):
        config = llm_provider.get_provider_config({"OPENROUTER_MODEL": model}, require_credentials=False)
        prepared, _ = llm_provider.prepare_responses_payload(payload, config)
        represented = json.loads(prepared["input"][0]["content"][0]["text"].splitlines()[-1])
        assert represented == compact_schema_for_prompt(schema, share_choices=factor)
    assert payload["text"]["format"]["schema"] == edit_choices()


def repeated_schema():
    choices = [f"source_{index:04d}_evidence_span" for index in range(250)]
    return {"type": "object", "additionalProperties": False,
            "required": ["first", "second"],
            "properties": {name: {"type": "string", "enum": choices}
                           for name in ["first", "second", "optional"]}}


def test_repeated_enum_preserves_validation_and_every_value():
    source = repeated_schema()
    original = deepcopy(source)
    compact = compact_schema_for_prompt(source)
    assert source == original
    assert len(json.dumps(compact)) < len(json.dumps(source)) / 2
    original_validator = jsonschema.Draft202012Validator(source)
    compact_validator = jsonschema.Draft202012Validator(compact)
    for value in source["properties"]["first"]["enum"]:
        instance = {"first": value, "second": value}
        assert original_validator.is_valid(instance)
        assert compact_validator.is_valid(instance)
    for instance in [{}, {"first": "invented", "second": "invented"},
                     {"first": 0, "second": None},
                     {"first": "source_0000_evidence_span", "second": "source_0000_evidence_span", "extra": 1}]:
        assert original_validator.is_valid(instance) is False
        assert compact_validator.is_valid(instance) is False


def test_literal_enum_const_and_example_data_are_not_rewritten():
    literal = repeated_schema()["properties"]["first"]
    source = repeated_schema()
    source["properties"]["literal"] = {"const": literal}
    source["examples"] = [literal, literal]
    compact = compact_schema_for_prompt(source)
    assert compact["properties"]["literal"] == {"const": literal}
    assert compact["examples"] == [literal, literal]


@pytest.mark.parametrize("key,value", [
    ("$ref", "#/$defs/item"), ("$id", "https://example.invalid/nested"),
    ("id", "nested"), ("$anchor", "local"), ("$dynamicRef", "#local"),
])
def test_reference_and_resource_scopes_remain_unchanged(key, value):
    source = repeated_schema()
    source["properties"]["nested"] = {key: value}
    assert compact_schema_for_prompt(source) == source


def test_existing_definitions_and_name_collisions_are_preserved():
    source = repeated_schema()
    first = compact_schema_for_prompt(source)
    name = next(iter(first["$defs"]))
    source["$defs"] = {name: {"type": "integer"}}
    compact = compact_schema_for_prompt(source)
    assert compact["$defs"][name] == {"type": "integer"}
    assert len(compact["$defs"]) == 2
    assert compact["properties"]["first"]["$ref"] != "#/$defs/" + name


def test_small_schemas_and_one_off_enums_stay_inline():
    for source in [{"properties": {"a": {"type": "string", "enum": ["yes", "no"]},
                                    "b": {"type": "string", "enum": ["yes", "no"]}}},
                   {"type": "string", "enum": [str(i) for i in range(1000)]}]:
        assert compact_schema_for_prompt(source) == source


def test_nested_union_and_array_validation_is_preserved():
    repeated = repeated_schema()
    source = {"anyOf": [{"type": "array", "items": repeated}, {"type": "null"}]}
    compact = compact_schema_for_prompt(source)
    assert compact != source
    for instance in [None, [], [{"first": "source_0000_evidence_span", "second": "source_0001_evidence_span"}],
                     [{"first": "unknown", "second": "unknown"}], "invalid"]:
        assert jsonschema.Draft202012Validator(source).is_valid(instance) == jsonschema.Draft202012Validator(compact).is_valid(instance)


def test_provider_prompt_shares_values_without_mutating_request_or_hosted_schema():
    source = repeated_schema()
    payload = {
        "model": "gpt-5.2-2025-12-11",
        "input": [{"role": "user", "content": "Return the requested records."}],
        "text": {"format": {"type": "json_schema", "name": "evidence_contract",
                            "strict": True, "schema": source}},
    }
    original = deepcopy(payload)
    config = llm_provider.get_provider_config(
        {"ASO_LLM_PROVIDER": "openrouter"}, require_credentials=False,
    )
    prepared, _ = llm_provider.prepare_responses_payload(payload, config)
    assert payload == original
    assert prepared["text"]["format"] == {"type": "json_object"}
    assert prepared["input"][1:] == original["input"]
    instruction = prepared["input"][0]["content"][0]["text"]
    prompt_schema = json.loads(instruction.split("Schema name: evidence_contract\n", 1)[1])
    assert len(json.dumps(prompt_schema)) < len(json.dumps(source)) / 2
    for value in source["properties"]["first"]["enum"]:
        assert jsonschema.Draft202012Validator(prompt_schema).is_valid(
            {"first": value, "second": value}
        )
    assert not jsonschema.Draft202012Validator(prompt_schema).is_valid(
        {"first": "invented", "second": "invented"}
    )
    hosted = llm_provider.get_provider_config(
        {"ASO_LLM_PROVIDER": "openrouter", "OPENROUTER_STRUCTURED_OUTPUT_MODE": "json_schema"},
        require_credentials=False,
    )
    hosted_payload, _ = llm_provider.prepare_responses_payload(payload, hosted)
    assert hosted_payload["input"] == original["input"]
    assert "$defs" not in hosted_payload["text"]["format"]["schema"]
    assert hosted_payload["text"]["format"]["schema"]["properties"]["first"]["enum"] == source["properties"]["first"]["enum"]
