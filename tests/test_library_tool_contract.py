"""Keep the model-facing filter contract in sync with the underlying index."""
import pytest
from jsonschema import Draft7Validator

from agents import _build_function_schema
from aso_agents import shortlist_exploration as exploration
from aso_agents.shortlist_query import CandidateIndex, attribute_id


def tools():
    rows = {key: {"eligible": True, "identity": [key], "overview": [{"context": 0}], "facts": {
        "/contexts/0/candidate_assessment/selection_eligible": True,
        "/contexts/0/measurement": amount}} for key, amount in (("x", 0), ("y", None))}
    index = CandidateIndex(rows)
    records = []
    handles = {f._tool_name: f for f in exploration._tools(index, records, lambda: None)}
    field = attribute_id("/contexts/[]/measurement")
    query = {"input_sets": ["all"], "combine": "union", "predicates": [
        {"field_id": field, "scope_ids": [], "operator": "exists", "value": True,
         "aggregation": "any", "missing": "exclude"}], "join": "all", "context_policy": "any",
        "rationale": "Find measured rows.", "offset": 0, "limit": 4, "order_by": []}
    return index, records, handles, query


def validator(tool):
    schema = _build_function_schema(tool)["parameters"]
    Draft7Validator.check_schema(schema)
    return Draft7Validator(schema)


@pytest.mark.parametrize("combine", ["intersection", "union", "difference"])
def test_first_query_requires_an_explicit_starting_set(combine):
    index, records, handles, query = tools()
    tool = handles["filter_candidates"]
    query.update(input_sets=[], combine=combine)
    assert not validator(tool).is_valid({"query": query})
    result = tool(query)
    assert "input_sets" in str(result) and '["all"]' in str(result["corrections"][0])
    assert records[-1]["query"] == query and records[-1]["outcome"] == "error"
    assert not index.operations and set(index.sets) == {"all"}
    assert '["all"]' in _build_function_schema(tool)["description"]


@pytest.mark.parametrize("value", [None, 0, 1, "true", [], [False]])
def test_exists_requires_a_boolean_before_executing_any_filter(value):
    index, records, handles, query = tools()
    query["predicates"][0]["value"] = value
    tool = handles["filter_candidates"]
    assert not validator(tool).is_valid({"query": query})
    reply = tool(query)
    assert "true or false" in str(reply["corrections"])
    assert records[-1]["outcome"] == "error" and index.operations == []


def test_valid_existence_and_ordered_set_queries_retain_zero_and_absence():
    index, records, handles, query = tools()
    tool = handles["filter_candidates"]
    for flag, expected in [(True, ["x"]), (False, ["y"])]:
        query["predicates"][0]["value"] = flag
        assert validator(tool).is_valid({"query": query})
        group = tool(query)
        assert group["candidate_ids"] == expected
        narrowed = dict(query, input_sets=[group["set_id"]], predicates=[])
        assert validator(tool).is_valid({"query": narrowed})
        assert tool(narrowed)["candidate_ids"] == expected
    assert all(r["outcome"] == "success" for r in records)


def test_attribute_ids_are_copied_whole_and_requester_can_recover_them():
    index, records, handles, query = tools()
    field = query["predicates"][0]["field_id"]
    tool = handles["compare_candidates"]
    compare = {"candidate_ids": ["x"], "field_ids": [field[:6]], "limit": 1, "offset": 0}
    assert not validator(tool).is_valid({"query": compare})
    result = tool(compare)
    assert "survey_candidates" in str(result["corrections"])
    assert not index.compared_ids
    compare["field_ids"] = [field]
    assert validator(tool).is_valid({"query": compare})
    assert "error" not in tool(compare)
    assert [r["outcome"] for r in records] == ["error", "success"]


@pytest.mark.parametrize("provider,field", [("openrouter", "parameters"), ("anthropic", "input_schema")])
def test_provider_requests_retain_query_validation_without_credentials(provider, field):
    from aso_agents.llm_provider import get_provider_config, prepare_responses_payload

    _, _, handles, query = tools()
    schema = _build_function_schema(handles["filter_candidates"])
    config = get_provider_config({"ASO_LLM_PROVIDER": provider}, require_credentials=False)
    prepared, _ = prepare_responses_payload(
        {"model": "modal-default", "input": "Validate an offline query.", "max_output_tokens": 8192,
         "tools": [schema]}, config)
    tool, = prepared["tools"]
    assert tool[field] == schema["parameters"]
    check = Draft7Validator(tool[field])
    assert check.is_valid({"query": query})
    assert not check.is_valid({"query": dict(query, input_sets=[])})
    for agg in ("min", "max"):
        rule = dict(query["predicates"][0], aggregation=agg)
        assert not check.is_valid({"query": dict(query, predicates=[rule])})
        assert check.is_valid({"query": dict(query, predicates=[dict(rule, operator="gte", value=0)])})
    query["predicates"][0]["value"] = None
    assert not check.is_valid({"query": query})


@pytest.mark.parametrize("bad", [{"aggregation": "min"}, {"aggregation": "max"}, {"missing": "only"}])
def test_invalid_presence_checks_explain_how_to_choose_and_do_not_create_empty_sets(bad):
    index, records, handles, query = tools()
    tool = handles["filter_candidates"]
    predicate = query["predicates"][0]
    predicate.update(bad)
    assert not validator(tool).is_valid({"query": query})
    reply = tool(query)
    assert "/predicates/0" in reply["corrections"][0]
    assert "any" in reply["corrections"][0] and "all" in reply["corrections"][0]
    assert "exists=false" in reply["corrections"][0]
    with pytest.raises(ValueError, match="aggregation any"):
        index.filter(**query)
    assert not index.operations and set(index.sets) == {"all"}
    predicate.update(aggregation="any", missing="exclude")
    assert tool(query)["candidate_ids"] == ["x"]
    predicate.update(value=False, aggregation="all")
    assert tool(query)["candidate_ids"] == ["y"]
    assert [r["outcome"] for r in records] == ["error", "success", "success"]
