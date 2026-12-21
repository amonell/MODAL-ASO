"""Keep review evidence and submitted claims intact through the final model request."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agents import Runner
from aso_agents import shortlist_review as review
from aso_agents import shortlist_paging as paging
from aso_agents.response_context import ENCODING, decode_response_context
from aso_agents.shortlist_evidence import compact_screening_rows

REAL_MODEL_CALL = review._model_call


@pytest.mark.parametrize("kind", ["evidence", "evidence_audit"])
@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
@pytest.mark.parametrize("large", [False, True])
def test_source_pages_retain_every_record_and_their_original_coordinates(
        kind, provider, large, monkeypatch):
    sent = []

    def reply(agent, input, **kwargs):
        sent.append((agent.instructions, input))
        return SimpleNamespace(final_output="{}", responses=[])

    monkeypatch.setattr(Runner, "_run_sync", reply)
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    records = [
        {"id": 100 + i, "path": f"/contexts/3/name~1x/~0/{i}", "kind": "fact_bundle",
         "value": {"source": "Original record α\t" * 14, "measured": [None, 0, False][i % 3]}}
        for i in range(180 if large else 3)
    ]
    records.extend([
        {"id": 345, "path": "/contexts/4/description", "kind": "string_slice",
         "start": 30, "stop": 34, "total": 35, "value": "test"},
        {"id": 347, "path": "/contexts/5", "kind": "value", "value": {"$ref": "#/shared_values/E00001"}},
    ])
    data = {"goal": {"request": "Check every record"}, "records": records}
    if kind == "evidence":
        data.update(molecule={"id": "A"}, selection_limit=3,
                    review_scope={"phase": "source", "page": 2, "pages": 3})
        schema = deepcopy(paging.SCHEMA)
    else:
        data.update(candidate_id="A", draft={"why_chosen": "Check record 100."},
                    page=2, page_count=3, record_count=len(records))
        schema = deepcopy(paging.AUDIT_SCHEMA)
    schema["properties"]["reviewed_count"] = {"type": "integer", "enum": [len(records)]}
    payload = {**data, "output_schema": schema, "_generation_token_budget": 8192}
    original = deepcopy(payload)
    REAL_MODEL_CALL(kind, payload, schema)
    assert payload == original
    (instructions, message), = sent
    assert instructions == review._request_instructions(kind, payload)
    plain = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    doc = json.loads(message)
    if large:
        assert ENCODING in instructions and "$table" in instructions and "$literal" in instructions
        assert len(message.encode()) < len(plain.encode()) // 2
        doc = decode_response_context(doc)
    else:
        assert "context_encoding" not in doc
    wire_schema = doc.pop("output_schema")
    assert wire_schema["properties"]["reviewed_count"] == {"type": "integer", "enum": [len(records)]}
    if kind == "evidence_audit":
        assert "selection_impact" in wire_schema["properties"]["issues"]["items"]["required"]
    assert json.dumps(doc, sort_keys=True) == json.dumps(data, sort_keys=True)
    assert [record["id"] for record in doc["records"]] == [record["id"] for record in records]
    assert "_generation_token_budget" not in doc


@pytest.mark.parametrize("kind", ["select", "explain", "repair", "audit"])
@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
def test_large_review_context_keeps_all_facts_and_citations(kind, provider, monkeypatch):
    seen = []

    def reply(agent, input, **kwargs):
        seen.append((agent.instructions, input))
        return SimpleNamespace(final_output="{}", responses=[])

    monkeypatch.setattr(Runner, "_run_sync", reply)
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    rows = [
        {"id": str(i), "values": {"reported value": None if i % 2 else 0, "group": i % 3}}
        for i in range(24)
    ]
    exons = [{"ordinal": i, "unabridged field": "retained reference metadata\t" * 8} for i in range(200)]
    payload = {
        "goal": {"selected_references": {"ref": exons}, "exon_identity": deepcopy(exons)},
        "evidence": {"ids": [r["id"] for r in rows], "rows": rows, "reading_guide": "Read all rows."},
        "draft": {"paths": ["/contexts/0/a", "/contexts/0/a~1b"], "literal": {"$ref": "quoted"}},
        "_generation_token_budget": 8192,
    }
    original = deepcopy(payload)
    schema = review.AUDIT_SCHEMA if kind == "audit" else {}
    REAL_MODEL_CALL(kind, payload, schema)
    assert payload == original
    (instructions, transmitted), = seen
    assert instructions == review._request_instructions(kind, original)
    # The writer needs the evidence rule even when no score guide applies.
    # Selection and independent review must still get the unmodified rubric.
    if kind in {"explain", "repair"}:
        assert instructions.startswith(review._instructions(kind))
        assert instructions.count("A difference in overlap alone establishes placement.") == 1
        assert "which consequence remains uncertain" in instructions
        assert "expression alone" not in instructions
    else:
        assert instructions == review._instructions(kind)
    assert ENCODING in instructions
    assert len(transmitted.encode()) < len(json.dumps(original).encode()) // 2
    decoded = decode_response_context(json.loads(transmitted))
    assert decoded["goal"] == original["goal"] and decoded["draft"] == original["draft"]
    expected = compact_screening_rows(original["evidence"]) if kind in {"select", "audit"} else original["evidence"]
    assert decoded["evidence"] == expected
    assert "_generation_token_budget" not in decoded
    if kind == "audit":
        assert decoded["output_schema"]["required"] == list(schema["properties"])
        assert "selection_impact" in decoded["output_schema"]["properties"]["issues"]["items"]["required"]
        comparisons = decoded["output_schema"]["properties"]["quantitative_comparisons"]["items"]
        assert {"source_candidate_id", "candidate_id"} <= set(comparisons["required"])


@pytest.mark.parametrize("kind", ["explain", "repair", "audit"])
def test_explanation_and_review_share_the_same_scope_for_coverage(kind):
    text = review._instructions(kind)
    assert "A catalog match count alone" in text
    assert "requested coverage or preservation" in text
    assert "measurement tied to the requested outcome" in text


@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
@pytest.mark.parametrize("compressed", [False, True])
def test_sibling_audits_share_identical_evidence_before_scope(provider, compressed, monkeypatch):
    """Sibling auditors must see the complete, stable panel before their own claims."""
    seen = []

    def reply(agent, input, **kwargs):
        seen.append((agent, input))
        return SimpleNamespace(final_output="{}", responses=[])

    monkeypatch.setattr(Runner, "_run_sync", reply)
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    evidence = {"ids": ["first", "second"], "facts": [
        {"missing": None, "sequence_number": index, "record": "reference." * 30}
        for index in range(150 if compressed else 3)]}
    for key in evidence["ids"]:
        data = {"goal": {"target": "source"}, "selected_ids": [key],
                "complete_panel": {"panel_order": evidence["ids"]}, "evidence": evidence,
                "draft": {"observations": ["first", "second"]},
                "cited_measurements": [{"key": key, "value": 0}],
                "numeric_comparisons": [{"rank": [1, 2]}],
                "audit_scope": {"candidate_ids": [key], "include_panel_fields": key == "first"}}
        original = deepcopy(data)
        REAL_MODEL_CALL("audit", data, review.AUDIT_SCHEMA)
        assert data == original
        agent, transmitted = seen[-1]
        doc = json.loads(transmitted)
        assert ("context_encoding" in doc) is compressed
        raw = decode_response_context(doc) if compressed else doc
        raw.pop("output_schema")
        assert raw == {**original, "evidence": compact_screening_rows(evidence)}
        for variable in ("selected_ids", "cited_measurements", "audit_scope"):
            assert transmitted.index('"evidence":') < transmitted.index('"' + variable + '":')
    (a, left), (b, right) = seen
    assert a.instructions == b.instructions and a.model_settings.extra_body == b.model_settings.extra_body
    assert left != right
    assert left[:left.index('"selected_ids":')] == right[:right.index('"selected_ids":')]


@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
@pytest.mark.parametrize("large", [False, True])
def test_rechecking_a_changed_draft_keeps_the_same_source_text_first(provider, large, monkeypatch):
    sent = []

    def reply(agent, input, **kwargs):
        sent.append(input)
        return SimpleNamespace(final_output="{}", responses=[])

    monkeypatch.setattr(Runner, "_run_sync", reply)
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    records = [{"id": n, "path": f"/contexts/0/{n}", "value": ["word" * 90, 0, None, False]}
               for n in range(150 if large else 2)]
    for i in (1, 2):
        payload = {"candidate_id": "row", "draft": {"summary": f"Draft {i}"},
                   "page": 1, "page_count": 2, "record_count": len(records), "records": records}
        original = deepcopy(payload)
        REAL_MODEL_CALL("evidence_audit", payload, deepcopy(paging.AUDIT_SCHEMA))
        assert payload == original
        doc = json.loads(sent[-1])
        assert ("context_encoding" in doc) is large
        decoded = decode_response_context(doc) if large else doc
        assert "output_schema" in decoded
        decoded.pop("output_schema")
        assert decoded == original
        assert sent[-1].index('"records":') < sent[-1].index('"draft":')
    first, second = sent
    assert first != second
    assert first.split('"draft":')[0] == second.split('"draft":')[0]


@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
def test_same_goal_starts_pages_with_different_record_shapes(monkeypatch, provider):
    from aso_agents.response_context import SEGMENTED_ENCODING, render_response_context

    sent = []

    def reply(agent, input, **kwargs):
        sent.append(input)
        return SimpleNamespace(final_output="{}", responses=[])

    monkeypatch.setattr(Runner, "_run_sync", reply)
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    goal = {"request": "Review these data. " * 180, "marker": {"$ref": "literal"}}
    versions = []
    for n in (1, 2):
        rows = [{"id": i, "path": f"/contexts/0/{i}", "value": "record " * 50} for i in range(100)]
        if n == 2:
            rows[-1]["other"] = [None, False, 0]
        payload = {"goal": goal, "molecule": {"id": str(n)}, "records": rows,
                   "review_scope": {"phase": "source", "page": n, "pages": 2},
                   "output_schema": deepcopy(paging.SCHEMA)}
        before = deepcopy(payload)
        REAL_MODEL_CALL("evidence", payload, paging.SCHEMA)
        doc = json.loads(sent[-1])
        versions.append(doc["context_encoding"])
        assert decode_response_context(doc) == before == payload
        assert len(sent[-1].encode()) == len(render_response_context(before).encode())
        assert '"molecule":' in sent[-1]
    assert versions == [ENCODING, SEGMENTED_ENCODING]
    first, second = sent
    assert first.split('"molecule":')[0] == second.split('"molecule":')[0]
