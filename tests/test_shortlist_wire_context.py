"""Keep review evidence and submitted claims intact through the final model request."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agents import Runner
from aso_agents import shortlist_review as review
from aso_agents.response_context import ENCODING, decode_response_context
from aso_agents.shortlist_evidence import compact_screening_rows

REAL_MODEL_CALL = review._model_call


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
