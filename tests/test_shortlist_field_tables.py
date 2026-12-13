"""Audit large comparison tables at the boundary used by both providers."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from agents import Runner

from aso_agents import shortlist_review as review
from aso_agents.response_context import decode_response_context
from aso_agents.shortlist_evidence import compact_screening_rows, screening_packet

REAL_MODEL_CALL = review._model_call


def make_table(n=6, columns=160, local=False):
    entries = []
    for i in range(n):
        shared_note = "recorded with extra detail " * 5
        facts = {"/common": "same value", "/empty": None, "/active": i % 2 == 0,
                 "/observed": 0 if i == 0 else None, "/type": [False, 0, 0.0][i % 3],
                 "/note": shared_note if i else "", "/other note": shared_note if i != 1 else "other"}
        for j in range(columns):
            path = f"/contexts/0/nested~1field/long condition β {j}/measured_value"
            if (i + j) % 5:
                facts[path] = {"$ref": f"literal-{j}"} if i == 2 else 100000 * i + j
                if j % 4 == 1:
                    facts[f"/alias/{j}"] = facts[path]
        entries.append({"id": f"row {n-i}", "facts": facts})
    return screening_packet(entries, include_provenance=True, local_ids=local)


def original_rows(encoded):
    fields = {}
    cells = [{} for _ in encoded["ids"]]
    matrix = encoded["field_table"]
    assert matrix["columns"] == ["name", "source_paths", "values", "id_indices"]
    for name, paths, values, positions in matrix["rows"]:
        assert name not in fields
        fields[name] = paths
        indices = range(len(cells)) if positions is None else positions
        for index, value in zip(indices, values, strict=True):
            assert name not in cells[index]
            cells[index][name] = value
    return fields, [{"id": key, "values": row} for key, row in zip(encoded["ids"], cells, strict=True)]


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
@pytest.mark.parametrize("kind", ["audit", "select", "nominate"])
def test_wide_comparison_pairs_values_with_exact_paths(provider, kind, monkeypatch):
    captured = []
    def respond(agent, input, **kwargs):
        captured.append(json.loads(input))
        return SimpleNamespace(final_output="{}", responses=[])
    monkeypatch.setattr(Runner, "_run_sync", respond)
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    before = make_table(local=kind != "audit")
    before["candidate_overviews"] = [{"text": "supplied" * 75, "id": k} for k in before["ids"]]
    payload = {"evidence": deepcopy(before), "goal": {"explicit": True}}
    REAL_MODEL_CALL(kind, payload, review.AUDIT_SCHEMA if kind == "audit" else {})
    assert payload["evidence"] == before
    doc, = captured
    message = decode_response_context(doc) if "context_encoding" in doc else doc
    after = message["evidence"]
    assert "field_table" in after
    assert compact_screening_rows(after) == after
    assert after["shared_values"] and after["shared_values"] == before["shared_values"]
    assert "column_names" not in after and "fields" not in after and "rows" not in after
    assert "id_indices" in after["reading_guide"] and "value_ref" in after["reading_guide"]
    assert "Every original fact" in after["reading_guide"]
    for k, v in before.items():
        if k not in ("reading_guide", "fields", "rows"):
            assert after[k] == v
    fields, rows = original_rows(after)
    assert list(fields.items()) == list(before["fields"].items())
    assert json.dumps(rows, sort_keys=True) == json.dumps(before["rows"], sort_keys=True)
    assert len(json.dumps(after)) < len(json.dumps(before))


@pytest.mark.parametrize("change", ["missing_guide", "unknown_field", "extra_field", "array"])
def test_unknown_source_format_stays_intact(change):
    source = make_table()
    row = source["rows"][1]
    if change == "missing_guide":
        del source["reading_guide"]
    elif change == "unknown_field":
        row["values"]["new field"] = row["values"].pop(next(iter(row["values"])))
    elif change == "extra_field":
        row["values"]["extra"] = None
    else:
        row["values"] = list(row["values"].values())
    before = deepcopy(source)
    assert compact_screening_rows(source) == source == before


@pytest.mark.parametrize("extra", ["row", "guide", "reordered", "existing"])
def test_custom_evidence_stays_in_row_form(extra):
    table = make_table()
    if extra == "row":
        table["rows"][1]["source_note"] = "Record retained separately"
    if extra == "guide":
        table["reading_guide"] = "Custom source instructions"
    if extra == "reordered":
        table["rows"].reverse()
    if extra == "existing":
        table["field_table"] = {"source": "retain"}
    result = compact_screening_rows(table)
    assert "rows" in result
    assert [row["id"] for row in result["rows"]] == [row["id"] for row in table["rows"]]
    assert result.get("field_table") == table.get("field_table")
    assert result["reading_guide"].endswith(table["reading_guide"])
    if extra == "row":
        assert result["rows"][1]["source_note"] == table["rows"][1]["source_note"]


def test_small_or_tall_packet_keeps_row_order_and_has_no_extra_wrapper():
    for p in [make_table(2, 0), make_table(30, 10)]:
        after = compact_screening_rows(p)
        assert "field_table" not in after
        assert [row["id"] for row in after["rows"]] == p["ids"]
        assert compact_screening_rows(after) == after
