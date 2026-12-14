"""Large review pages can share repeated field names without relabeling source records."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agents import Runner
from aso_agents import shortlist_paging as pages, shortlist_review as review
from aso_agents.response_context import decode_response_context, render_response_context
from aso_agents.response_records import RECORD_ENCODING

REAL_MODEL_CALL = review._model_call


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def sample(n=22):
    return [
        {"id": 171 + 2*i, "kind": "fact_bundle", "path": f"/contexts/{i}/field~1x/~0",
         "value": {"observations": {str(j + i*100): {
             "original_source_column_identifier": i*100 + j,
             "measurement_from_independent_source": [j, None, False, -0.0, 1.0],
             "record_containing_the_observation": f"observation {i}.{j} α",
         } for j in range(16)}, "literal": {"$ref": "local value"}}} for i in range(n)
    ]


@pytest.mark.parametrize("kind", ["evidence", "evidence_audit"])
@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_compact_source_pages_are_reversible_in_both_providers(monkeypatch, kind, provider):
    seen = []

    def reply(agent, input, **kwargs):
        seen.append(input)
        return SimpleNamespace(final_output="{}", responses=[])

    monkeypatch.setattr(Runner, "_run_sync", reply)
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    rows = sample()
    schema = pages.page_schema(kind, rows)
    source = {"goal": {"request": "Review my records."}, "records": rows, "output_schema": schema}
    if kind == "evidence":
        source.update(molecule={"id": "A"}, selection_limit=3,
                      review_scope={"phase": "source", "page": 1, "pages": 2})
    else:
        source.update(candidate_id="A", draft={"summary": "Review this statement."},
                      page=1, page_count=2, record_count=len(rows))
    before = deepcopy(source)
    REAL_MODEL_CALL(kind, source, schema)
    assert canonical(source) == canonical(before)
    message, = seen
    doc = json.loads(message)
    assert doc["context_encoding"] == RECORD_ENCODING
    assert "$record" in doc["decoding"]
    if kind == "evidence":
        assert next(iter(doc)) == "context"
    decoded = decode_response_context(doc)
    wire_schema = decoded.pop("output_schema")
    assert wire_schema["properties"]["reviewed_count"]["enum"] == [len(rows)]
    ids = [row["id"] for row in rows]
    fields = wire_schema["properties"]
    choices = fields["selected_ids"] if kind == "evidence" else fields["issues"]["items"]["properties"]["record_ids"]
    assert choices["items"]["enum"] == ids
    before.pop("output_schema")
    assert canonical(decoded) == canonical(before)
    ordinary = render_response_context({**decoded, "output_schema": wire_schema})
    assert 24_000 <= len(ordinary.encode()) < 240_000
    assert len(message.encode()) * 10 <= 9 * len(ordinary.encode())
    assert "response_records.py" in review._IMPLEMENTATION_FINGERPRINT


def test_marker_collision_preserves_every_literal_source():
    rows = sample()
    rows[0]["value"]["$record"] = ["R1", "a literal supplied by the user"]
    raw = {"goal": {}, "records": rows}
    doc = json.loads(render_response_context(raw, share_records=True, record_min_bytes=24_000))
    assert doc.get("context_encoding") != RECORD_ENCODING
    value = decode_response_context(doc) if "context_encoding" in doc else doc
    assert canonical(value) == canonical(raw)
