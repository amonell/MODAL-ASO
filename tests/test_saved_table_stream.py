"""Reject malformed archives without publishing partial decisions."""
import hashlib
import json
from pathlib import Path

import pytest

from aso_agents.cli import main
from aso_agents.saved_table import scan
from test_offline_table_audit import replay, row, setup_plan


@pytest.mark.parametrize("source", [
    "", "[]", "false", "null", "42", "{}", '{"rows":null}', '{"rows":{}}',
    '{"rows":[null]}', '{"rows":[[]]}', '{"rows":[1]}', '{"rows":["string"]}',
    '{"":{"rows":[{}]}}', '{"rows.item":{},"rows":[]}', '{"metadata":{"rows":[{}]}}',
    '{"rows":[],"rows":[{}]}', '{"rows":[{"v":null,"v":0}]}',
    '{"rows":[{"v":{"x":true,"x":false}}]}', '{"rows":[{"v":1e900}]}',
    '{"rows":[{"v":NaN}]}', '{"rows":[]}{ }', '{"rows":[{}]', '{"rows":[],"meta":',
])
def test_malformed_saved_table_fails_cleanly(tmp_path, source, capsys):
    path = tmp_path / "data.json"
    path.write_text(source)
    assert main(["plan", "inspect", str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "MODAL-ASO:" in captured.err


def test_many_chunks_unicode_and_metadata_keep_byte_identity_and_order(tmp_path, monkeypatch):
    data = [row("α", .16, comment="雪" * 49000), row("β", .2, example={"i": 2**82})]
    path = tmp_path / "source.json"
    raw = json.dumps({"metadata": {"rows": ["unrelated"]}, "rows": data, "other": [{"rows": 4}]},
                     ensure_ascii=False).encode("utf-8") + b"\r\n  "
    path.write_bytes(raw)

    def no_whole_file(*args, **kwargs):
        pytest.fail("The table reader must stream from the file")

    monkeypatch.setattr(Path, "read_bytes", no_whole_file)
    monkeypatch.setattr(Path, "read_text", no_whole_file)
    visited = []
    assert scan(path, lambda index, record: visited.append((index, record))) == hashlib.sha256(raw).hexdigest()
    assert visited == list(enumerate(data, 1))


@pytest.mark.parametrize("change", ["truncated", "bytes_changed", "invalid_utf8", "duplicate"])
def test_late_error_cleans_staged_decisions(tmp_path, change):
    table, plan, result = setup_plan(tmp_path, [row("row", .2, comment="x" * 200_000)])
    raw = table.read_bytes()
    table.write_bytes({
        "truncated": raw[:-1],
        "bytes_changed": raw + b"\n",
        "invalid_utf8": raw[:-1] + b', "note":"\xff"}',
        "duplicate": raw[:-1] + b', "rows":[]}',
    }[change])
    assert main(["plan", "run", str(plan), "--out", str(result)]) == 1
    assert set(tmp_path.iterdir()) == {table, plan}


@pytest.mark.parametrize("bad", [
    {"shared_context_site_kind": 8}, {"shared_context_covers_all": "false"},
    {"shared_context_delta": True}, {"shared_context_abs_delta": "bogus"},
    {"splice_eval_status": False}, {"delta_names": {"event": "not a column"}},
    {"splice_site_deltas": "[missing"}, {"splice_site_deltas": [{"site_kind": []}]},
])
def test_invalid_record_never_passes_on_leftover_numbers(tmp_path, bad):
    context = {"shared_context_label": "other", "shared_context_delta": .01}
    record = row("a", .4, **{**context, **bad})
    table = tmp_path / "scored.json"
    table.write_text(json.dumps({"rows": [record]}))
    assert main(["plan", "inspect", str(table)]) == 1


def test_shared_block_reports_its_source(tmp_path):
    _, plan, result = setup_plan(tmp_path, [row("r", .19, shared_context_label="unlisted",
                                                shared_context_abs_delta=.71)])
    decision = replay(plan, result)["decisions"][0]
    assert decision["shared_context_blocked"] and not decision["selected"]
    assert decision["shared_context"]["label"] == "unlisted"
    assert decision["shared_context"]["abs_delta"] == .71
