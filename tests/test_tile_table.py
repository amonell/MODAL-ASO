"""Check data fidelity and failure behavior of compact tile tables."""
import hashlib
import json

import pytest

from aso_agents import artifact_io, tile_table
from aso_agents.saved_table import scan


def table(n):
    return {
        "schema": {"table": "example", "notes": 'Tab\tquote " and line\nbreak'},
        "rows": [
            {
                "index": i,
                "exact": 2 ** 68 + i,
                "measurement": [0.0, -0.0, None, False, True, i / 73][i % 6],
                "café": {"escaped": "μ\n\r\t\\\u0000", "tags": [1, "1"]},
            }
            for i in range(n)
        ],
        'after"rows': ["a", None, "b"],
    }


@pytest.mark.parametrize("count", [0, 1, 255, 256, 257, 1800])
def test_round_trip_matches_both_readers_and_byte_fingerprint(tmp_path, count):
    payload = table(count)
    expected = json.dumps(payload, ensure_ascii=False, indent=2)
    output = tmp_path / "tiles.json"
    tile_table.write_tile_table(output, payload)
    actual = output.read_text(encoding="utf-8")
    assert json.dumps(json.loads(actual), ensure_ascii=False, indent=2) == expected
    if count < tile_table.COMPACT_FROM_ROWS:
        assert actual == expected
    else:
        assert len(actual) < len(expected)
        lines = actual.split('  "rows": [\n', 1)[1].split("\n  ]", 1)[0].split("\n")
        assert len(lines) == count
        assert [json.loads(t.rstrip(",")) for t in lines] == payload["rows"]
    found = []
    digest = scan(output, lambda i, record: found.append((i, record)))
    assert found == list(enumerate(payload["rows"], 1))
    assert digest == hashlib.sha256(output.read_bytes()).hexdigest()


@pytest.mark.parametrize("count", [1, 500])
def test_encoding_failure_never_leaves_a_partial_replacement(tmp_path, count):
    path = tmp_path / "traced.json"
    tile_table.write_tile_table(path, table(count))
    previous = path.read_bytes()
    bad = table(count)
    bad["rows"][-1]["invalid"] = object()
    with pytest.raises(TypeError):
        tile_table.write_tile_table(path, bad)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == previous


def test_disk_error_keeps_previous_artifact(tmp_path, monkeypatch):
    path = tmp_path / "tiles.json"
    path.write_bytes(b"previous")

    def full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(artifact_io.os, "replace", full)
    with pytest.raises(OSError, match="disk full"):
        tile_table.write_tile_table(path, table(500))
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"previous"


def test_new_file_replaces_only_the_local_copy(tmp_path):
    path = tmp_path / "tiles.json"
    old = tmp_path / "old.json"
    old.write_bytes(b"untouched")
    path.hardlink_to(old)
    pointer = tmp_path / "latest.json"
    pointer.symlink_to(path.name)
    payload = table(300)
    tile_table.write_tile_table(pointer, payload)
    assert pointer.is_symlink()
    assert json.loads(path.read_bytes()) == payload
    assert old.read_bytes() == b"untouched"


@pytest.mark.parametrize(
    "payload",
    [
        [],
        None,
        {"other": True},
        {"rows": None},
        {"rows": "x"},
        {2: "non-string key", "rows": [None] * 260},
    ],
)
def test_other_formats_keep_their_serialization(tmp_path, payload):
    path = tmp_path / "example.json"
    tile_table.write_tile_table(path, payload)
    assert path.read_text(encoding="utf-8") == json.dumps(payload, ensure_ascii=False, indent=2)


def test_the_encoder_never_receives_the_complete_row_list(tmp_path, monkeypatch):
    payload = table(1200)
    payload = {"rows": payload["rows"], **payload}
    before = json.dumps(payload)
    original = json.JSONEncoder.encode

    def ensure_bounded(self, obj):
        assert obj is not payload and obj is not payload["rows"]
        return original(self, obj)

    path = tmp_path / "output.json"
    with monkeypatch.context() as m:
        m.setattr(json.JSONEncoder, "encode", ensure_bounded)
        tile_table.write_tile_table(path, payload)
    assert json.dumps(payload) == before
    assert json.dumps(json.loads(path.read_bytes())) == before


def test_compact_rows_survive_merge_annotations_and_a_saved_review(tmp_path):
    from aso_agents import pipeline_tools as pipeline
    from aso_agents.off_target_expression_agent import (
        _load_initial_filtering,
        _persist_updated_filtering,
    )

    source = tmp_path / "input.json"
    payload = table(385)
    source.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    merged = tmp_path / "combined.json"
    result = pipeline._merge_tiles_json_outputs(
        source_paths=[str(source), str(source)], output_path=str(merged), notes="preserve row order"
    )
    assert result["row_count"] == 385
    annotated = tmp_path / "annotated.json"
    result = pipeline._annotate_tiles_json_rows(
        source_json_path=str(merged), output_path=str(annotated), annotations={"job_id": "A"}
    )
    assert result["row_count"] == 385
    updated, rows = _load_initial_filtering(str(annotated))
    assert rows == [dict(row, job_id="A") for row in payload["rows"]]
    _persist_updated_filtering(str(annotated), updated)
    assert json.loads(annotated.read_bytes())["rows"] == rows
    assert source.read_text(encoding="utf-8") == json.dumps(payload, ensure_ascii=False, indent=2)
