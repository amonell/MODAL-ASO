import json
import random

import pytest

from aso_agents import table_merge


@pytest.mark.parametrize("force_collision", [True, False])
def test_same_order_and_equality_as_full_serialized_keys(monkeypatch, force_collision):
    if force_collision:
        monkeypatch.setattr(table_merge, "_fingerprint", lambda key: b"same bucket")
    data = [
        {"k": value, "other": {"a": 1, "b": 2}}
        for value in [
            None,
            False,
            0,
            0.0,
            -0.0,
            True,
            1,
            1.0,
            "a",
            "1",
            "\n",
            "μ",
            "\udddd",
            {"x": [2, 1]},
        ]
    ]
    reordered = [{"other": {"b": 2, "a": 1}, "k": row["k"]} for row in data]
    different = [{"k": row["k"], "other": {"a": 1, "b": 2, "c": 3}} for row in data]
    rows = data + reordered + different
    original = random.Random(10007)
    original.shuffle(rows)
    index = table_merge.DistinctRows()
    seen = set()
    for row in rows:
        text = json.dumps(row, sort_keys=True, default=str, ensure_ascii=False)
        assert index.add(row) == (text not in seen)
        seen.add(text)
    assert len(seen) == 2 * len(data)


def test_lineage_and_metadata_survive_row_indexing(tmp_path, monkeypatch):
    from aso_agents import pipeline_tools as tools

    monkeypatch.setattr(table_merge, "_fingerprint", lambda key: b"same bucket")
    first = {"label": "duplicate", "value": 0.5}
    second = {"label": "duplicate", "value": 0.3}
    claimed = {"label": "duplicate", "value": 0.5, "owner": "original"}
    rows = [first, dict(reversed(list(first.items()))), second, claimed]
    src = tmp_path / "in.json"
    dst = tmp_path / "out.json"
    src.write_text(json.dumps({"schema": {"columns": {"value": "number"}}, "rows": rows}))
    result = tools._merge_tiles_json_outputs(
        source_paths=[str(src)] * 3,
        output_path=str(dst),
        notes="test",
        source_annotations=[{"owner": "A"}, {"owner": "B"}, {"owner": "A"}],
    )
    assert result["row_count"] == 5
    table = json.loads(dst.read_bytes())
    assert table["rows"] == [
        dict(first, owner="A"),
        dict(second, owner="A"),
        claimed,
        dict(first, owner="B"),
        dict(second, owner="B"),
    ]
    assert table["schema"]["columns"] == {"value": "number", "owner": "string"}
    assert json.loads(src.read_bytes())["rows"] == rows


def test_key_fallback_keeps_caller_supplied_annotations_with_mixed_keys():
    index = table_merge.DistinctRows()
    record = {"nested": {0: "zero", "a": False}}
    assert index.add(record)
    assert not index.add(record.copy())
    assert index.add({"nested": {0: "0", "a": False}})
