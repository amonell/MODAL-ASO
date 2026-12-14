"""A large table and its job view must agree under all chunk and output boundaries."""

import json
from pathlib import Path

import pytest

from aso_agents import pipeline_tools as pt, tile_table as tt


def row(index):
    return {"chrom": "chr1", "start": index, "end": index + 1,
            "strand": "+", "name": "δ \n, ] } \" \\ β", "index": index,
            "values": [2**90, -1.23e-17, -0.0, 1.0, None, False, {"nested": [index]}]}


def copy(source, dest, **kwargs):
    return pt._filter_tiles_json_to_output(
        source_json_path=str(source), output_path=str(dest), allow_full_copy=True,
        region_rows=kwargs.pop("region_rows", []), **kwargs)


def test_job_export_and_count_never_read_the_whole_file(tmp_path, monkeypatch):
    elements = [row(i) for i in range(300)]
    source = tmp_path / "input.json"
    tt.write_tile_table(source, {"rows": elements, "schema": {"title": "table"}})
    output = tmp_path / "job.json"
    old = Path.read_text

    def reject(path, **kw):
        if path == source:
            pytest.fail("Eager input read")
        return old(path, **kw)

    monkeypatch.setattr(Path, "read_text", reject)
    assert pt._tiles_json_row_count(str(source)) == len(elements)
    assert copy(source, output)["row_count"] == len(elements)
    assert output.read_bytes() == source.read_bytes()
    pt._write_empty_tiles_json(output_path=str(output), source_json_path=str(source), note="empty")
    empty = json.loads(output.read_text())
    assert empty["schema"]["title"] == "table" and empty["schema"]["notes"] == ["empty"]
    assert empty["rows"] == []


@pytest.mark.parametrize("bound", [50, 295])
def test_multiple_regions_filter_before_deduplication_and_keep_output_link(tmp_path, bound):
    source, link, dest, expected = [tmp_path / n for n in ("original", "alias", "view", "expected")]
    dest.write_text("before")
    link.symlink_to(dest.name)
    items = [dict(row(i), chemistry_group_id="keep") for i in range(400)]
    skip = [dict(r, chemistry_group_id="other") for r in items]
    repeats = [dict(r, name="later") for r in items]
    tt.write_tile_table(source, {"rows": skip + items + repeats, "extra": [True, 1.5]})
    chosen = items[10:bound] + items[350:390]
    tt.write_tile_table(expected, {"rows": chosen, "extra": [True, 1.5]})
    result = copy(source, link, region_rows=[["chr1", 10, bound], ["1", 350, 390]],
                  chemistry_group_id="keep")
    assert result == {"path": str(link), "row_count": len(chosen)}
    assert link.is_symlink() and dest.read_bytes() == expected.read_bytes()


@pytest.mark.parametrize("fields", [{}, {"rows": None}, {"rows": {}}, {"rows": 7}])
def test_legacy_empty_source_with_no_row_array(tmp_path, fields):
    source, output = tmp_path / "source", tmp_path / "view"
    source.write_text(json.dumps({**fields, "keep": True}))
    assert pt._tiles_json_row_count(str(source)) == 0
    assert copy(source, output)["row_count"] == 0
    assert json.loads(output.read_text()) == {"rows": [], "keep": True}


@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 1217])
@pytest.mark.parametrize("indent", [None, 2])
def test_exact_bytes_and_order_after_filtering_duplicates(tmp_path, n, indent):
    source, output, expected = [tmp_path / n for n in ("input", "view", "expected")]
    items = [row(i) for i in range(n)]
    payload = {"before": {"x": [None, {}, "rows", 7]}, "rows": items,
               "after": {"rows": [1, 2], "value": "会"}, "": ["end"], "rows.item": 5}
    extra = [dict(r, name="later value") for r in items[::-1]]
    source.write_text(json.dumps(dict(payload, rows=[*items, None, "other", *extra]),
                                 ensure_ascii=False, indent=indent))
    tt.write_tile_table(expected, payload)
    assert pt._tiles_json_row_count(str(source)) == n * 2 + 2
    assert copy(source, output) == {"path": str(output), "row_count": n, "copied": True}
    assert output.read_bytes() == expected.read_bytes()


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 11, 64, 8192])
def test_records_and_metadata_survive_split_strings_and_numbers(tmp_path, size, monkeypatch):
    from aso_agents import tile_stream
    monkeypatch.setattr(tile_stream, "READ_CHARS", size)
    payload = {"k ": 0.25, "v": -0.0, "first": [1.5e-10],
               "rows": [-1, 0, 1.5e+95, 1.45e-10, 23.7, 2**82, 8, "β", row(1), True, {}, [], None],
               "suffix": [["value", 5.3e-95], {"\\": "😀", '",]': True}]}
    source = tmp_path / "input"
    text = json.dumps(payload, ensure_ascii=True)
    source.write_text(text)
    meta = {}
    saved = list(tile_stream.read_rows(source, meta))
    meta["rows"] = saved
    assert json.dumps(meta, ensure_ascii=True) == text


@pytest.mark.parametrize("tail", ["", ",]}", "]", "]},", "], \"bad\":}", "], \"rows\": []}", "]} extra"])
def test_incomplete_or_ambiguous_source_never_replaces_a_saved_result(tmp_path, tail):
    source, output = tmp_path / "source", tmp_path / "view"
    raw = '{"rows":[' + ",".join(json.dumps(row(i)) for i in range(270)) + tail
    source.write_text(raw)
    output.write_text("earlier")
    result = copy(source, output)
    assert result["error"].startswith("tiles_json_read_failed:")
    assert pt._tiles_json_row_count(str(source)) == 0
    assert output.read_text() == "earlier"
    assert set(tmp_path.iterdir()) == {source, output}


@pytest.mark.parametrize("n", [0, 3, 300])
def test_region_filter_keeps_existing_empty_result_policy(tmp_path, n):
    source, output = tmp_path / "original", tmp_path / "view"
    tt.write_tile_table(source, {"rows": [row(i) for i in range(n)], "last": 1})
    no_match = [["chrOTHER", 1, 15]]
    output.write_text("old")
    assert copy(source, output, region_rows=no_match)["error"] == ("tile_subset_empty" if n else "tiles_json_empty")
    assert output.read_text() == "old"
    allowed = copy(source, output, region_rows=no_match, allow_empty_subset=True)
    assert allowed["empty_subset" if n else "empty_source"] and not allowed["row_count"]
    assert json.loads(output.read_text()) == {"rows": [], "last": 1}


def test_view_preserves_source_on_write_failure(tmp_path, monkeypatch):
    path = tmp_path / "source"
    payload = {"rows": [row(i) for i in range(400)]}
    tt.write_tile_table(path, payload)
    initial = path.read_bytes()
    old = json.JSONEncoder.encode

    def broken(self, value):
        if isinstance(value, dict) and value.get("index") == 333:
            raise OSError("disk full")
        return old(self, value)

    monkeypatch.setattr(json.JSONEncoder, "encode", broken)
    with pytest.raises(OSError, match="disk full"):
        copy(path, path)
    assert path.read_bytes() == initial
    assert list(tmp_path.iterdir()) == [path]
