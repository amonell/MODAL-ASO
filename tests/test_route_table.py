"""A plan may reuse one immutable scored table. A later plan reads a fresh snapshot."""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import json
import os
from threading import Barrier

import pytest

from aso_agents import route_table as tables

router = import_module("aso_agents.splice_strategy_router_agent")


def write(path, value):
    path.write_text(json.dumps({"rows": [
        {"delta_names": ["column"], "delta_deletion": [value], "delta_replacement": [0]},
        {"delta_names": "column,other", "delta_deletion": "0,0.01", "delta_replacement": "NA,0.2"},
    ], "schema": {"version": 1}}))
    return path


def preview(path):
    return {"tool": "preview_site_metrics", "args": {"label": "column", "json_path": str(path)}}


def run(path, *steps):
    answer = router.execute_router_plan({"steps": list(steps)}, str(path), str(path.parent))
    assert "error" not in answer
    return [step["result"] for step in answer["steps"]]


def spies(monkeypatch):
    reads, parses = [], []
    read, parse = tables.read_rows, router._parse_site_metrics

    def watch(path, fields):
        reads.append(path)
        yield from read(path, fields)

    def record(row):
        parses.append(row["delta_names"])
        return parse(row)

    monkeypatch.setattr(tables, "read_rows", watch)
    monkeypatch.setattr(router, "_parse_site_metrics", record)
    return reads, parses


def test_labels_preview_and_export_use_one_read_and_parse_per_row(monkeypatch, tmp_path):
    path = write(tmp_path / "input.json", .6)
    reads, parses = spies(monkeypatch)
    output = tmp_path / "results.json"
    steps = [{"tool": "list_site_labels"}, preview(path),
             {"tool": "auto_threshold_constrained_site_metrics",
              "args": {"primary_label": "column", "primary_direction": "increase",
                       "safeguards_json": "[]", "output_path": str(output)}}, preview(path)]
    before = path.read_bytes()
    first = run(path, *steps)
    assert reads == [path] and len(parses) == 2
    assert first[0] == {"labels": ["column", "other"]}
    assert first[1] == first[3] and first[1]["preview"][0]["delta_deletion"] == .6
    assert first[2]["count"] == len(json.loads(output.read_bytes())["rows"]) == 1
    assert path.read_bytes() == before
    assert run(path, *steps) == first
    assert reads == [path, path] and len(parses) == 4
    assert tables._current.get() is None


def test_second_table_evicts_the_first(monkeypatch, tmp_path):
    a = write(tmp_path / "a.json", .5)
    b = write(tmp_path / "b.json", .2)
    reads, _ = spies(monkeypatch)
    items = run(a, preview(a), preview(b), preview(a))
    assert [r["preview"][0]["delta_deletion"] for r in items] == [.5, .2, .5]
    assert reads == [a, b, a]


def test_replaced_file_does_not_reuse_measurements_even_with_same_size_and_mtime(monkeypatch, tmp_path):
    a = write(tmp_path / "a.json", .1)
    b = write(tmp_path / "b.json", .8)
    reads, _ = spies(monkeypatch)
    assert a.stat().st_size == b.stat().st_size
    os.utime(b, ns=(a.stat().st_atime_ns, a.stat().st_mtime_ns))
    with tables.one_plan():
        one = router.preview_site_metrics(str(a), "column")
        b.replace(a)
        two = router.preview_site_metrics(str(a), "column")
    assert one["preview"][0]["delta_deletion"] == .1
    assert two["preview"][0]["delta_deletion"] == .8
    assert reads == [a, a]


def test_fail_closed_on_change_during_read_and_release_state(monkeypatch, tmp_path):
    a = write(tmp_path / "a.json", .1)
    b = write(tmp_path / "b.json", .2)
    read = tables.read_rows

    def replace(path, fields):
        yield from read(path, fields)
        b.replace(a)

    with monkeypatch.context() as changes:
        changes.setattr(tables, "read_rows", replace)
        with pytest.raises(ValueError, match="changed"):
            run(a, preview(a))
    assert tables._current.get() is None
    assert run(a, preview(a))[0]["preview"][0]["delta_deletion"] == .2


def test_nested_and_simultaneous_plans_do_not_share_the_same_rows(tmp_path):
    path = write(tmp_path / "a.json", .1)
    rendezvous = Barrier(2)

    def get_rows():
        with tables.one_plan():
            rows, schema = tables.scored_table(path)
            assert schema == {"version": 1}
            rendezvous.wait(timeout=10)
            with tables.one_plan():
                assert tables.scored_table(path)[0] is not rows
            assert tables.scored_table(path)[0] is rows
        return rows

    with ThreadPoolExecutor(2) as pool:
        a, b = [future.result() for future in [pool.submit(get_rows), pool.submit(get_rows)]]
    assert a is not b and a == b


@pytest.mark.parametrize("payload", ['{"rows":[{},', '{"rows":{}}', '{"rows":[],"rows":[]}', '{"rows":[]}!'])
def test_never_cache_or_publish_a_partial_file(tmp_path, payload):
    path = tmp_path / "scores.json"
    path.write_text(payload)
    with pytest.raises(ValueError):
        run(path, preview(path))
    assert tables._current.get() is None
    assert run(write(path, .4), preview(path))[0]["count"] == 2


def test_standalone_label_check_streams_without_holding_the_table(monkeypatch, tmp_path):
    import run_goal_intake as intake

    path = write(tmp_path / "input.json", .7)

    def unused(*args):
        raise AssertionError("Standalone label query loaded a full table")

    monkeypatch.setattr(tables, "scored_table", unused)
    assert set(router.list_site_labels(str(path))["labels"]) == {"column", "other"}
    assert intake._measured_safeguard_site_labels(str(path)) == {"column", "other"}
    assert tables._current.get() is None
