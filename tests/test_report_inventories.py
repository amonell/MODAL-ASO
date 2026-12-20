"""Check report provenance with multiple stages sharing a source table."""
from collections import Counter
import csv
import json
from pathlib import Path

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.dependency_references import sequence_inventory_available
from aso_agents.delimited_tables import open_table
from aso_agents.requested_artifacts import copy_native_export

from aso_agents.pipeline import comparisons as pipeline_comparisons
from aso_agents.pipeline import provided_inputs as pipeline_provided_inputs


def collect(monkeypatch, root, paths):
    stages = {"scored": [*paths, *paths], "expression_annotation": list(reversed(paths))}
    monkeypatch.setattr(pipeline_comparisons, "_generated_stage_source_paths", lambda _: stages)
    return pipeline._collect_generated_stage_sets(str(root))


def test_shared_inputs_read_once_per_report_and_refresh_next_time(tmp_path, monkeypatch):
    table = tmp_path / "records.json"
    table.write_text(json.dumps({"rows": [
        {"sequence": "A-C", "off_target_expression_details": []},
        {"Sequence": "UU"}, {"seq": "U-U"}, {"ASO": "G"}, {"ASO": None}, None,
    ]}))
    empty = tmp_path / "nothing.json"
    empty.write_text('{"rows": []}')
    reads = Counter()
    open_file = Path.open

    def count_open(path, *args, **kwargs):
        if path in (table, empty):
            reads[path] += 1
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", count_open)
    result = collect(monkeypatch, tmp_path, [table, empty])
    assert result["stage_sets"] == {"scored": {"AC", "TT", "G"}, "expression_annotation": {"AC"}}
    assert result["sources"] == {
        "scored": [str(table), str(empty)], "expression_annotation": [str(empty), str(table)],
    }
    assert reads == {table: 1, empty: 1}
    table.write_text('{"rows": [{"Sequence": "GG", "Target_gene_expression": 0}]}')
    reads.clear()
    updated = collect(monkeypatch, tmp_path, [table])
    assert updated["stage_sets"] == {"scored": {"GG"}, "expression_annotation": {"GG"}}
    assert reads == {table: 1}


@pytest.mark.parametrize("suffix,separator", [("csv", ","), ("tsv", "\t")])
def test_delimited_inventory_obeys_its_format_and_handles_quoted_fields(tmp_path, monkeypatch, suffix, separator):
    path = tmp_path / f"table.{suffix}"
    path.write_text(f'ASO{separator}notes{separator}off_target_by_species\n'
                    f'UU{separator}"first line\nsecond {separator} column"{separator}0\n')
    assert sequence_inventory_available(path)
    assert collect(monkeypatch, tmp_path, [path])["stage_sets"] == {
        "scored": {"TT"}, "expression_annotation": {"TT"},
    }
    assert pipeline._load_artifact_compare_rows(path) == [
        {"ASO": "UU", "notes": f"first line\nsecond {separator} column", "off_target_by_species": "0"}
    ]


@pytest.mark.parametrize("name,body", [
    ("broken.csv", b'seq,extra\nAA,1\nCC,"incomplete'),
    ("encoding.tsv", b'seq\tname\nAC\t\xff\n'),
    ("headers.csv", b'total,number\n1,2\n'),
    ("missing.json", b'{"counts": []}'),
    ("broken.json", b'{"rows": [{"sequence": "TT"}],'),
])
def test_bad_source_is_unavailable_instead_of_empty_or_partial(tmp_path, monkeypatch, name, body):
    path = tmp_path / name
    path.write_bytes(body)
    assert not sequence_inventory_available(path)
    result = collect(monkeypatch, tmp_path, [path])
    assert result["sources"] == {"scored": [], "expression_annotation": []}
    assert result["stage_sets"] == {"scored": set(), "expression_annotation": set()}


def test_unfinished_comparison_row_does_not_publish_a_partial_table(tmp_path):
    path = tmp_path / "broken.tsv"
    path.write_text('seq\tnotes\nAA\tgood\nCC\t"broken')
    assert pipeline._load_artifact_compare_rows(path) == []


def test_failed_normalization_does_not_get_reported_as_an_absent_source(tmp_path, monkeypatch):
    path = tmp_path / "intact.csv"
    path.write_text("sequence\nAA\n")

    def fails(value):
        raise ValueError("unexpected normalizer error")

    monkeypatch.setattr(pipeline_provided_inputs, "_normalize_aso_sequence", fails)
    with pytest.raises(ValueError, match="normalizer"):
        collect(monkeypatch, tmp_path, [path])


@pytest.fixture
def default_field_size():
    original = csv.field_size_limit(131072)
    try:
        yield
        assert csv.field_size_limit() == 131072
    finally:
        csv.field_size_limit(original)


@pytest.mark.parametrize("suffix,delimiter", [("csv", ","), ("tsv", "\t")])
def test_wide_evidence_preserves_all_rows_across_report_readers(
    tmp_path, monkeypatch, default_field_size, suffix, delimiter
):
    table = tmp_path / f"notes.route.{suffix}"
    detail = 'line "one"\nπ' + delimiter + "x" * 235_293
    with table.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle, delimiter=delimiter)
        writer.writerows([["ASO", "notes", "off_target_by_species"], ["AA", "", 1],
                          ["GG", detail, 0], ["CC", "last", 2]])
    assert sequence_inventory_available(table)
    assert collect(monkeypatch, tmp_path, [table])["stage_sets"] == {
        "scored": {"AA", "GG", "CC"}, "expression_annotation": {"AA", "GG", "CC"}
    }
    expected = pipeline._load_artifact_compare_rows(table)
    assert [row["notes"] for row in expected] == ["", detail, "last"]
    assert expected[1]["off_target_by_species"] == "0"
    if suffix == "csv":
        assert pipeline._load_candidate_rows_from_csv(table) == expected
        assert pipeline._load_strategy_route_rows_from_dir(tmp_path) == [
            dict(row, _artifact_source_path=str(table)) for row in expected
        ]
    assert pipeline._artifact_delimited_table_summary(table)["row_count"] == 3


def test_corrupt_route_never_yields_a_prefix(tmp_path, default_field_size):
    file = tmp_path / "record.route.csv"
    file.write_text('ASO,notes\nAA,ok\nCC,"' + "x" * 200_000)
    assert pipeline._load_candidate_rows_from_csv(file) == []
    assert pipeline._load_strategy_route_rows_from_dir(tmp_path) == []
    assert not sequence_inventory_available(file)


def test_wide_field_limit_restored_if_consumer_fails(tmp_path, monkeypatch, default_field_size):
    file = tmp_path / "record.csv"
    file.write_text("ASO,notes\nAA," + "x" * 215_000)

    def fail(_):
        raise RuntimeError("failure after reading the large field")

    monkeypatch.setattr(pipeline_provided_inputs, "_normalize_aso_sequence", fail)
    with pytest.raises(RuntimeError, match="large field"):
        collect(monkeypatch, tmp_path, [file])


def test_scoped_export_preserves_wide_field_and_source_counts(tmp_path, default_field_size):
    file = tmp_path / "source.csv"
    detail = "quoted, \"label\"\n" + "β" * 150_000
    with file.open("w", newline="", encoding="utf-8-sig") as stream:
        csv.writer(stream).writerows([["program_id", "notes", "total"], ["one", detail, "0"], ["two", "", "1"]])
    dest = tmp_path / "out.csv"
    receipt = copy_native_export(file, dest, scope={"program_ids": ["one"]})
    assert (receipt["source_row_count"], receipt["row_count"]) == (2, 1)
    assert pipeline._load_candidate_rows_from_csv(dest) == [
        {"program_id": "one", "notes": detail, "total": "0"}
    ]


def test_nested_table_does_not_change_enclosing_reader_limit(tmp_path, default_field_size):
    first, second = tmp_path / "first.csv", tmp_path / "second.tsv"
    first.write_bytes(b"k,v\nprimary," + b"x" * 170_000)
    second.write_bytes(b"k\tv\nsecondary\t" + b"y" * 240_000)
    with open_table(first) as stream:
        outer_limit = csv.field_size_limit()
        assert outer_limit == first.stat().st_size
        assert pipeline._load_artifact_compare_rows(second)[0]["k"] == "secondary"
        assert csv.field_size_limit() == outer_limit
        assert next(csv.DictReader(stream))["k"] == "primary"
