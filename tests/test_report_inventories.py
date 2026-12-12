"""Check report provenance with multiple stages sharing a source table."""
from collections import Counter
import json
from pathlib import Path

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.dependency_references import sequence_inventory_available


def collect(monkeypatch, root, paths):
    stages = {"scored": [*paths, *paths], "expression_annotation": list(reversed(paths))}
    monkeypatch.setattr(pipeline, "_generated_stage_source_paths", lambda _: stages)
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

    monkeypatch.setattr(pipeline, "_normalize_aso_sequence", fails)
    with pytest.raises(ValueError, match="normalizer"):
        collect(monkeypatch, tmp_path, [path])
