"""Saved table metadata should agree with the router's in-memory result."""

import json
from pathlib import Path

import pytest

from aso_agents.splice_strategy_router_agent import _parse_float, execute_router_plan


@pytest.fixture
def metrics(tmp_path):
    data = {"schema": {"columns": {"id": "string"}}, "rows": [
        {"id": "a", "delta_names": ["column"], "delta_deletion": [0.75],
         "delta_replacement": [None], "GC": 0.4, "No_homopolymer": True},
        {"id": "b", "delta_names": ["column"], "delta_deletion": [0.75],
         "delta_replacement": [None], "GC": 0.6, "No_homopolymer": True},
    ]}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def export(metrics, tool, **kwargs):
    original = metrics.read_bytes()
    summary = execute_router_plan(
        {"steps": [{"tool": tool, "args": {"label": "column", **kwargs}}]},
        str(metrics), str(metrics.parent),
    )
    assert "executor_errors" not in summary, summary.get("executor_errors")
    result = summary["steps"][0]["result"]
    saved = json.loads(Path(result["output_path"]).read_text(encoding="utf-8"))
    assert metrics.read_bytes() == original
    assert result["count"] == len(saved["rows"])
    assert saved["schema"]["columns"]["id"] == "string"
    return result, saved


def test_basic_export_does_not_require_auto_filter_state(metrics):
    result, saved = export(metrics, "filter_site_metrics")
    assert result["count"] == 2
    assert "parameter_constraints" not in saved
    assert [row["id"] for row in saved["rows"]] == ["a", "b"]
    assert all(row["selected_delta_replacement"] is None for row in saved["rows"])


@pytest.mark.parametrize("minimum", [0.3, 0.5])
def test_filtered_export_retains_the_exact_exclusion_audit(metrics, minimum):
    result, saved = export(metrics, "auto_threshold_filter_site_metrics",
                           direction="increase", min_gc=minimum)
    expected = ["a", "b"] if minimum == 0.3 else ["b"]
    assert [row["id"] for row in saved["rows"]] == expected
    assert saved["parameter_constraints"] == result["parameter_constraints"] == {"min_gc": minimum}
    assert saved["constraint_filtered_count"] == result["constraint_filtered_count"] == 2 - len(expected)
    assert saved.get("constraint_failure_counts") == result.get("constraint_failure_counts")
    if minimum == 0.5:
        assert saved["constraint_failure_counts"] == {"gc_below_min": 1}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "-Infinity", "NaN",
                                    pytest.param(10**400, id="overflow"), False, True])
def test_router_rejects_nonfinite_measurements(value):
    assert _parse_float(value) is None
    assert _parse_float("0") == 0.0
