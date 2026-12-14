"""A valid plan may still have no row with all the necessary observations."""
import hashlib
import json

import pytest

from aso_agents import review_plan
from aso_agents.cli import main
from test_offline_table_audit import replay, row, setup_plan


def coverage(plan, capsys):
    capsys.readouterr()
    assert main(["plan", "validate", str(plan), "--coverage"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["valid"] is True
    return data


def test_sites_with_measurements_on_different_rows_do_not_overlap(tmp_path, capsys):
    rows = [
        row("first", 0.23, "NA"),
        row("second", "NA", 0),
        row("third", 0.12, 0, splice_eval_status="skipped_no_backend_result"),
    ]
    table, plan, out = setup_plan(tmp_path, rows)
    snapshots = [p.read_bytes() for p in (table, plan)]
    data = coverage(plan, capsys)
    assert data["sha256"] == hashlib.sha256(snapshots[0]).hexdigest()
    assert data["measured_rows_by_site"] == {"event": 1, "protected": 1}
    assert not out.exists() and set(tmp_path.iterdir()) == {table, plan}
    info = data["measurement_coverage"]
    assert info["status"] == "no_joint_measurements"
    assert info["rows_with_all_required_values"] == 0
    assert info["rows_missing_required_values"] == 3
    assert info["rows_with_required_values_by_site"] == {"event": 1, "protected": 1}
    assert "No row" in info["message"]
    assert "threshold" in info["message"].lower()
    result = replay(plan, out)
    assert result["measurement_coverage"] == info
    assert result["selected_count"] == 0
    assert [p.read_bytes() for p in (table, plan)] == snapshots


@pytest.mark.parametrize("missing", ["NA", "", "NaN", "Inf", "-inf", None])
@pytest.mark.parametrize("column", ["delta_replacement", "delta_deletion"])
def test_protected_site_requires_both_values_even_when_the_other_is_zero(
    tmp_path, capsys, missing, column
):
    record = row("p", 0.22, 0)
    record[column] = [0.2, missing]
    table, plan, out = setup_plan(tmp_path, [record])
    data = coverage(plan, capsys)
    assert data["measured_rows_by_site"] == {"event": 1, "protected": 1}
    info = data["measurement_coverage"]
    assert info["status"] == "missing_site_measurements"
    assert info["rows_with_required_values_by_site"] == {"event": 1, "protected": 0}
    assert info["sites_missing_required_values"] == ["protected"]
    assert info["rows_with_all_required_values"] == 0
    result = replay(plan, out)
    assert result["measurement_coverage"] == info
    assert result["decisions"][0]["safeguards"][0]["status"] == "unmeasured"


@pytest.mark.parametrize("protected", [True, False])
@pytest.mark.parametrize("column", ["delta_replacement", "delta_deletion"])
def test_one_primary_value_counts_and_thresholds_do_not_change_coverage(
    tmp_path, capsys, protected, column
):
    record = row("p", 0.22, 0)
    record[column] = [None, 0]
    table, plan, out = setup_plan(tmp_path, [record, row("zero", 0, 0)], protected=protected)
    info = coverage(plan, capsys)["measurement_coverage"]
    assert info["status"] == "complete" and info["rows_with_all_required_values"] == 2
    assert info["rows_missing_required_values"] == 0 and not info["sites_missing_required_values"]
    assert info["rows_with_required_values_by_site"] == (
        {"event": 2, "protected": 2} if protected else {"event": 2}
    )
    assert replay(plan, out)["selected_count"] == 1
    edited = json.loads(plan.read_bytes())
    edited["minimum_delta"] = 0.30
    plan.write_text(json.dumps(edited))
    result = replay(plan, tmp_path / "changed.json")
    assert result["measurement_coverage"] == info
    assert result["selected_count"] == 0


def test_every_protection_required_on_same_row_and_one_scan(tmp_path, monkeypatch, capsys):
    entries = [
        ["0.2,0,0", "0.3,0,0"],
        ["0.2,0,NA", "0.3,0,0"],
        ["0.2,NA,0", "0.3,0,0"],
        ["0.2,0.9,0", "0.3,0,0"],
    ]
    table, plan, out = setup_plan(
        tmp_path,
        [
            {
                "aso_id": str(i),
                "delta_names": "event,protected,other",
                "delta_deletion": a,
                "delta_replacement": b,
            }
            for i, (a, b) in enumerate(entries)
        ],
    )
    spec = json.loads(plan.read_bytes())
    spec["safeguards"].append({"label": "other", "max_abs_delta": 0.05})
    plan.write_text(json.dumps(spec))
    called = []
    scan = review_plan.scan

    def spy(path, *args, **kwargs):
        called.append(path)
        return scan(path, *args, **kwargs)

    monkeypatch.setattr(review_plan, "scan", spy)
    validation = coverage(plan, capsys)
    assert called == [table]
    info = validation["measurement_coverage"]
    assert info["status"] == "partial"
    assert info["rows_with_all_required_values"] == info["rows_missing_required_values"] == 2
    assert info["rows_with_required_values_by_site"] == {"event": 4, "other": 3, "protected": 3}
    result = replay(plan, out)
    assert called == [table, table]
    assert result["measurement_coverage"] == info
    assert [record["aso_id"] for record in result["rows"]] == ["0"]
    assert result["decisions"][3]["safeguards"][0]["status"] == "outside_bound"


@pytest.mark.parametrize("bad", ["unknown_label", "digest", "changed_table", "duplicate"])
def test_never_publish_counts_for_an_invalid_plan_or_table(tmp_path, capsys, bad):
    table, plan, out = setup_plan(tmp_path, [row("first", 0.18)])
    spec = json.loads(plan.read_bytes())
    if bad == "unknown_label":
        spec["primary_site"] = "unknown"
    if bad == "digest":
        spec["sha256"] = "0" * 64
    if bad == "changed_table":
        table.write_bytes(table.read_bytes() + b" ")
    if bad == "duplicate":
        spec["safeguards"] *= 2
    plan.write_text(json.dumps(spec))
    capsys.readouterr()
    assert main(["plan", "validate", str(plan), "--coverage"]) == 1
    captured = capsys.readouterr()
    assert "measurement_coverage" not in captured.out
    assert main(["plan", "run", str(plan), "--out", str(out)]) == 1
    assert not out.exists()
