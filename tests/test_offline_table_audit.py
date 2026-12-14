"""Check offline use with fictional identifiers, including the published tutorial."""
from pathlib import Path
import hashlib
import json

import pytest

from aso_agents.cli import main


def row(name, effect, protected=0, **fields):
    return {"aso_id": name, "delta_names": "event,protected",
            "delta_deletion": f"{effect},{protected}", "delta_replacement": f"{effect},{protected}", **fields}


def setup_plan(tmp_path, rows, delta="0.1", direction="increase", protected=True):
    table = tmp_path / "saved.json"
    plan = tmp_path / "plan.json"
    result = tmp_path / "result.json"
    table.write_text(json.dumps({"rows": rows}))
    args = ["plan", "export", str(table), "--site", "event", "--direction", direction,
            "--minimum-delta", delta, "--out", str(plan)]
    if protected:
        args.extend(["--protect", "protected", "0.05"])
    assert main(args) == 0
    return table, plan, result


def replay(plan, result):
    assert main(["plan", "run", str(plan), "--out", str(result)]) == 0
    return json.loads(result.read_bytes())


@pytest.mark.parametrize("sign,direction", [(1, "increase"), (-1, "decrease")])
def test_report_all_rows_at_exact_cutoff_without_relaxing(tmp_path, sign, direction):
    rows = [row("a", sign * .70), row("b", sign * .14), row("c", sign * .1),
            row("d", sign * .0999), row("e", 0), row("f", -sign * .40)]
    table, plan, out = setup_plan(tmp_path, rows, direction=direction)
    data = replay(plan, out)
    assert data["primary_site_measured_rows"] == 6
    assert [r["aso_id"] for r in data["rows"]] == ["a", "b", "c"]
    assert data["plan"]["sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    assert data["plan_sha256"] == hashlib.sha256(plan.read_bytes()).hexdigest()


@pytest.mark.parametrize("limit,effect,expected", [
    (".004", ".005", 1), (".005", ".005", 1), (".0051", ".005", 0), (".1", ".03", 0),
])
def test_no_silent_minimum_or_fallback(tmp_path, limit, effect, expected):
    _, plan, out = setup_plan(tmp_path, [row("a", effect)], limit)
    assert replay(plan, out)["selected_count"] == expected


@pytest.mark.parametrize("status", ["skipped_no_nearby_splice_site", "skipped_no_backend_result",
                                    "failed", "not_evaluated"])
def test_old_numeric_cells_cannot_override_a_skipped_row(tmp_path, status):
    _, plan, out = setup_plan(tmp_path, [row("a", .88, splice_eval_status=status)])
    data = replay(plan, out)
    assert data["selected_count"] == data["primary_site_measured_rows"] == 0
    assert data["status"] == "unmeasured"


def test_unmeasured_protected_value_differs_from_zero(tmp_path):
    rows = [row("a", .4, "NA"), row("b", .3, 0), row("c", .2, -.05), row("d", .6, .07),
            row("e", .7, 0, delta_replacement=".7,NA")]
    _, plan, out = setup_plan(tmp_path, rows)
    data = replay(plan, out)
    assert [r["aso_id"] for r in data["rows"]] == ["b", "c"]
    assert [r["safeguards"][0]["status"] for r in data["decisions"]] == [
        "unmeasured", "pass", "pass", "outside_bound", "unmeasured"]
    assert [r["input_row"] for r in data["decisions"]] == list(range(1, 6))
