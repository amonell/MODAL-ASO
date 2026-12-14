"""Exercise the same interface in an empty user directory without model calls."""
from pathlib import Path
import json
import socket

import pytest

from aso_agents.cli import main
from test_offline_table_audit import replay, row, setup_plan


def test_tutorial_and_edited_replay(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "ASO_LLM_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("Unexpected network request"))
    monkeypatch.setattr("aso_agents.cli._run", lambda *_: pytest.fail("Unexpected agent invocation"))
    assert main(["plan", "example", "--out", "saved.json"]) == 0
    original = Path("saved.json").read_bytes()
    assert main(["plan", "inspect", "saved.json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["measured_rows_by_site"] == {"event": 3, "protected": 2}
    assert main(["plan", "export", "saved.json", "--site", "event", "--direction", "increase",
                 "--minimum-delta", "0.10", "--protect", "protected", "0.05", "--out", "plan.json"]) == 0
    assert main(["plan", "validate", "plan.json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"valid": True, **info}
    report = replay(Path("plan.json"), Path("result.json"))
    assert (report["input_rows"], report["primary_site_measured_rows"]) == (4, 3)
    assert [r["aso_id"] for r in report["rows"]] == ["row-B"]
    assert [r["selected"] for r in report["decisions"]] == [False, True, False, False]
    assert report["decisions"][-1]["primary"]["status"] == "unmeasured"

    changed = json.loads(Path("plan.json").read_bytes())
    changed["minimum_delta"] = .15
    Path("edited.json").write_text(json.dumps(changed))
    other = replay(Path("edited.json"), Path("second.json"))
    assert other["selected_count"] == 0 and other["primary_site_measured_rows"] == 3
    assert other["plan_sha256"] != report["plan_sha256"]
    assert Path("saved.json").read_bytes() == original


@pytest.mark.parametrize("outside", [True, False])
def test_unconfigured_shared_context_is_visible_instead_of_silent(tmp_path, outside):
    values = {"shared_context_label": "other" if outside else "protected",
              "shared_context_abs_delta": .8}
    _, plan, out = setup_plan(tmp_path, [row("a", .4, **values)])
    data = replay(plan, out)
    assert data["decisions"][0]["shared_context_blocked"] is outside
    assert data["selected_count"] == int(not outside)


@pytest.mark.parametrize("field,value", [
    ("version", True), ("scored_table", None), ("scored_table", []), ("sha256", None),
    ("minimum_delta", True), ("minimum_delta", 0), ("minimum_delta", -1), ("minimum_delta", 1.5),
    ("primary_site", "missing"), ("direction", ["increase"]), ("direction", "other"),
    ("safeguards", None),
    ("safeguards", [{"label": "event", "max_abs_delta": 0}]),
    ("safeguards", [{"label": "protected", "max_abs_delta": False}]),
    ("safeguards", [{"label": "protected", "max_abs_delta": 2}]),
    ("safeguards", [{"label": "protected", "max_abs_delta": 0}] * 2),
    ("other", "unknown"),
])
def test_wrong_plan_never_publishes_results(tmp_path, field, value):
    _, plan, out = setup_plan(tmp_path, [row("a", .4)])
    data = json.loads(plan.read_bytes())
    data[field] = value
    plan.write_text(json.dumps(data))
    assert main(["plan", "validate", str(plan)]) == 1
    assert main(["plan", "run", str(plan), "--out", str(out)]) == 1
    assert not out.exists()


def test_uses_relative_table_and_never_overwrites_existing_files(tmp_path, monkeypatch):
    table, plan, out = setup_plan(tmp_path, [row("a", .5)])
    table_bytes, plan_bytes = table.read_bytes(), plan.read_bytes()
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    first = replay(plan, out)
    assert first["selected_count"] == 1
    for target in (table, out, plan):
        assert main(["plan", "run", str(plan), "--out", str(target)]) == 1
    assert first == json.loads(out.read_bytes())
    assert main(["plan", "example", "--out", str(table)]) == 1
    assert table.read_bytes() == table_bytes and plan.read_bytes() == plan_bytes
    table.write_bytes(table_bytes + b"\n")
    assert main(["plan", "validate", str(plan)]) == 1
    assert main(["plan", "run", str(plan), "--out", "absent.json"]) == 1
    assert not Path("absent.json").exists()


def test_duplicate_json_fields_and_ambiguous_site_names_are_rejected(tmp_path):
    table, plan, out = setup_plan(tmp_path, [row("a", .5)])
    plan.write_text('{"direction":"decrease",' + plan.read_text()[1:])
    assert main(["plan", "run", str(plan), "--out", str(out)]) == 1
    for data in [{"rows": [row("a", .4, delta_names="event, event")]},
                 {"rows": [{"delta_names": ["a,b"]}]}, {"rows": ["unexpected"]}, {"rows": {}}]:
        table.write_text(json.dumps(data))
        assert main(["plan", "inspect", str(table)]) == 1


def test_list_cells_keep_their_position_and_gaps(tmp_path):
    r = row("list", .8, delta_names=["event", "protected"],
            delta_deletion=[None, 0], delta_replacement=[.11, .0])
    _, plan, out = setup_plan(tmp_path, [r])
    report = replay(plan, out)
    assert report["rows"] == [r]
    assert report["decisions"][0]["primary"]["delta_deletion"] is None
    assert report["decisions"][0]["safeguards"][0]["delta_deletion"] == 0


@pytest.mark.parametrize("raw,state", [(.0999, "below_threshold"), (.101, "pass"), (None, "unmeasured")])
def test_use_original_site_values_before_display_rounding(tmp_path, raw, state):
    point = {"site_kind": "donor", "donor": {"position": 99, "chrom": "chr1", "strand": "+"},
             "evaluation_status": "evaluated" if raw is not None else "outside_evaluated_window",
             "delta_donor_deletion": raw, "window_bp": 2}
    r = {"delta_names": "donor@99", "delta_deletion": "0.10", "splice_site_deltas": [point]}
    table, plan, out = (tmp_path / n for n in ("table.json", "plan.json", "result.json"))
    table.write_text(json.dumps({"rows": [r]}))
    assert main(["plan", "export", str(table), "--site", "donor@99", "--direction", "increase",
                 "--minimum-delta", ".10", "--out", str(plan)]) == 0
    data = replay(plan, out)
    assert data["decisions"][0]["primary"]["status"] == state
    assert data["selected_count"] == (state == "pass")
