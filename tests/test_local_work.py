"""An oversized automatic search must not consume the rest of an invocation."""
import fcntl
import json
from pathlib import Path
import os
import sys
import time

import pytest

from aso_agents import gpu_resources, local_work, review_limits as limits, splice_recovery
from aso_agents.provider_recovery import ProviderInterruption, interruptible_turn

from aso_agents.pipeline import regions as pipeline_regions
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import tiling as pipeline_tiling


AUTO = {"design_programs": [{"targeting_policy": "exploratory_derived"}]}


def group(tmp_path, label, rows, size):
    p = tmp_path / (label + ".bed")
    p.write_text("".join(f"chrom\t{a}\t{b}\t{label}\t0\t-\n" for a, b in rows))
    return {"config": {"tile_len": size, "bed_path": str(p)}}


def test_preflight_counts_overlapping_windows_short_intervals_and_separate_chemistries(tmp_path):
    configs = [group(tmp_path, "a", [(0, 8), (4, 8), (1, 4)], 4), group(tmp_path, "b", [(0, 8)], 6)]
    before = [Path(g["config"]["bed_path"]).read_bytes() for g in configs]
    with limits.pipeline_window(limits.run_allowance({limits.TILING_ROWS: "8"})):
        with pytest.raises(ProviderInterruption, match="9 starting positions in 4 windows") as exc:
            with interruptible_turn():
                local_work.check_automatic_tiling(AUTO, configs)
        assert exc.value.reason == "automatic_tiling_size" and "ASO_RUN_MAX_AUTO_TILES=9" in str(exc.value)
        assert local_work.check_automatic_tiling({"design_programs": [{"targeting_policy": "explicit"}]},
                                                configs) is None
    with limits.pipeline_window(limits.run_allowance({limits.TILING_ROWS: "9"})):
        assert local_work.check_automatic_tiling(AUTO, configs) == 9
    assert [Path(g["config"]["bed_path"]).read_bytes() for g in configs] == before
    assert local_work.check_automatic_tiling(AUTO, configs) is None
    with pytest.raises(ValueError, match=limits.TILING_ROWS):
        limits.run_allowance({limits.TILING_ROWS: "0"})


def test_preflight_blocks_all_groups_before_snakemake(tmp_path, monkeypatch):
    from aso_agents import pipeline_tools as pipeline
    from aso_agents import preservation_window
    configs = [group(tmp_path, "a", [(0, 500)], 20), group(tmp_path, "b", [(0, 10000)], 20)]
    goal = {**AUTO, "steric_bed": {"rows": [["x", 0, 500, "a", 0, "-"]]}}
    state = {}
    monkeypatch.setattr(pipeline_stage, "_prepare_execution_stage",
                        lambda **kw: {"status": "ok", "run_dir": str(tmp_path), "state": state})
    monkeypatch.setattr(pipeline_stage, "_artifact_markers_for_run", lambda root: {})
    monkeypatch.setattr(pipeline_tiling, "_load_goal_context_from_run_dir",
                        lambda root: {"structured_goal": goal, "payload": {}, "final_payload": {}})
    monkeypatch.setattr(pipeline_tiling, "_materialize_atomic_homopolymer_constraints", lambda **kw: None)
    monkeypatch.setattr(preservation_window, "plan_conflicts", lambda *a, **kw: [])
    monkeypatch.setattr(pipeline_regions, "_emit_steric_group_tiling_configs", lambda **kw: {"configs": configs})
    monkeypatch.setattr(local_work, "run_local", lambda *a, **kw: pytest.fail("unexpected work"))
    with limits.pipeline_window(limits.run_allowance({})), pytest.raises(ProviderInterruption) as exc:
        with interruptible_turn():
            pipeline.tool_run_steric_tiling(state_path="state.json")
    assert exc.value.reason == "automatic_tiling_size" and "10,462" in str(exc.value)
    assert "stage_attempts" not in state


def test_local_time_before_first_model_turn_and_on_explicit_resume(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(limits, "monotonic", lambda: clock[0])
    allowance = limits.run_allowance({limits.RUN_SECONDS: "4"})
    with limits.pipeline_window(allowance):
        assert limits.local_seconds() == 4
        clock[0] += 2
        assert limits.local_seconds() == 2
    clock[0] += 100  # wait for user
    with limits.pipeline_window(allowance):
        assert limits.local_seconds() == 2
        clock[0] += 2
        with pytest.raises(ProviderInterruption) as pause:
            local_work.run_local(["unreachable-command"])
        assert pause.value.reason == "run_time_limit" and allowance.calls == 0
    assert limits.local_seconds() is None
    with limits.pipeline_window(), limits.review_window("nested", seconds=4):
        assert limits.local_seconds() == 4
        result = local_work.run_local([sys.executable, "-c", "import sys;print('out');print('err',file=sys.stderr);sys.exit(3)"],
                                      cwd=tmp_path)
        assert (result.returncode, result.stdout, result.stderr) == (3, "out\n", "err\n")
        clock[0] += 4
        with pytest.raises(ProviderInterruption) as pause:
            limits.local_seconds()
        assert pause.value.reason == "review_time_limit"


def test_run_discards_timed_out_helper_and_its_descendants(tmp_path):
    with limits.pipeline_window(limits.run_allowance({limits.RUN_SECONDS: "0.45"})):
        with pytest.raises(ProviderInterruption) as pause:
            with interruptible_turn():
                local_work.run_local("echo $$ > started; (sleep 0.75; touch late) & wait", shell=True, cwd=tmp_path)
        assert pause.value.reason == "run_time_limit"
    pid = int((tmp_path / "started").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    time.sleep(0.55)
    assert not (tmp_path / "late").exists()


def test_gpu_queue_respects_run_deadline(tmp_path, monkeypatch):
    lock = tmp_path / "gpu.lock"
    monkeypatch.setenv("ASO_SHARED_GPU_LOCK", str(lock))
    monkeypatch.setenv("ASO_RESOURCE_LOCK_ROOT", str(tmp_path / "resources"))
    monkeypatch.setattr(gpu_resources, "_cuda_context_failed", False)
    with lock.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with limits.pipeline_window(limits.run_allowance({limits.RUN_SECONDS: "0.2"})):
            with pytest.raises(ProviderInterruption) as pause:
                gpu_resources.splice_resource_limited(lambda: pytest.fail("lock already owned"))()
        assert pause.value.reason == "run_time_limit"
    assert gpu_resources.splice_resource_limited(lambda: "released")() == "released"


def test_gpu_recovery_preserves_a_paused_receipt(tmp_path, monkeypatch):
    clock = [12]
    monkeypatch.setattr(limits, "monotonic", lambda: clock[0])
    with limits.pipeline_window(limits.run_allowance({limits.RUN_SECONDS: "1"})):
        limits.local_seconds()
        clock[0] += 2
        with pytest.raises(ProviderInterruption), interruptible_turn():
            splice_recovery.run_in_fresh_process({"tiles_json_path": str(tmp_path / "tiles")}, "error")
    receipt, = tmp_path.glob("splice-recovery-*/receipt.json")
    assert json.loads(receipt.read_text())["status"] == "interrupted"
