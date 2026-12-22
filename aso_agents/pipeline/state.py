"""Store checkpoints and events, track progress and recover interrupted runs."""

import errno
import json
import os
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import runtime as runtime_services
from .runtime import _coerce_bool
from aso_agents.artifact_io import controller_json
from aso_agents.planning_inputs import planning_inputs
from aso_agents.run_layout import (
    ARTIFACTS_DIRNAME, canonical_run_path, CONTROLLER_DIRNAME, ensure_run_parent,
    iter_run_path_candidates, resolve_run_path,
)
from aso_agents.transcript_chooser_agent import EnsemblServiceError, FrozenDependencyUnavailableError


def _timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"State file is not a JSON object: {path}")
    return payload


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass


def _prune_snapshot_dir(snapshot_dir: Path, keep_last: int = 6) -> int:
    removed = 0
    try:
        snapshots = sorted(snapshot_dir.glob("*.json"))
    except Exception:
        return removed
    excess = max(0, len(snapshots) - max(0, int(keep_last)))
    for snapshot_path in snapshots[:excess]:
        try:
            snapshot_path.unlink()
            removed += 1
        except Exception:
            continue
    return removed


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = _timestamp()
    _atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2),
    )


def _run_path(run_dir: Any, *parts: str) -> Path:
    return resolve_run_path(run_dir, *parts)


def _write_run_path(run_dir: Any, *parts: str) -> Path:
    return canonical_run_path(run_dir, *parts)


def _expand_known_artifact_paths(root: Path, selected: List[Path]) -> List[str]:
    expanded: List[str] = []
    seen: Set[str] = set()
    for path in selected:
        try:
            parts = path.relative_to(root).parts
        except Exception:
            parts = (path.name,)
        if not parts:
            continue
        for candidate in iter_run_path_candidates(root, *parts):
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            expanded.append(key)
    return expanded


def _event(state: Dict[str, Any], phase: str, message: str, level: str = "info") -> None:
    events = state.setdefault("events", [])
    if not isinstance(events, list):
        events = []
        state["events"] = events
    events.append(
        {
            "ts": _timestamp(),
            "phase": phase,
            "level": level,
            "message": message,
        }
    )
    # Keep recent history bounded.
    if len(events) > 200:
        del events[:-200]


_RENAMED_GOAL_DIR_RE = re.compile(r"^(goal_\d+)_GOAL$")


def _resolve_renamed_goal_state_path(path: Path) -> Optional[Path]:
    """Follow goal_*_GOAL -> goal_*_<GENE> renames for a nested agentic state path."""
    match_index: Optional[int] = None
    prefix = ""
    for idx, part in enumerate(path.parts):
        match = _RENAMED_GOAL_DIR_RE.match(part)
        if not match:
            continue
        match_index = idx
        prefix = match.group(1)
        break
    if match_index is None or not prefix:
        return None
    parent = Path(*path.parts[:match_index]) if match_index > 0 else Path(".")
    if not parent.is_dir():
        return None
    suffix_parts = path.parts[match_index + 1 :]
    old_name = path.parts[match_index]
    try:
        siblings = [
            child
            for child in parent.iterdir()
            if child.is_dir() and child.name.startswith(f"{prefix}_") and child.name != old_name
        ]
    except OSError:
        return None
    found: List[Path] = []
    for sibling in siblings:
        candidate = sibling.joinpath(*suffix_parts) if suffix_parts else sibling
        if candidate.exists():
            found.append(candidate)
            continue
        if suffix_parts and str(suffix_parts[0]).startswith("agentic_"):
            relocated = sibling.joinpath(ARTIFACTS_DIRNAME, CONTROLLER_DIRNAME, *suffix_parts)
            if relocated.exists():
                found.append(relocated)
    if not found:
        return None
    found.sort(key=lambda item: item.stat().st_mtime if item.exists() else 0, reverse=True)
    return found[0]


def _state_path_to_obj(state_path: str) -> Path:
    path = Path(state_path).expanduser()
    if not path.is_absolute():
        path = (runtime_services._repo_root() / path).resolve()
    if path.exists():
        return path
    relocated = _resolve_renamed_goal_state_path(path)
    if relocated is not None:
        return relocated
    return path


def _load_state(state_path: str) -> Dict[str, Any]:
    from . import tasks as task_results
    path = _state_path_to_obj(state_path)
    if not path.exists():
        raise FileNotFoundError(f"run state not found: {path}")
    try:
        state = _read_json(path)
        if isinstance(state, dict):
            task_results._ensure_v2_request_metadata(state)
        return state
    except json.JSONDecodeError:
        snapshot_dir = path.parent / "state_snapshots"
        if snapshot_dir.exists():
            for snapshot_path in sorted(snapshot_dir.glob("*.json"), reverse=True):
                try:
                    recovered = _read_json(snapshot_path)
                except Exception:
                    continue
                recovered["_state_recovered_from_snapshot"] = str(snapshot_path)
                if isinstance(recovered, dict):
                    task_results._ensure_v2_request_metadata(recovered)
                return recovered
        raise


def _save_state(state_path: str, state: Dict[str, Any], snapshot_reason: str = "update") -> None:
    from . import planning as action_plan, tasks as task_results
    path = _state_path_to_obj(state_path)
    reason_slug = re.sub(r"[^a-z0-9]+", "_", (snapshot_reason or "update").strip().lower()).strip("_") or "update"
    snapshot_seq = int(state.get("snapshot_seq") or 0) + 1
    snapshot_dir = path.parent / "state_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_dir / f"{snapshot_seq:04d}_{reason_slug}.json"
    state["snapshot_seq"] = snapshot_seq
    state["last_snapshot_path"] = str(snapshot_path)
    state["last_snapshot_reason"] = snapshot_reason
    with planning_inputs():
        task_results._ensure_v2_request_metadata(state)
        try:
            state["planning"] = action_plan._actions_for_current_request(state)
        except Exception:
            pass
    run_dir = state.get("run_dir")
    task_index = state.get("task_index")
    if isinstance(run_dir, str) and run_dir.strip() and isinstance(task_index, dict) and task_index:
        try:
            task_index_path = _write_run_path(run_dir.strip(), "task_index.json")
            ensure_run_parent(task_index_path)
            task_index_path.write_text(
                json.dumps(task_index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
    state["updated_at"] = _timestamp()
    payload_json = controller_json(state)
    try:
        _atomic_write_text(path, payload_json)
    except OSError as exc:
        if exc.errno == errno.ENOSPC and _prune_snapshot_dir(snapshot_dir, keep_last=2):
            _atomic_write_text(path, payload_json)
        else:
            raise
    try:
        _atomic_write_text(snapshot_path, payload_json)
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            _prune_snapshot_dir(snapshot_dir, keep_last=4)
        else:
            raise
    else:
        _prune_snapshot_dir(snapshot_dir, keep_last=20)


def _agentic_progress_signature(state_path: Optional[str]) -> Optional[Tuple[Any, ...]]:
    if not isinstance(state_path, str) or not state_path.strip():
        return None
    try:
        payload = _read_json(_state_path_to_obj(state_path))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    routing = payload.get("routing") if isinstance(payload.get("routing"), dict) else {}
    jobs = routing.get("jobs") if isinstance(routing.get("jobs"), list) else []
    routing_signature: List[Tuple[str, int, int]] = []
    for job in jobs[:32]:
        if not isinstance(job, dict):
            continue
        routing_signature.append(
            (
                str(job.get("job_id") or "").strip(),
                int(job.get("next_goal_index") or 0),
                int(job.get("total_steps") or 0),
            )
        )
    last_tool_raw = payload.get("last_tool")
    last_tool_name = ""
    last_tool_status = ""
    if isinstance(last_tool_raw, dict):
        last_tool_name = str(last_tool_raw.get("tool") or "").strip()
        last_tool_status = str(last_tool_raw.get("status") or "").strip()
    else:
        last_tool_name = str(last_tool_raw or "").strip()
        history = payload.get("tool_history") if isinstance(payload.get("tool_history"), list) else []
        for entry in reversed(history):
            if not isinstance(entry, dict):
                continue
            if str(entry.get("tool") or "").strip() == last_tool_name:
                last_tool_status = str(entry.get("status") or "").strip()
                break
    active_runner = payload.get("active_runner") if isinstance(payload.get("active_runner"), dict) else {}
    return (
        int(payload.get("snapshot_seq") or 0),
        str(payload.get("updated_at") or ""),
        str(payload.get("status") or ""),
        str(payload.get("phase") or ""),
        last_tool_name,
        last_tool_status,
        str(active_runner.get("tool") or ""),
        int(active_runner.get("pid") or 0),
        str(active_runner.get("heartbeat_at") or ""),
        int(routing.get("job_index") or 0),
        int(routing.get("total_jobs") or 0),
        tuple(routing_signature),
    )


def _run_agentic_pipeline_to_terminal(
    *,
    run_agentic_pipeline: Any,
    user_request: str,
    existing_state_path: Optional[str],
    clarification_answers: Optional[List[Dict[str, Any]]],
    clarification_answer_summary: str,
    flags: Dict[str, Any],
    max_steps: int,
) -> Dict[str, Any]:
    from . import references as reference_checks
    current_state_path = str(existing_state_path or "").strip() or None
    pending_answers = deepcopy(clarification_answers) if isinstance(clarification_answers, list) else None
    pending_summary = str(clarification_answer_summary or "").strip()
    reference_data_root = ""
    if not reference_data_root and current_state_path:
        try:
            state_payload = _read_json(_state_path_to_obj(current_state_path))
            if isinstance(state_payload, dict):
                reference_data_root = str(state_payload.get("reference_data_root") or "").strip()
        except Exception:
            reference_data_root = ""
    if reference_data_root:
        reference_checks._apply_reference_data_root_choice(reference_data_root)
    controller_pass_limit = max(64, int(max_steps) * 4)
    controller_stall_limit = 3
    controller_passes = 0
    controller_stalled_passes = 0
    last_progress_signature = _agentic_progress_signature(current_state_path)
    agentic_result: Dict[str, Any] = {}

    while controller_passes < controller_pass_limit:
        controller_passes += 1
        agentic_result = run_agentic_pipeline(
            user_request=user_request,
            skip_router=bool(flags.get("skip_router", False)),
            skip_shortlist=bool(flags.get("skip_shortlist", False)),
            skip_ensembl_check=bool(flags.get("skip_ensembl_check", False)),
            router_max_steps=int(flags.get("router_max_steps") or 25),
            router_log_tool_calls=bool(flags.get("router_log_tool_calls", False)),
            router_debug_dir=str(flags.get("router_debug_dir") or "").strip(),
            router_print_summary=bool(flags.get("router_print_summary", False)),
            existing_state_path=current_state_path,
            clarification_answers=pending_answers,
            clarification_answer_summary=pending_summary,
            max_steps=max_steps,
        )
        status = str(agentic_result.get("status") or "").strip().lower()
        if status != "in_progress":
            return agentic_result
        state_path_for_resume = str(agentic_result.get("state_path") or "").strip()
        if not state_path_for_resume:
            break
        current_state_path = state_path_for_resume
        progress_signature = _agentic_progress_signature(current_state_path)
        if progress_signature is not None and progress_signature == last_progress_signature:
            controller_stalled_passes += 1
        else:
            controller_stalled_passes = 0
            last_progress_signature = progress_signature
        if controller_stalled_passes >= controller_stall_limit:
            break
        pending_answers = None
        pending_summary = ""

    agentic_result = dict(agentic_result)
    agentic_result["status"] = "fatal"
    if controller_stalled_passes >= controller_stall_limit:
        agentic_result["error"] = {
            "kind": "controller_stalled_no_progress",
            "message": f"Controller remained in_progress without state progress for {controller_stall_limit} consecutive passes.",
            "controller_stall_limit": controller_stall_limit,
        }
    else:
        agentic_result["error"] = {
            "kind": "controller_pass_limit_exceeded",
            "message": f"Controller remained in_progress after {controller_pass_limit} passes.",
            "controller_pass_limit": controller_pass_limit,
        }
    return agentic_result


def _next_stage_attempt(state: Dict[str, Any], stage_name: str) -> int:
    attempts = state.get("stage_attempts")
    if not isinstance(attempts, dict):
        attempts = {}
        state["stage_attempts"] = attempts
    current = int(attempts.get(stage_name) or 0)
    nxt = current + 1
    attempts[stage_name] = nxt
    return nxt


def _max_stage_retries(state: Dict[str, Any]) -> int:
    policy = state.get("retry_policy")
    if not isinstance(policy, dict):
        return 1
    try:
        value = int(policy.get("max_stage_retries", 1))
    except Exception:
        value = 1
    return max(0, value)


def _max_external_service_retries(state: Dict[str, Any]) -> int:
    policy = state.get("retry_policy")
    if not isinstance(policy, dict):
        policy = {}
    try:
        value = int(policy.get("max_external_service_retries", 8))
    except Exception:
        value = 8
    return max(_max_stage_retries(state), value)


def _is_retryable_ensembl_service_error(exc: BaseException) -> bool:
    if isinstance(exc, EnsemblServiceError):
        return bool(getattr(exc, "retryable", True))
    return False


def _ensembl_resolution_failure_details(exc: BaseException, run_dir: str) -> Dict[str, Any]:
    details: Dict[str, Any] = {"run_dir": run_dir}
    if isinstance(exc, FrozenDependencyUnavailableError):
        details["failure_class"] = "infrastructure"
        details["failure_reason"] = "frozen_dependency_unavailable"
        details["retryable_external_service"] = False
        details["external_service"] = "local_reference_bundle"
        return details
    if _is_retryable_ensembl_service_error(exc):
        details["failure_class"] = "infrastructure"
        details["failure_reason"] = "external_service_unavailable"
        details["retryable_external_service"] = True
        details["external_service"] = "ensembl"
    return details


def _error_has_retryable_external_service(error: Any) -> bool:
    if not isinstance(error, dict):
        return False
    if "retryable_external_service" in error:
        return _coerce_bool(error.get("retryable_external_service")) is True
    if error.get("isoform_resolution_error") not in (None, ""):
        return True
    if str(error.get("kind") or "").strip() == "gene_preflight_unavailable":
        return True
    child_result = error.get("child_result")
    if isinstance(child_result, dict):
        if _error_has_retryable_external_service(child_result.get("last_error")):
            return True
        if _error_has_retryable_external_service(child_result.get("error")):
            return True
    return False


def _external_service_can_retry(
    state: Dict[str, Any],
    error: Any,
    stage_name: str,
) -> bool:
    from . import planning as action_plan
    return bool(
        _error_has_retryable_external_service(error)
        and action_plan._stage_attempt_count(state, stage_name) <= _max_external_service_retries(state)
    )


def _record_replay_command(
    state: Dict[str, Any],
    *,
    stage: str,
    attempt: int,
    command: List[str],
    result: Dict[str, Any],
    log_path: str,
) -> None:
    replay = state.get("replay")
    if not isinstance(replay, dict):
        replay = {}
        state["replay"] = replay
    commands = replay.get("commands")
    if not isinstance(commands, list):
        commands = []
        replay["commands"] = commands
    commands.append(
        {
            "ts": _timestamp(),
            "stage": stage,
            "attempt": attempt,
            "command": command,
            "returncode": result.get("returncode"),
            "elapsed_sec": result.get("elapsed_sec"),
            "log_path": log_path,
        }
    )
    if len(commands) > 300:
        del commands[:-300]


def _write_stage_log(state_dir: Path, filename: str, command: List[str], result: Dict[str, Any]) -> str:
    path = state_dir / filename
    lines = [
        f"timestamp: {_timestamp()}",
        f"command: {' '.join(command)}",
        f"returncode: {result.get('returncode')}",
        f"elapsed_sec: {result.get('elapsed_sec')}",
        "",
        "STDOUT:",
        result.get("stdout", ""),
        "",
        "STDERR:",
        result.get("stderr", ""),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def _core_artifact_paths(run_dir: str) -> Dict[str, str]:
    """Resolve the current layout without reading the analysis inputs."""
    run_path = Path(run_dir).expanduser()
    return {
        "goal_intake_json": str(_run_path(run_path, "goal_intake.json")),
        "structured_goal_json": str(_run_path(run_path, "structured_goal.json")),
        "request_envelope_json": str(_run_path(run_path, "request_envelope.json")),
        "report_md": str(_run_path(run_path, "report.md")),
        "report_html": str(_run_path(run_path, "report.html")),
        "composite_report_md": str(_run_path(run_path, "composite_report.md")),
        "composite_report_json": str(_run_path(run_path, "composite_report.json")),
        "task_index_json": str(_run_path(run_path, "task_index.json")),
        "strategy_router_summary_json": str(_run_path(run_path, "strategy_router_summary.json")),
        "steric_regions_bed": str(_run_path(run_path, "steric_regions.bed")),
        "tiling_config_json": str(_run_path(run_path, "tiling_config.json")),
        "tiling_dir": str(_run_path(run_path, "tiling")),
        "tiling_results_json": str(_run_path(run_path, "tiling", "tiles.json")),
        "initial_filtering_json": str(_run_path(run_path, "tiling", "initial_filtering_tiles.json")),
        "steric_uniqueness_json": str(_run_path(run_path, "tiling", "steric_scored_uniqueness.json")),
        "steric_scored_tiles_json": str(_run_path(run_path, "tiling", "scored_tiles.json")),
        "steric_uniqueness_csv": str(_run_path(run_path, "tiling", "steric_uniqueness_ranked.csv")),
        "strategy_routes_dir": str(_run_path(run_path, "strategy_routes")),
        "strategy_router_debug_dir": str(_run_path(run_path, "strategy_router_debug")),
        "splicing_eval_csv": str(_run_path(run_path, "splice_site_comparisons.csv")),
        "generated_aso_set_json": str(_run_path(run_path, "generated_aso_set.json")),
        "generated_filter_trace_json": str(_run_path(run_path, "generated_filter_trace.json")),
        "candidate_assessments_json": str(_run_path(run_path, "candidate_assessments.json")),
        "recommended_shortlist_json": str(_run_path(run_path, "recommended_shortlist.json")),
        "recommended_shortlist_csv": str(_run_path(run_path, "recommended_shortlist.csv")),
        "recommended_shortlist_md": str(_run_path(run_path, "recommended_shortlist.md")),
    }


def _core_artifact_files(run_dir: str) -> Dict[str, Any]:
    paths = _core_artifact_paths(run_dir)
    return {"paths": paths, "exists": {key: Path(path).exists() for key, path in paths.items()}}


def _discover_core_artifacts(run_dir: str) -> Dict[str, Any]:
    from . import jobs as design_jobs, stage as stage_control
    run_path = Path(run_dir).expanduser()
    files = _core_artifact_files(run_dir)
    exists = files["exists"]
    context = stage_control._goal_payload_context(str(run_path))
    final_payload = context.get("final_payload") if isinstance(context, dict) else {}
    structured_goal = context.get("structured_goal") if isinstance(context, dict) else {}
    if not isinstance(final_payload, dict):
        final_payload = {}
    if not isinstance(structured_goal, dict):
        structured_goal = {}
    tiling_results = final_payload.get("tiling_results") if isinstance(final_payload.get("tiling_results"), dict) else {}
    gapmer_results = (
        final_payload.get("gapmer_tiling_results")
        if isinstance(final_payload.get("gapmer_tiling_results"), dict)
        else {}
    )
    splice_transformer = (
        tiling_results.get("splice_transformer")
        if isinstance(tiling_results, dict) and isinstance(tiling_results.get("splice_transformer"), dict)
        else {}
    )
    steric_uniqueness_jobs = design_jobs._steric_jobs_requiring_uniqueness(final_payload, structured_goal)
    steric_router_jobs = design_jobs._steric_jobs_requiring_splice_router(final_payload, structured_goal)
    per_job_routing_present = bool(
        steric_router_jobs
        and design_jobs._design_results_cover_for_jobs(
            final_payload,
            "steric",
            "strategy_router_summary_json",
            steric_router_jobs,
        )
    )
    stage_markers = {
        "has_steric_rows": bool(isinstance(final_payload.get("steric_bed"), dict) and final_payload.get("steric_bed", {}).get("rows")),
        "has_tiling_config": bool(
            isinstance(final_payload.get("tiling_config"), dict)
            or bool(exists.get("tiling_config_json"))
        ),
        "has_gapmer_regions": bool(
            isinstance(final_payload.get("gapmer_region_bed"), dict)
            and isinstance(final_payload.get("gapmer_region_bed", {}).get("rows"), list)
            and bool(final_payload.get("gapmer_region_bed", {}).get("rows"))
        ),
        "has_tiling_results": bool(isinstance(tiling_results, dict) and tiling_results and not tiling_results.get("error")),
        "has_steric_collect": bool(isinstance(tiling_results, dict) and tiling_results.get("json_path")),
        "has_steric_initial_filtering": bool(
            isinstance(tiling_results, dict)
            and isinstance(tiling_results.get("initial_filtering"), dict)
            and isinstance(tiling_results.get("initial_filtering", {}).get("passed"), dict)
            and tiling_results.get("initial_filtering", {}).get("passed", {}).get("path")
        ),
        "has_steric_expression": bool(
            isinstance(tiling_results, dict)
            and isinstance(tiling_results.get("initial_filtering"), dict)
            and isinstance(tiling_results.get("initial_filtering", {}).get("off_target_expression"), dict)
        ),
        "has_steric_uniqueness": bool(
            (
                isinstance(tiling_results, dict)
                and (
                    tiling_results.get("uniqueness_scored_path")
                    or tiling_results.get("uniqueness_csv")
                )
            )
            or (
                bool(steric_uniqueness_jobs)
                and design_jobs._design_results_cover_for_jobs(
                    final_payload,
                    "steric",
                    "uniqueness_scored_path",
                    steric_uniqueness_jobs,
                )
            )
        ),
        "has_steric_scoring": bool(
            tiling_results.get("initial_filtering")
            or tiling_results.get("uniqueness_scored_path")
            or tiling_results.get("scored_tiles_path")
        ),
        "has_splice_eval": bool(
            isinstance(splice_transformer, dict)
            and splice_transformer
            and not splice_transformer.get("skipped")
            and (splice_transformer.get("path") or splice_transformer.get("evaluated") or tiling_results.get("scored_tiles_path"))
        ),
        "has_gapmer_tiling": bool(isinstance(gapmer_results, dict) and gapmer_results and not gapmer_results.get("error")),
        "has_gapmer_scoring": bool(
            isinstance(gapmer_results, dict)
            and (
                gapmer_results.get("uniqueness_scored_path")
                or gapmer_results.get("scored_tiles_path")
                or gapmer_results.get("uniqueness_csv")
            )
        ),
        "has_report_payload": bool(isinstance(final_payload.get("report_payload"), dict)),
        "has_report_markdown": bool(exists.get("report_md")),
        "has_report_html": bool(exists.get("report_html")),
        "has_routing": bool(
            _run_path(run_path, "strategy_router_summary.json").exists()
            or per_job_routing_present
        ),
    }
    return {**files, "markers": stage_markers}


def _mark_last_tool(state: Dict[str, Any], tool_name: str, result_status: Optional[str] = None) -> None:
    state["last_tool"] = tool_name
    history = state.get("tool_history")
    if not isinstance(history, list):
        history = []
        state["tool_history"] = history
    entry: Dict[str, Any] = {"ts": _timestamp(), "tool": tool_name}
    if result_status:
        entry["status"] = result_status
    history.append(entry)
    if len(history) > 400:
        del history[:-400]
