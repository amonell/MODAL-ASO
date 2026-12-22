"""Collect route outcomes, tabular exports and saved artifacts."""

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import state as run_state


def _routing_jobs_from_state(routing_state: Dict[str, Any], run_dir: str) -> List[Dict[str, Any]]:
    jobs = routing_state.get("jobs")
    normalized_jobs: List[Dict[str, Any]] = []
    if isinstance(jobs, list) and jobs:
        for job in jobs:
            if not isinstance(job, dict):
                continue
            planner_plan = job.get("planner_plan") if isinstance(job.get("planner_plan"), dict) else {}
            steps = planner_plan.get("steps") if isinstance(planner_plan.get("steps"), list) else []
            total_steps = int(job.get("total_steps") or len(steps) or 0)
            job_copy = dict(job)
            job_copy["planner_plan"] = planner_plan
            job_copy["total_steps"] = total_steps
            job_copy["next_goal_index"] = int(job_copy.get("next_goal_index") or 0)
            job_copy["goals"] = [entry for entry in (job_copy.get("goals") or []) if isinstance(entry, dict)]
            job_copy["step_results"] = [entry for entry in (job_copy.get("step_results") or []) if isinstance(entry, dict)]
            normalized_jobs.append(job_copy)
        if normalized_jobs:
            return normalized_jobs

    planner_plan = routing_state.get("planner_plan") if isinstance(routing_state.get("planner_plan"), dict) else {}
    steps = planner_plan.get("steps") if isinstance(planner_plan.get("steps"), list) else []
    total_steps = int(routing_state.get("total_steps") or len(steps) or 0)
    if total_steps <= 0 and not steps:
        return []
    return [
        {
            "job_id": str(routing_state.get("job_id") or "run_level_routing"),
            "job_label": str(routing_state.get("job_label") or "run-level routing"),
            "modality": str(routing_state.get("modality") or "steric"),
            "output_dir": str(routing_state.get("output_dir") or str(run_state._write_run_path(run_dir, "strategy_routes"))).strip(),
            "summary_path": str(routing_state.get("summary_path") or str(run_state._write_run_path(run_dir, "strategy_router_summary.json"))).strip(),
            "debug_dir": str(routing_state.get("debug_dir") or str(run_state._write_run_path(run_dir, "strategy_router_debug"))).strip(),
            "scored_tiles_path": str(routing_state.get("scored_tiles_path") or "").strip(),
            "planner_plan": planner_plan,
            "total_steps": total_steps,
            "next_goal_index": int(routing_state.get("next_goal_index") or 0),
            "goals": [entry for entry in (routing_state.get("goals") or []) if isinstance(entry, dict)],
            "step_results": [entry for entry in (routing_state.get("step_results") or []) if isinstance(entry, dict)],
        }
    ]


def _routing_jobs_totals(routing_jobs: List[Dict[str, Any]]) -> Dict[str, int]:
    total_steps = 0
    completed_steps = 0
    completed_jobs = 0
    for job in routing_jobs:
        if not isinstance(job, dict):
            continue
        planner_plan = job.get("planner_plan") if isinstance(job.get("planner_plan"), dict) else {}
        steps = planner_plan.get("steps") if isinstance(planner_plan.get("steps"), list) else []
        job_total = int(job.get("total_steps") or len(steps) or 0)
        job_next = max(0, int(job.get("next_goal_index") or 0))
        total_steps += job_total
        completed_steps += min(job_next, job_total)
        if job_total > 0 and job_next >= job_total:
            completed_jobs += 1
    return {
        "total_steps": total_steps,
        "completed_steps": completed_steps,
        "completed_jobs": completed_jobs,
        "total_jobs": len([job for job in routing_jobs if isinstance(job, dict)]),
    }


def _attach_route_tabular_exports(
    *,
    runtime: Any,
    goals: List[Dict[str, Any]],
) -> None:
    if not isinstance(goals, list) or not goals:
        return
    writer = getattr(runtime, "_write_strategy_route_csv", None)
    if not callable(writer):
        return
    for goal in goals:
        if not isinstance(goal, dict):
            continue
        output_path = str(goal.get("output_path") or "").strip()
        if not output_path:
            continue
        csv_path, csv_error = writer(output_path)
        if csv_path:
            goal["csv_path"] = csv_path
            excel_path = os.path.splitext(csv_path)[0] + ".xlsx"
            if os.path.exists(excel_path):
                goal["excel_path"] = excel_path
        if csv_error:
            goal["csv_error"] = csv_error


def _flatten_routing_jobs(routing_jobs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    goals: List[Dict[str, Any]] = []
    step_results: List[Dict[str, Any]] = []
    for job in routing_jobs:
        if not isinstance(job, dict):
            continue
        for goal in job.get("goals") or []:
            if isinstance(goal, dict):
                goals.append(dict(goal))
        for step in job.get("step_results") or []:
            if isinstance(step, dict):
                step_results.append(dict(step))
    return goals, step_results


def _next_pending_routing_job_index(
    routing_jobs: List[Dict[str, Any]],
    *,
    start_index: int = 0,
) -> Optional[int]:
    idx = max(0, int(start_index or 0))
    while idx < len(routing_jobs):
        job = routing_jobs[idx]
        if not isinstance(job, dict):
            idx += 1
            continue
        planner_plan = job.get("planner_plan") if isinstance(job.get("planner_plan"), dict) else {}
        steps = planner_plan.get("steps") if isinstance(planner_plan.get("steps"), list) else []
        total_steps = int(job.get("total_steps") or len(steps) or 0)
        next_goal_index = int(job.get("next_goal_index") or 0)
        if total_steps > 0 and next_goal_index < total_steps:
            return idx
        idx += 1
    return None


def _routing_executor_errors(step_results: List[Dict[str, Any]]) -> List[str]:
    errors: List[str] = []
    for entry in step_results:
        if not isinstance(entry, dict):
            continue
        result = entry.get("result")
        if isinstance(result, dict) and result.get("error"):
            errors.append(str(result.get("error")))
    return errors


def _build_routing_job_summary(
    *,
    job_state: Dict[str, Any],
    flags: Dict[str, Any],
) -> Dict[str, Any]:
    job_id = str(job_state.get("job_id") or "").strip() or "routing_job"
    job_label = str(job_state.get("job_label") or job_id).strip() or job_id
    planner_plan = job_state.get("planner_plan") if isinstance(job_state.get("planner_plan"), dict) else {}
    from ..route_attribution import summary_metadata
    summary: Dict[str, Any] = {
        "job_id": job_id,
        "job_label": job_label,
        "modality": str(job_state.get("modality") or "").strip(),
        "steps": [entry for entry in (job_state.get("step_results") or []) if isinstance(entry, dict)],
        "goals": [entry for entry in (job_state.get("goals") or []) if isinstance(entry, dict)],
        "planner_plan": planner_plan,
        "output_dir": str(job_state.get("output_dir") or "").strip(),
        "scored_tiles_path": str(job_state.get("scored_tiles_path") or "").strip(),
        "max_steps": int(flags.get("router_max_steps", 25) or 25),
        "meta": {
            "deterministic_router": False,
            "atomic_routing": True,
            "per_job": True,
            **summary_metadata(job_state.get("goals") or []),
        },
    }
    executor_errors = _routing_executor_errors(summary["steps"])
    if executor_errors:
        summary["executor_errors"] = executor_errors
        summary["error"] = "executor_step_errors"
    return summary


def _copy_routing_artifact(
    src_path: Any,
    dest_dir: Path,
    prefix: str,
    *,
    modality: str = "",
) -> Optional[str]:
    if not isinstance(src_path, str) or not src_path.strip():
        return None
    src = Path(src_path).expanduser()
    if not src.exists() or not src.is_file():
        return None
    safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(prefix or "").strip()).strip("._") or "route"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{safe_prefix}__{src.name}"
    shutil.copyfile(src, dest)
    modality_value = str(modality or "").strip().lower()
    if dest.suffix.lower() == ".json" and modality_value:
        try:
            payload = json.loads(dest.read_text(encoding="utf-8"))
        except Exception:
            payload = None
        if isinstance(payload, dict):
            payload["modality"] = modality_value
            routes = payload.get("routes")
            if isinstance(routes, list):
                for route in routes:
                    if isinstance(route, dict):
                        route["modality"] = modality_value
            dest.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    return str(dest)


def _write_json_artifact(path: Any, payload: Dict[str, Any]) -> Optional[str]:
    if not isinstance(path, str) or not path.strip():
        return None
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(target)


def _existing_routing_artifact_paths(root: Path) -> List[Path]:
    routing_paths: List[Path] = []
    steric_jobs_root = run_state._run_path(root, "steric_jobs")
    if steric_jobs_root.exists():
        for job_dir in steric_jobs_root.iterdir():
            if not job_dir.is_dir():
                continue
            routing_paths.extend(
                [
                    job_dir / "strategy_router_summary.json",
                    job_dir / "strategy_routes",
                    job_dir / "strategy_router_debug",
                ]
            )
    return routing_paths
