"""Assemble comparable candidate groups and summarize overlaps."""

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifacts as file_inventory, goal_validation as goal_checks, provided_inputs,
    runtime as runtime_services, stage as stage_control, state as run_state,
    task_graph as task_dependencies, tasks as task_results,
)
from aso_agents.evaluation_evidence import attach_measurement_references
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.report_inventories import collect_stage_inventories, comparison_rows
from aso_agents.report_rows import _optional_int
from aso_agents.reporting_contracts import generated_sequence_fields


def _canonical_gapmer_candidate_path(run_dir: str) -> Optional[Path]:
    try:
        context = stage_control._goal_payload_context(run_dir)
    except Exception:
        context = {}
    final_payload = context.get("final_payload") if isinstance(context.get("final_payload"), dict) else {}
    gapmer_results = (
        final_payload.get("gapmer_tiling_results")
        if isinstance(final_payload.get("gapmer_tiling_results"), dict)
        else {}
    )
    candidates = [
        gapmer_results.get("constraint_output_path"),
        gapmer_results.get("scored_tiles_path"),
        run_state._run_path(run_dir, "gapmer_tiling", "gapmer_scored_uniqueness.json"),
        gapmer_results.get("uniqueness_csv"),
        run_state._run_path(run_dir, "gapmer_tiling", "gapmer_uniqueness_ranked.csv"),
    ]
    for candidate in candidates:
        path = Path(str(candidate)).expanduser() if candidate else None
        if path is not None and path.exists() and path.is_file():
            return path
    return None


def _strategy_route_candidate_paths(root: Path) -> List[Path]:
    strategy_routes_dir = run_state._run_path(root, "strategy_routes")
    if not strategy_routes_dir.exists() or not strategy_routes_dir.is_dir():
        return []
    route_csvs = sorted(
        child
        for child in strategy_routes_dir.iterdir()
        if child.is_file() and child.name.endswith(".route.csv")
    )
    route_jsons = sorted(
        child
        for child in strategy_routes_dir.iterdir()
        if child.is_file()
        and child.name.endswith(".route.json")
    )
    # Native JSON preserves full precision, structured chemistry and screening
    # provenance. CSV is a presentation projection and may omit these fields.
    json_route_bases = {child.name[: -len(".json")] for child in route_jsons}
    return sorted([*route_jsons, *(path for path in route_csvs
        if path.name[: -len(".csv")] not in json_route_bases)])


def _route_label_from_token(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = re.sub(r"\.route(?:\.(?:csv|tsv|json|xlsx))?$", "", text)
    text = re.sub(r"^rank\d+[_-]?", "", text)
    text = text.replace("__", "_")
    match = re.match(r"^(acceptor|donor|branchpoint|splice_site)[_-](\d+)$", text, flags=re.IGNORECASE)
    if match:
        return f"{match.group(1).lower()}@{match.group(2)}"
    if "@" in text:
        return text
    return text


def _job_label_from_route_job_id(job_id: Any) -> str:
    text = str(job_id or "").strip()
    if not text:
        return ""
    for prefix in ("steric_job_", "gapmer_job_"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    if text.startswith("steric_"):
        text = text[len("steric_") :]
    if text.startswith("gapmer_"):
        text = text[len("gapmer_") :]
    return text or str(job_id or "").strip()


def _strategy_route_source_metadata(path: Path, row: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    row = row if isinstance(row, dict) else {}
    path_text = str(path)
    if "strategy_routes" not in path_text:
        return {}
    name = path.name
    base = name
    for suffix in (".route.csv", ".route.tsv", ".route.json", ".route.xlsx"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    job_id = ""
    parts = list(path.parts)
    if "steric_jobs" in parts:
        idx = parts.index("steric_jobs")
        if idx + 1 < len(parts):
            job_id = parts[idx + 1]
    elif "gapmer_jobs" in parts:
        idx = parts.index("gapmer_jobs")
        if idx + 1 < len(parts):
            job_id = parts[idx + 1]
    route_token = base
    if "__" in base:
        possible_job_id, route_token = base.split("__", 1)
        if not job_id:
            job_id = possible_job_id
    rank = None
    rank_match = re.match(r"^rank(\d+)[_-]?(.*)$", route_token, flags=re.IGNORECASE)
    if rank_match:
        rank = _optional_int(rank_match.group(1))
        route_token = rank_match.group(2)
    route_label = (
        str(row.get("selected_label") or row.get("primary_label") or row.get("site_label") or "").strip()
        or _route_label_from_token(route_token)
    )
    metadata: Dict[str, Any] = {
        "source_output_type": "strategy_route",
        "route_label": route_label,
    }
    if rank is not None:
        metadata["route_rank"] = rank
    if job_id:
        metadata["job_id"] = job_id
        metadata["job_label"] = _job_label_from_route_job_id(job_id)
        metadata["target_region_label"] = metadata["job_label"]
    return {key: value for key, value in metadata.items() if value not in (None, "", [], {})}


def _generated_stage_source_paths(run_dir: str, *, include_delivered: bool = True) -> Dict[str, Any]:
    root = Path(run_dir)
    canonical_gapmer_path = _canonical_gapmer_candidate_path(run_dir)
    route_candidate_paths = _strategy_route_candidate_paths(root)
    stage_sources: Dict[str, List[Path]] = {
        "raw_generated": [
            run_state._run_path(root, "tiling", "tiles.json"),
            run_state._run_path(root, "gapmer_tiling", "tiles.json"),
        ],
        "initial_filter": [
            run_state._run_path(root, "tiling", "initial_filtering_tiles.json"),
        ],
        "scored": [
            run_state._run_path(root, "tiling", "steric_scored_uniqueness.json"),
            run_state._run_path(root, "tiling", "scored_tiles.json"),
            run_state._run_path(root, "gapmer_tiling", "gapmer_scored_uniqueness.json"),
        ],
        "final_output": [
            run_state._run_path(root, "tiling", "steric_uniqueness_ranked.csv"),
            *([canonical_gapmer_path] if canonical_gapmer_path is not None else []),
        ],
        "expression_annotation": [
            run_state._run_path(root, "tiling", "initial_filtering_tiles.json"),
            run_state._run_path(root, "tiling", "steric_scored_uniqueness.json"),
            run_state._run_path(root, "tiling", "scored_tiles.json"),
            run_state._run_path(root, "gapmer_tiling", "gapmer_scored_uniqueness.json"),
        ],
    }
    if route_candidate_paths:
        stage_sources["final_output"] = [*route_candidate_paths,
            *([canonical_gapmer_path] if canonical_gapmer_path is not None else [])]
    else:
        for pattern in ("*steric_uniqueness_ranked.csv", "*uniqueness_ranked.csv"):
            stage_sources["final_output"].extend(sorted(run_state._run_path(root, "tiling").glob(pattern)))
            stage_sources["final_output"].extend(sorted(run_state._run_path(root, "gapmer_tiling").glob(pattern)))
            stage_sources["final_output"].extend(sorted(run_state._run_path(root, "generated_aso_set.json").parent.glob(pattern)))
            stage_sources["final_output"].extend(sorted(run_state._write_run_path(root, "generated_aso_set.json").parent.glob(pattern)))
    steric_jobs_dir = run_state._run_path(root, "steric_jobs")
    if steric_jobs_dir.exists() and steric_jobs_dir.is_dir():
        for job_dir in sorted(path for path in steric_jobs_dir.iterdir() if path.is_dir()):
            stage_sources["raw_generated"].append(job_dir / "tiles.json")
            stage_sources["initial_filter"].append(job_dir / "initial_filtering_tiles.json")
            stage_sources["scored"].append(job_dir / "steric_scored_uniqueness.json")
            stage_sources["expression_annotation"].append(job_dir / "initial_filtering_tiles.json")
            stage_sources["expression_annotation"].append(job_dir / "steric_scored_uniqueness.json")
            if not route_candidate_paths:
                stage_sources["final_output"].extend(sorted(job_dir.glob("*steric_uniqueness_ranked.csv")))
                stage_sources["final_output"].extend(sorted(job_dir.glob("*uniqueness_ranked.csv")))
    gapmer_jobs_dir = run_state._run_path(root, "gapmer_jobs")
    if gapmer_jobs_dir.exists() and gapmer_jobs_dir.is_dir():
        for job_dir in sorted(path for path in gapmer_jobs_dir.iterdir() if path.is_dir()):
            stage_sources["raw_generated"].append(job_dir / "tiles.json")
            stage_sources["initial_filter"].append(job_dir / "initial_filtering_tiles.json")
            stage_sources["scored"].append(job_dir / "gapmer_scored_uniqueness.json")
            stage_sources["expression_annotation"].append(job_dir / "initial_filtering_tiles.json")
            stage_sources["expression_annotation"].append(job_dir / "gapmer_scored_uniqueness.json")
            if not route_candidate_paths:
                stage_sources["final_output"].extend(sorted(job_dir.glob("*gapmer_uniqueness_ranked.csv")))
                stage_sources["final_output"].extend(sorted(job_dir.glob("*uniqueness_ranked.csv")))
    delivered_candidates = run_state._run_path(root, 'generated_aso_set.json')
    if include_delivered and delivered_candidates.is_file():
        stage_sources['final_output'] = [delivered_candidates]
    return stage_sources


def _collect_generated_stage_sets(run_dir: str) -> Dict[str, Any]:
    return collect_stage_inventories(_generated_stage_source_paths(run_dir), provided_inputs._normalize_aso_sequence)


def _load_candidate_rows_from_csv(path: Path) -> List[Dict[str, Any]]:
    return comparison_rows(path)


def _load_candidate_rows_from_json(path: Path) -> List[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    rows = payload.get("rows") if isinstance(payload, dict) and isinstance(payload.get("rows"), list) else []
    return [dict(row) for row in rows if isinstance(row, dict)]


def _gapmer_unselected_path(path):
    return path.with_name(f"{path.stem}.candidate_limit_unselected{path.suffix or '.json'}")


def _saved_gapmer_assessment_rows(path):
    """Reunite the selected and unselected sides of a native pre-assessment limit."""
    payload = _read_json_object_file(path)
    rows = [row for row in payload.get("rows") or [] if isinstance(row, dict)]
    receipt = payload.get("candidate_selection") or {}
    if not isinstance(receipt, dict):
        return rows
    omitted = receipt.get("unselected_record_count", receipt.get("unselected_count"))
    if type(omitted) is not int or omitted <= 0:
        return rows
    eligible = receipt.get("eligible_record_count", receipt.get("eligible_count"))
    if type(eligible) is int and len(rows) == eligible:
        return rows
    companion = _gapmer_unselected_path(path)
    other = _read_json_object_file(companion)
    alternatives = other.get("rows")
    fields = ("method", "candidate_limit", "eligible_count", "selected_count", "unselected_count", "output_path")
    saved = other.get("candidate_selection") or {}
    if (len(rows) == receipt.get("selected_record_count", receipt.get("selected_count"))
            and eligible == len(rows) + omitted and Path(str(receipt.get("output_path") or "")).name == path.name
            and isinstance(saved, dict) and all(key in receipt and saved.get(key) == receipt[key] for key in fields)
            and isinstance(alternatives, list) and len(alternatives) == omitted
            and all(isinstance(r, dict) for r in alternatives)):
        from ..artifact_io import json_sha256
        records = {json_sha256(row) for group in (rows, alternatives) for row in group}
        if len(records) == eligible:
            return [*rows, *alternatives]
    # Historical reports can travel without their companion. Keep visible scores
    # for the available records and carry the known shortfall into the evaluation.
    coverage = {"eligible_count": eligible, "available_count": len(rows), "unselected_path": str(companion)}
    return [{**row, "incomplete_saved_gapmer_pool": coverage} for row in rows]


def _generated_candidate_sources(
    run_dir: str, structured_goal: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    root = Path(run_dir)
    canonical_gapmer_path = _canonical_gapmer_candidate_path(run_dir)
    route_candidate_paths = _strategy_route_candidate_paths(root)
    ordered_roles = isinstance(structured_goal, dict) and structured_goal.get("candidate_role_selection") is not None
    job_source_meta: Dict[str, Dict[str, str]] = {}
    steric_job_paths: List[Path] = []
    if isinstance(structured_goal, dict):
        by_job = structured_goal.get("steric_tiling_results_by_job") or {}
        jobs = structured_goal.get("steric_design_jobs") or []
        if isinstance(by_job, dict) and isinstance(jobs, list) and jobs:
            for job in jobs:
                if not isinstance(job, dict):
                    continue
                job_id = str(job.get("job_id") or "").strip()
                result = by_job.get(job_id) if job_id else None
                scored_path = result.get("uniqueness_scored_path") if isinstance(result, dict) else None
                canonical_path = run_state._write_run_path(
                    root, "steric_jobs", job_id, "steric_scored_uniqueness.json"
                ) if job_id else None
                path = (
                    canonical_path if canonical_path is not None and canonical_path.is_file()
                    else Path(str(scored_path)) if scored_path and Path(str(scored_path)).is_file()
                    else None
                )
                if path is None or not scored_path:
                    steric_job_paths = []
                    job_source_meta = {}
                    break
                steric_job_paths.append(path)
                job_source_meta[str(path)] = {
                    "job_id": job_id,
                    "program_id": str(job.get("program_id") or ""),
                    "job_label": str(job.get("label") or ""),
                }
            if len(steric_job_paths) != len(jobs):
                steric_job_paths = []
                job_source_meta = {}
    if route_candidate_paths and not ordered_roles:
        candidate_paths = [*route_candidate_paths,
            *([canonical_gapmer_path] if canonical_gapmer_path is not None else [])]
    elif steric_job_paths:
        # Aggregate scored tiles lose their producing job. The persisted
        # per-job scored artifacts retain the same scientific measurements,
        # and their recorded job metadata gives per-site selection its scope.
        candidate_paths = [*steric_job_paths,
            *([canonical_gapmer_path] if canonical_gapmer_path is not None else [])]
    else:
        candidate_paths = [
            run_state._run_path(root, "tiling", "steric_scored_uniqueness.json"),
            run_state._run_path(root, "tiling", "scored_tiles.json"),
            run_state._run_path(root, "tiling", "steric_uniqueness_ranked.csv"),
            *([canonical_gapmer_path] if canonical_gapmer_path is not None else []),
        ]
    return candidate_paths, job_source_meta, route_candidate_paths, ordered_roles


def _collect_generated_candidate_rows(
    run_dir: str, structured_goal: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    from . import recommendations as panel_review
    root = Path(run_dir)
    candidate_paths, job_source_meta, route_candidate_paths, ordered_roles = _generated_candidate_sources(run_dir, structured_goal)
    gapmer_path = _canonical_gapmer_candidate_path(run_dir)
    rows: List[Dict[str, Any]] = []
    # A splice route is a selection view. Its compact CSV can omit screening
    # fields already measured in the scored-tile table. Rejoin only on the full
    # genomic identity; sequence alone can refer to several genomic placements.
    scored_path = run_state._run_path(root, "tiling", "scored_tiles.json")
    scored_by_identity: Dict[Tuple[str, str, str, str, str], List[Dict[str, Any]]] = {}
    if route_candidate_paths and scored_path.is_file():
        for scored in _load_candidate_rows_from_json(scored_path):
            identity = _generated_candidate_genomic_identity(scored)
            if all(identity):
                scored_by_identity.setdefault(identity, []).append(scored)
    seen: Set[Tuple[str, str, str, str, str]] = set()
    for path in candidate_paths:
        if not path.exists() or path.is_dir():
            continue
        if path == gapmer_path and path.suffix.lower() == ".json":
            loaded_rows = _saved_gapmer_assessment_rows(path)
        elif path.suffix.lower() == ".json":
            loaded_rows = _load_candidate_rows_from_json(path)
        else:
            loaded_rows = _load_candidate_rows_from_csv(path)
        for row in loaded_rows:
            sequence = str(row.get("Sequence") or row.get("sequence") or row.get("seq") or "").strip().upper()
            chrom = str(_candidate_row_chrom(row) or "").strip()
            start = str(_candidate_row_start(row) or "").strip()
            end = str(_candidate_row_end(row) or "").strip()
            if not sequence:
                continue
            source_meta = {
                **_strategy_route_source_metadata(path, row),
                **job_source_meta.get(str(path), {}),
            }
            group_key = str(row.get("program_id") or row.get("job_id") or row.get("design_job_id")
                            or source_meta.get("job_id") or source_meta.get("job_label") or "").strip()
            key = (sequence, chrom, start, end, group_key)
            if ordered_roles:
                from ..candidate_presentation import molecule_key
                # A route preview may have discarded a later role's winner.
                # Keep the full per-program pool and distinct chemical or
                # stranded placements until the explicit role selector runs.
                key = (*key, molecule_key(row), str(row.get("Strand") or row.get("strand") or ""),
                       json.dumps(panel_review._candidate_binding_intervals_for_exon_annotation(row), sort_keys=True))
            if key in seen:
                continue
            seen.add(key)
            row_copy = dict(row)
            scored_matches = scored_by_identity.get(_generated_candidate_genomic_identity(row_copy), [])
            if len(scored_matches) == 1:
                scored = scored_matches[0]
                for field, value in scored.items():
                    if ((field.startswith(("Off_target_", "off_target_", "target_accessibility"))
                         or field == "cryptic_splice_evidence")
                            and row_copy.get(field) in (None, "")):
                        row_copy[field] = deepcopy(value)
                row_copy["screening_evidence_source"] = str(scored_path)
            for meta_key, meta_value in source_meta.items():
                if row_copy.get(meta_key) in (None, ""):
                    row_copy[meta_key] = meta_value
            row_copy["_source_path"] = str(path)
            rows.append(row_copy)
    return rows


def _generated_candidate_genomic_identity(row: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    return (
        str(row.get("Sequence") or row.get("sequence") or row.get("seq") or "").strip().upper(),
        str(_candidate_row_chrom(row) or "").strip(),
        str(_candidate_row_start(row) if _candidate_row_start(row) is not None else "").strip(),
        str(_candidate_row_end(row) if _candidate_row_end(row) is not None else "").strip(),
        str(row.get("Strand") or row.get("strand") or "").strip(),
    )


def _existing_artifact_file_path(value: Any, base_dirs: Optional[List[Path]] = None) -> Optional[Path]:
    text = str(value or "").strip()
    if not text:
        return None
    raw_path = Path(text).expanduser()
    candidates = [raw_path]
    if not raw_path.is_absolute():
        for base_dir in base_dirs or []:
            candidates.append(base_dir / raw_path)
        candidates.append(runtime_services._repo_root() / raw_path)
    for candidate in candidates:
        try:
            if candidate.exists() and candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _read_json_object_file(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _append_generated_aso_set_candidates_from_mapping(
    mapping: Any,
    candidates: List[Any],
    payload_refs: List[Any],
) -> None:
    if not isinstance(mapping, dict):
        return
    for key in ("generated_aso_set_json", "candidate_aso_set_json"):
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            candidates.append(value)
    child_run_dir = str(mapping.get("child_run_dir") or "").strip()
    if child_run_dir:
        candidates.append(str(run_state._run_path(child_run_dir, "generated_aso_set.json")))
    for key in ("task_status_json", "manifest_json", "json", "response_json"):
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            payload_refs.append(value)
    for key in ("artifacts", "generated_artifacts", "child_artifacts"):
        nested = mapping.get(key)
        if isinstance(nested, dict):
            _append_generated_aso_set_candidates_from_mapping(nested, candidates, payload_refs)


def _generated_aso_set_path_for_task(state: Dict[str, Any], task_id: str) -> Optional[Path]:
    task_id_text = str(task_id or "").strip()
    if not task_id_text:
        return None
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    entry = task_artifacts.get(task_id_text)
    run_dir_text = str(state.get("run_dir") or "").strip()
    run_dir = Path(run_dir_text).expanduser() if run_dir_text else None
    base_dirs = [path for path in [run_dir, runtime_services._repo_root()] if isinstance(path, Path)]

    candidates: List[Any] = []
    payload_refs: List[Any] = []
    _append_generated_aso_set_candidates_from_mapping(entry, candidates, payload_refs)

    if run_dir is not None:
        for root_name in ("v3_tasks", "v2_tasks"):
            task_dir = run_state._write_run_path(run_dir, root_name, task_id_text)
            payload_refs.extend(
                [
                    str(task_dir / "task_status.json"),
                    str(task_dir / "task_outputs_manifest.json"),
                    str(task_dir / "design_task_result.json"),
                ]
            )
        for task in task_results._task_graph_tasks(state):
            if str(task.get("task_id") or "").strip() == task_id_text:
                task_id_safe = task_results._safe_path_component(task_id_text, "task")
                label_safe = task_results._safe_path_component(task.get("label") or "", "")
                if label_safe and label_safe.lower() != task_id_safe.lower():
                    dir_name = f"{task_id_safe}_{label_safe[:24]}".rstrip("_")
                else:
                    dir_name = task_id_safe
                child_dir = run_dir / "child_runs" / dir_name
                candidates.append(str(run_state._run_path(child_dir, "generated_aso_set.json")))
                break

    seen_payload_refs: Set[str] = set()
    for payload_ref in payload_refs:
        payload_path = _existing_artifact_file_path(payload_ref, base_dirs)
        if payload_path is None:
            continue
        payload_key = str(payload_path)
        if payload_key in seen_payload_refs:
            continue
        seen_payload_refs.add(payload_key)
        payload = _read_json_object_file(payload_path)
        _append_generated_aso_set_candidates_from_mapping(payload, candidates, payload_refs)

    seen_candidates: Set[str] = set()
    for candidate in candidates:
        candidate_text = str(candidate or "").strip()
        if not candidate_text or candidate_text in seen_candidates:
            continue
        seen_candidates.add(candidate_text)
        path = _existing_artifact_file_path(candidate_text, base_dirs)
        if path is not None:
            return path
        candidate_path = Path(candidate_text).expanduser()
        dir_candidates = [candidate_path]
        if not candidate_path.is_absolute():
            dir_candidates.extend(base_dir / candidate_path for base_dir in base_dirs)
        for dir_candidate in dir_candidates:
            try:
                generated_path = run_state._run_path(dir_candidate, "generated_aso_set.json")
                if generated_path.exists() and generated_path.is_file():
                    return generated_path
            except OSError:
                continue
    return None


def _load_generated_aso_set_rows(path: Path) -> List[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    rows = payload.get("rows") if isinstance(payload, dict) and isinstance(payload.get("rows"), list) else []
    normalized_rows: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, str, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        sequence = str(provided_inputs._normalize_aso_sequence(row.get("sequence") or row.get("Sequence") or row.get("seq")).get("sequence") or "").strip().upper()
        if not sequence:
            continue
        chrom = str(_candidate_row_chrom(row) or "").strip()
        start = str(_candidate_row_start(row) or "").strip()
        end = str(_candidate_row_end(row) or "").strip()
        key = (sequence, chrom, start, end)
        if key in seen:
            continue
        seen.add(key)
        row_copy = dict(row)
        row_copy["sequence"] = sequence
        row_copy["_source_path"] = str(path)
        normalized_rows.append(row_copy)
    return normalized_rows


def _first_present(row: Dict[str, Any], keys: List[str]) -> Any:
    for key in keys:
        if key in row and row.get(key) not in (None, ""):
            return row.get(key)
    return None


def _candidate_row_chrom(row: Dict[str, Any]) -> Any:
    return _first_present(
        row,
        [
            "Chrom",
            "chrom",
            "chr",
            "Genomic_span_chrom",
            "Genomic_chrom",
            "genomic_span_chrom",
        ],
    )


def _candidate_row_start(row: Dict[str, Any]) -> Any:
    return _first_present(
        row,
        [
            "Start",
            "start",
            "start_bp",
            "Genomic_span_start",
            "Genomic_start",
            "genomic_span_start",
        ],
    )


def _candidate_row_end(row: Dict[str, Any]) -> Any:
    return _first_present(
        row,
        [
            "End",
            "end",
            "end_bp",
            "Genomic_span_end",
            "Genomic_end",
            "genomic_span_end",
        ],
    )


def _candidate_row_source_modality(row: Dict[str, Any]) -> str:
    source_path = str(row.get("_source_path") or row.get("source_path") or "").lower()
    source = str(row.get("source") or "").lower()
    if "gapmer" in source_path or "gapmer" in source:
        return "gapmer"
    if "strategy_routes" in source_path:
        return "splice_mod"
    if "tiling" in source_path or "steric" in source:
        return "steric"
    return ""


def _compare_source_specs_for_task(
    task: Dict[str, Any],
    task_context: Dict[str, Any],
    state: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    specs: List[Dict[str, str]] = []
    inputs = task.get("inputs") if isinstance(task.get("inputs"), list) else []
    for item in inputs:
        if not isinstance(item, dict):
            continue
        if str(item.get("kind") or "").strip().lower() != "aso_set":
            continue
        source_task_id = str(item.get("from_task_id") or item.get("source_task_id") or "").strip()
        if not source_task_id:
            continue
        specs.append(
            {
                "source_task_id": source_task_id,
                "source_output": str(item.get("output_key") or item.get("source_output") or "").strip(),
                "label": str(item.get("label") or item.get("output_key") or item.get("source_output") or source_task_id).strip(),
            }
        )

    structured_goal = task_context.get("structured_goal") if isinstance(task_context.get("structured_goal"), dict) else {}
    for key, spec in enumerate(goal_checks._iter_structured_aso_set_specs(task_context, structured_goal), start=1):
        source_task_id = str(spec.get("source_task_id") or spec.get("from_task_id") or "").strip()
        if not source_task_id:
            continue
        if any(existing.get("source_task_id") == source_task_id for existing in specs):
            continue
        specs.append(
            {
                "source_task_id": source_task_id,
                "source_output": str(spec.get("source_output") or spec.get("output_key") or "").strip(),
                "label": str(spec.get("label") or source_task_id or f"source_set_{key}").strip(),
            }
        )
    if len(specs) < 2 and isinstance(state, dict):
        existing_ids = {str(spec.get("source_task_id") or "").strip() for spec in specs}
        for dep_task_id in task_dependencies._task_depends_on(task):
            dep_task_id = str(dep_task_id or "").strip()
            if not dep_task_id or dep_task_id in existing_ids:
                continue
            dep_task = task_results._task_payload_by_id(state, dep_task_id)
            if str(dep_task.get("task_type") or "").strip().lower() != "design_new_asos":
                continue
            specs.append(
                {
                    "source_task_id": dep_task_id,
                    "source_output": "generated_aso_set_json",
                    "label": str(dep_task.get("label") or dep_task_id).strip() or dep_task_id,
                }
            )
            existing_ids.add(dep_task_id)
    return specs


def _load_generated_compare_sources(
    state: Dict[str, Any],
    task: Dict[str, Any],
    task_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    for spec in _compare_source_specs_for_task(task, task_context, state=state):
        task_id = str(spec.get("source_task_id") or "").strip()
        path = _generated_aso_set_path_for_task(state, task_id)
        if path is None:
            continue
        rows = _load_generated_aso_set_rows(path)
        if not rows:
            continue
        sources.append(
            {
                "task_id": task_id,
                "label": str(spec.get("label") or task_id).strip() or task_id,
                "source_output": str(spec.get("source_output") or "").strip(),
                "artifact_path": str(path),
                "rows": rows,
                "sequence_set": {str(row.get("sequence") or "").strip().upper() for row in rows if str(row.get("sequence") or "").strip()},
            }
        )
    return sources


def _load_artifact_compare_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    if path.is_dir():
        generated_path = run_state._run_path(path, "generated_aso_set.json")
        if generated_path.exists() and generated_path.is_file():
            return _load_generated_aso_set_rows(generated_path)
        return _collect_generated_candidate_rows(str(path))
    suffix = path.suffix.lower()
    if suffix == ".json":
        rows = _load_generated_aso_set_rows(path)
        return rows if rows else _load_candidate_rows_from_json(path)
    if suffix in {".csv", ".tsv"}:
        return _load_candidate_rows_from_csv(path)
    return []


def _load_artifact_compare_sources(
    task_context: Dict[str, Any],
    request_envelope: Dict[str, Any],
) -> List[Dict[str, Any]]:
    refs = goal_checks._task_context_artifact_refs(task_context)
    if not refs:
        refs = file_inventory._resolve_artifact_ref_paths(request_envelope)
    sources: List[Dict[str, Any]] = []
    seen_paths: Set[str] = set()
    for idx, ref in enumerate(refs, start=1):
        path = Path(str(ref or "").strip()).expanduser()
        if not path.is_absolute():
            path = (runtime_services._repo_root() / path).resolve()
        if not path.exists():
            continue
        path_key = str(path)
        if path_key in seen_paths:
            continue
        seen_paths.add(path_key)
        rows = _load_artifact_compare_rows(path)
        if not rows:
            continue
        sources.append(
            {
                "set_id": f"artifact_{idx}",
                "label": path.name or f"artifact_{idx}",
                "artifact_path": path_key,
                "rows": rows,
            }
        )
    return sources


def _compact_generated_overlap_row(row: Dict[str, Any]) -> Dict[str, Any]:
    kept = {
        "sequence": row.get("sequence") or row.get("Sequence"),
        "reverse_complement_sequence": row.get("reverse_complement_sequence"),
        "length": row.get("length") or row.get("Length"),
        "gc_fraction": row.get("gc_fraction") or row.get("GC_fraction") or row.get("GC"),
        "chrom": _candidate_row_chrom(row),
        "start": _candidate_row_start(row),
        "end": _candidate_row_end(row),
        "strand": row.get("strand") or row.get("Strand"),
        "site_label": row.get("site_label") or row.get("target_site") or row.get("route_label"),
        "score": row.get("score") or row.get("Score"),
        "times_mapped": row.get("times_mapped") or row.get("Times_mapped"),
        "isoform_hit_count": row.get("isoform_hit_count") or row.get("isoform_uniqueness_count"),
        "repeat_risk_class": row.get("repeat_risk_class"),
        "repeat_max_abs_delta": row.get("repeat_max_abs_delta"),
        "source_path": row.get("source_path") or row.get("_source_path"),
    }
    return {key: value for key, value in kept.items() if value not in (None, "", [], {})}


def _compare_row_sequence(row: Dict[str, Any]) -> str:
    if not isinstance(row, dict):
        return ""
    sequence = (
        row.get("comparison_sequence")
        or row.get("normalized_sequence")
        or row.get("sequence")
        or row.get("Sequence")
        or row.get("seq")
        or row.get("ASO")
    )
    return str(provided_inputs._normalize_aso_sequence(sequence).get("sequence") or "").strip().upper()


def _build_compare_set(
    *,
    set_id: str,
    label: str,
    source_type: str,
    rows: List[Dict[str, Any]],
    source_task_id: str = "",
    source_output: str = "",
    artifact_path: str = "",
) -> Dict[str, Any]:
    by_sequence: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        # Submitted sets are sets of physical molecules. Evaluation also
        # records a target-oriented comparison_sequence, which is a distinct
        # search hypothesis and must never define submitted-set identity.
        sequence = (
            str(provided_inputs._normalize_aso_sequence(row.get("sequence") or row.get("raw_sequence") or row.get("input_sequence") or "").get("sequence") or "").upper()
            if source_type == "provided" else _compare_row_sequence(row)
        )
        if not sequence:
            continue
        row_copy = dict(row)
        row_copy["sequence"] = sequence
        by_sequence.setdefault(sequence, []).append(row_copy)
    return {
        "set_id": set_id,
        "label": label or set_id,
        "source_type": source_type,
        "source_task_id": source_task_id or None,
        "source_output": source_output or None,
        "artifact_path": artifact_path or None,
        "rows": rows,
        "by_sequence": by_sequence,
        "sequence_set": set(by_sequence),
    }


def _provided_comparison_identity(row: Dict[str, Any]) -> Tuple[str, str]:
    sequence = str(provided_inputs._normalize_aso_sequence(
        row.get("sequence") or row.get("raw_sequence") or "").get("sequence") or "").upper()
    chemistry = " ".join(str(row.get("chemistry") or "").split()).casefold()
    return sequence, chemistry


def _restore_submitted_set_membership(
    rows: List[Dict[str, Any]], task_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Restore explicit row sets, then declared file panels, without merging aliases.

    A file is a panel only when declared as supplied ASOs. Arbitrary reference
    artifacts are inspected solely for explicit row set IDs. Source-file identity
    disambiguates repeated candidate names; sequence alone never assigns a panel.
    """
    file_panels: Dict[str, Tuple[str, str]] = {}
    paths = list(goal_checks._task_context_artifact_refs(task_context))
    for spec in provided_inputs._collect_provided_aso_file_specs(task_context):
        path = provided_inputs._provided_aso_file_path(spec)
        if path is None:
            continue
        path_key = str(path.resolve())
        fields = spec if isinstance(spec, dict) else {}
        group = str(fields.get("set_id") or "").strip() or (
            "provided_file_" + hashlib.sha256(path_key.encode()).hexdigest()[:16])
        label = str(fields.get("label") or fields.get("set_id") or path.name)
        file_panels[path_key] = (group, label)
        if path_key not in paths:
            paths.append(path_key)
    source_memberships: Dict[Tuple[str, str, str], Set[Tuple[str, str, str]]] = {}
    for raw_path in dict.fromkeys(paths):
        path = Path(str(raw_path or "").strip()).expanduser()
        if not path.is_absolute():
            path = (runtime_services._repo_root() / path).resolve()
        if not path.is_file() or path.suffix.lower() not in {".csv", ".tsv", ".json"}:
            continue
        path_key = str(path.resolve())
        for source_row in provided_inputs._read_provided_asos_from_file(path):
            metadata = source_row.get("input_metadata") if isinstance(source_row.get("input_metadata"), dict) else {}
            set_id = str(source_row.get("set_id") or metadata.get("set_id") or "").strip()
            group, label = (set_id, set_id) if set_id else file_panels.get(path_key, ("", ""))
            sequence, chemistry = _provided_comparison_identity(source_row)
            name = str(source_row.get("name") or "").strip()
            if group and sequence and name:
                source_memberships.setdefault((name, sequence, chemistry), set()).add((group, label, path_key))
    sourced_keys = {
        (str(row.get("name") or "").strip(), *_provided_comparison_identity(row))
        for row in rows if isinstance(row, dict) and row.get("source_file")
    }
    restored = []
    for row in rows:
        item = dict(row)
        metadata = dict(item.get("input_metadata") or {})
        declared_set_id = str(item.get("set_id") or metadata.get("set_id") or "").strip()
        source_file = str(Path(item["source_file"]).expanduser().resolve()) if item.get("source_file") else ""
        key = (str(item.get("name") or "").strip(), *_provided_comparison_identity(item))
        memberships = source_memberships.get(key) or set()
        if not key[2]:
            # Older evaluations can omit chemistry while preserving the named
            # physical sequence. Recover only an unambiguous panel membership;
            # missing chemistry still does not establish molecule identity.
            memberships = set().union(*(values for source_key, values in source_memberships.items()
                                        if source_key[:2] == key[:2]))
        if source_file:
            memberships = {entry for entry in memberships if entry[2] == source_file}
        if not declared_set_id:
            if len(memberships) == 1 and (source_file or key not in sourced_keys):
                group, label, source_file = next(iter(memberships))
            elif source_file in file_panels:
                group, label = file_panels[source_file]
            else:
                group, label = "", ""
            if group:
                metadata["set_id"] = group
                metadata["comparison_set_label"] = label
                item["input_metadata"] = metadata
                item.setdefault("source_file", source_file)
        restored.append(item)
    return restored


def _collect_aso_compare_sets(
    *,
    state: Dict[str, Any],
    task: Dict[str, Any],
    task_context: Dict[str, Any],
    request_envelope: Dict[str, Any],
    evaluated_payload: Dict[str, Any],
) -> List[Dict[str, Any]]:
    compare_sets: List[Dict[str, Any]] = []
    provided_asos = (
        evaluated_payload.get("provided_asos")
        if isinstance(evaluated_payload.get("provided_asos"), list)
        else provided_inputs._normalize_provided_asos(request_envelope)
    )
    provided_rows = [dict(row) for row in provided_asos if isinstance(row, dict)]
    if provided_rows:
        provided_rows = _restore_submitted_set_membership(provided_rows, {**request_envelope, **task_context})
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        ungrouped: List[Dict[str, Any]] = []
        for row in provided_rows:
            metadata = row.get("input_metadata") if isinstance(row.get("input_metadata"), dict) else {}
            group_id = str(row.get("set_id") or metadata.get("set_id") or "").strip()
            (grouped.setdefault(group_id, []) if group_id else ungrouped).append(row)
        if grouped:
            # A planner may repeat source-file rows as inline literals.  Keep
            # explicitly additional inline observations, but do not treat an
            # unprovenanced copy of the same named molecule as a third set.
            sourced_molecules = {
                _provided_comparison_identity(row)
                for rows in grouped.values() for row in rows
            }
            sourced_sequences = {sequence for sequence, _ in sourced_molecules}
            ungrouped = [row for row in ungrouped
                         if row.get("input_origin") == "inline_user" or row.get("source_file")
                         or (_provided_comparison_identity(row) not in sourced_molecules
                             and (row.get("chemistry")
                                  or _provided_comparison_identity(row)[0] not in sourced_sequences))]
            for group_id, rows in grouped.items():
                compare_sets.append(_build_compare_set(
                    set_id=group_id,
                    label=str((rows[0].get("input_metadata") or {}).get("comparison_set_label") or group_id),
                    source_type="provided", rows=rows))
            if ungrouped:
                compare_sets.append(_build_compare_set(
                    set_id="provided_ungrouped", label="provided_ungrouped",
                    source_type="provided", rows=ungrouped))
        else:
            compare_sets.append(_build_compare_set(
                set_id="provided_asos", label="provided_asos", source_type="provided",
                rows=provided_rows))
    provided_source_paths = {
        str(Path(row["source_file"]).resolve()) for row in provided_rows
        if isinstance(row, dict) and row.get("source_file")
    } if provided_asos else set()
    for source in _load_artifact_compare_sources(task_context, request_envelope):
        # A file already ingested as submitted ASOs is not a separate ASO set.
        if str(Path(str(source.get("artifact_path") or "")).resolve()) in provided_source_paths:
            continue
        rows = source.get("rows") if isinstance(source.get("rows"), list) else []
        compare_sets.append(
            _build_compare_set(
                set_id=str(source.get("set_id") or "artifact"),
                label=str(source.get("label") or source.get("artifact_path") or "artifact"),
                source_type="artifact",
                artifact_path=str(source.get("artifact_path") or ""),
                rows=[dict(row) for row in rows if isinstance(row, dict)],
            )
        )
    for idx, source in enumerate(_load_generated_compare_sources(state, task, task_context), start=1):
        rows = source.get("rows") if isinstance(source.get("rows"), list) else []
        compare_sets.append(
            _build_compare_set(
                set_id=str(source.get("task_id") or f"generated_{idx}"),
                label=str(source.get("label") or source.get("task_id") or f"generated_{idx}"),
                source_type="generated",
                source_task_id=str(source.get("task_id") or ""),
                source_output=str(source.get("source_output") or ""),
                artifact_path=str(source.get("artifact_path") or ""),
                rows=[dict(row) for row in rows if isinstance(row, dict)],
            )
        )
    return [item for item in compare_sets if item.get("sequence_set")]


def _compare_set_summary(compare_set: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "set_id": compare_set.get("set_id"),
        "label": compare_set.get("label"),
        "source_type": compare_set.get("source_type"),
        "source_task_id": compare_set.get("source_task_id"),
        "source_output": compare_set.get("source_output"),
        "artifact_path": compare_set.get("artifact_path"),
        "count": len(compare_set.get("sequence_set") or set()),
    }


def _comparison_observation_table_rows(compare_sets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Preserve every physical observation in a mixed-origin comparison export.

    Set overlap is calculated on distinct sequences, but a requested table must
    retain repeated molecules and their origin.  These are recorded observations,
    not a pooled efficacy or request-specific ranking.
    """
    rows: List[Dict[str, Any]] = []
    for compare_set in compare_sets:
        for ordinal, source in enumerate(compare_set.get("rows") or [], 1):
            if not isinstance(source, dict):
                continue
            compact = _compact_candidate_row_for_ranking(source)
            recorded = compact.get("recorded_scientific_fields") or {}
            identity = generated_sequence_fields(source) if compare_set.get("source_type") == "generated" else {}
            rows.append({
                "set_id": compare_set.get("set_id"),
                "source_type": compare_set.get("source_type"),
                "source_task_id": compare_set.get("source_task_id"),
                "source_artifact": source.get("source_file") or compare_set.get("artifact_path"),
                "source_row_1based": source.get("source_row") or ordinal,
                "recorded_chemistry": source.get("chemistry"),
                "observation_id": source.get("input_row_id") or source.get("aso_id") or source.get("name") or source.get("Name") or ordinal,
                "recorded_sequence_5to3": compact.get("sequence"),
                "sequence_role": identity.get("sequence_role") or recorded.get("sequence_role") or
                    ("submitted_molecule" if compare_set.get("source_type") == "provided" else "unresolved"),
                "synthesized_antisense_sequence_5to3": identity.get("synthesized_antisense_sequence") or
                    recorded.get("synthesized_antisense_sequence") or
                    (compact.get("sequence") if compare_set.get("source_type") == "provided" else None),
                "gc_fraction": compact.get("gc_fraction"),
                "isoform_hit_count": compact.get("isoform_hit_count"),
                "off_target_exact_count": compact.get("off_target_exact_count"),
                "off_target_mismatch_budget": compact.get("off_target_mismatch_budget"),
                "off_target_count_status": source.get("off_target_count_status") or recorded.get("off_target_count_status"),
                "source_selection_rank": recorded.get("selection_rank") or source.get("selection_rank"),
                "ranking_scope": "source_set_only; pooled request-specific rank not computed by native exact-overlap comparison",
            })
    return rows


def _multi_set_exact_overlap_payload(compare_sets: List[Dict[str, Any]]) -> Dict[str, Any]:
    sequence_to_sets: Dict[str, List[str]] = {}
    sequence_to_labels: Dict[str, List[str]] = {}
    for compare_set in compare_sets:
        set_id = str(compare_set.get("set_id") or "").strip()
        label = str(compare_set.get("label") or set_id).strip()
        for sequence in sorted(compare_set.get("sequence_set") or set()):
            sequence_to_sets.setdefault(sequence, []).append(set_id)
            sequence_to_labels.setdefault(sequence, []).append(label)

    pairwise: List[Dict[str, Any]] = []
    for left_idx in range(len(compare_sets)):
        for right_idx in range(left_idx + 1, len(compare_sets)):
            left = compare_sets[left_idx]
            right = compare_sets[right_idx]
            shared_sequences = sorted((left.get("sequence_set") or set()) & (right.get("sequence_set") or set()))
            shared_asos = [
                {
                    "sequence": sequence,
                    str(left.get("set_id")): [
                        _compact_generated_overlap_row(row)
                        for row in (left.get("by_sequence") or {}).get(sequence, [])[:5]
                    ],
                    str(right.get("set_id")): [
                        _compact_generated_overlap_row(row)
                        for row in (right.get("by_sequence") or {}).get(sequence, [])[:5]
                    ],
                }
                for sequence in shared_sequences
            ]
            pairwise.append(
                {
                    "set_a_id": left.get("set_id"),
                    "set_a_label": left.get("label"),
                    "set_a_source_type": left.get("source_type"),
                    "set_b_id": right.get("set_id"),
                    "set_b_label": right.get("label"),
                    "set_b_source_type": right.get("source_type"),
                    "shared_count": len(shared_sequences),
                    "shared_sequences": shared_sequences,
                    "shared_asos": shared_asos,
                    "set_a_specific_count": len((left.get("sequence_set") or set()) - (right.get("sequence_set") or set())),
                    "set_b_specific_count": len((right.get("sequence_set") or set()) - (left.get("sequence_set") or set())),
                }
            )

    unique_by_set: Dict[str, List[Dict[str, Any]]] = {}
    for compare_set in compare_sets:
        set_id = str(compare_set.get("set_id") or "").strip()
        other_sequences: Set[str] = set()
        for other in compare_sets:
            if other is compare_set:
                continue
            other_sequences.update(other.get("sequence_set") or set())
        unique_sequences = sorted((compare_set.get("sequence_set") or set()) - other_sequences)
        unique_by_set[set_id] = [
            _compact_generated_overlap_row((compare_set.get("by_sequence") or {}).get(sequence, [{}])[0])
            for sequence in unique_sequences
        ]

    provided_set = next((item for item in compare_sets if item.get("source_type") == "provided"), None)
    provided_matches: List[Dict[str, Any]] = []
    if isinstance(provided_set, dict):
        for sequence in sorted(provided_set.get("sequence_set") or set()):
            memberships = [
                _compare_set_summary(item)
                for item in compare_sets
                if item is not provided_set and sequence in (item.get("sequence_set") or set())
            ]
            provided_rows = [
                _compact_generated_overlap_row(row)
                for row in (provided_set.get("by_sequence") or {}).get(sequence, [])[:5]
            ]
            provided_matches.append(
                {
                    "input_sequence": sequence,
                    "provided_rows": provided_rows,
                    "matched_set_count": len(memberships),
                    "matches": memberships,
                }
            )

    shared_membership = [
        {
            "sequence": sequence,
            "set_ids": set_ids,
            "set_labels": sequence_to_labels.get(sequence, []),
            "set_count": len(set_ids),
        }
        for sequence, set_ids in sorted(sequence_to_sets.items())
        if len(set_ids) >= 2
    ]

    payload = {
        "task_type": "compare_aso_sets",
        "comparison_mode": "multi_set_exact_sequence_overlap",
        "comparison_kind": "exact_sequence_overlap",
        "sets": [_compare_set_summary(item) for item in compare_sets],
        "set_count": len(compare_sets),
        "pairwise_overlaps": pairwise,
        "shared_membership": shared_membership,
        "shared_count": len(shared_membership),
        "provided_matches": provided_matches,
        "provided_aso_matches": provided_matches,
        "unique_by_set": unique_by_set,
    }

    generated_sets = [item for item in compare_sets if item.get("source_type") == "generated"]
    if generated_sets:
        payload["generated_sources"] = [_compare_set_summary(item) for item in generated_sets]
        payload["generated_count"] = sum(len(item.get("sequence_set") or set()) for item in generated_sets)
    artifact_sets = [item for item in compare_sets if item.get("source_type") == "artifact"]
    if artifact_sets:
        payload["artifact_sources"] = [_compare_set_summary(item) for item in artifact_sets]
        payload["artifact_count"] = sum(len(item.get("sequence_set") or set()) for item in artifact_sets)
    if provided_set:
        payload["provided_count"] = len(provided_set.get("sequence_set") or set())
        payload["overlap_count"] = sum(1 for item in provided_matches if int(item.get("matched_set_count") or 0) > 0)

    # Backward-compatible fields for the common two-generated-set report path.
    if len(compare_sets) == 2 and all(item.get("source_type") == "generated" for item in compare_sets):
        left, right = compare_sets
        overlap = pairwise[0] if pairwise else {}
        left_specific = unique_by_set.get(str(left.get("set_id") or ""), [])
        right_specific = unique_by_set.get(str(right.get("set_id") or ""), [])
        payload.update(
            {
                "comparison_mode": "generated_set_exact_sequence_overlap",
                "set_a": _compare_set_summary(left),
                "set_b": _compare_set_summary(right),
                "overlap_count": int(overlap.get("shared_count") or 0),
                "overlap_sequences": overlap.get("shared_sequences") or [],
                "shared_asos": overlap.get("shared_asos") or [],
                "set_a_specific_count": len(left_specific),
                "set_b_specific_count": len(right_specific),
                "set_a_specific_asos": left_specific,
                "set_b_specific_asos": right_specific,
                "human_specific_asos": left_specific,
                "mouse_specific_asos": right_specific,
                "exact_overlap_table": overlap.get("shared_asos") or [],
            }
        )
    from ..comparison_identity import add_recorded_molecule_overlap
    add_recorded_molecule_overlap(payload, compare_sets)
    return payload


def _multi_set_overlap_markdown(payload: Dict[str, Any]) -> str:
    sets = payload.get("sets") if isinstance(payload.get("sets"), list) else []
    pairwise = payload.get("pairwise_overlaps") if isinstance(payload.get("pairwise_overlaps"), list) else []
    lines = ["## Exact ASO Sequence Comparison"]
    lines.append(f"- Compared {len(sets)} ASO set(s).")
    for item in sets:
        if not isinstance(item, dict):
            continue
        lines.append(
            f"- {item.get('label') or item.get('set_id')}: {item.get('count', 0)} sequence(s) "
            f"({item.get('source_type')})."
        )
    if pairwise:
        lines.extend(["", "## Pairwise Exact Overlap"])
        for item in pairwise:
            if not isinstance(item, dict):
                continue
            lines.append(
                f"- {item.get('set_a_label')} vs {item.get('set_b_label')}: "
                f"{item.get('shared_count', 0)} shared sequence(s)."
            )
    provided_matches = payload.get("provided_matches") if isinstance(payload.get("provided_matches"), list) else []
    if provided_matches:
        lines.extend(["", "## Provided ASO Matches"])
        for idx, row in enumerate(provided_matches[:50], start=1):
            matches = row.get("matches") if isinstance(row.get("matches"), list) else []
            labels = [str(item.get("label") or item.get("set_id") or "").strip() for item in matches if isinstance(item, dict)]
            match_text = ", ".join(label for label in labels if label) or "no exact generated-set match"
            lines.append(f"{idx}. `{row.get('input_sequence')}`: {match_text}.")
    return "\n".join(lines).strip()


def _compact_candidate_row_for_ranking(row: Dict[str, Any]) -> Dict[str, Any]:
    from ..splice_recommendations import report_recommendation_fields
    sequence_payload = provided_inputs._normalize_aso_sequence(_first_measured_value(row, "Sequence", "sequence") or row.get("seq") or "")
    kept = {
        "sequence": sequence_payload.get("sequence"),
        "length": sequence_payload.get("length"),
        "gc_fraction": sequence_payload.get("gc_fraction"),
        "chrom": _candidate_row_chrom(row),
        "start": _candidate_row_start(row),
        "end": _candidate_row_end(row),
        "strand": _first_measured_value(row, "Strand", "strand"),
        "score": _first_measured_value(row, "Score", "score"),
        "times_mapped": _first_measured_value(row, "Times_mapped", "times_mapped"),
        "isoform_hit_count": _first_measured_value(row, "isoform_hit_count", "isoform_uniqueness_count"),
        "off_target_genes": _first_measured_value(row, "Off_target_genes", "off_target_genes"),
        "off_target_gene_ids": _first_measured_value(row, "Off_target_gene_ids", "off_target_gene_ids"),
        "off_target_exact_count": _first_measured_value(row, "Off_target_exact_count", "off_target_exact_count"),
        "off_target_1mm_count": _first_measured_value(row, "Off_target_1mm_count", "off_target_1mm_count"),
        "off_target_2mm_count": _first_measured_value(row, "Off_target_2mm_count", "off_target_2mm_count"),
        "off_target_3mm_count": _first_measured_value(row, "Off_target_3mm_count", "off_target_3mm_count"),
        "off_target_total_upto_mismatch_count": (
            _first_measured_value(row, "Off_target_total_upto_mismatch_count", "off_target_total_upto_mismatch_count")
        ),
        "off_target_mismatch_budget": _first_measured_value(row, "Off_target_mismatch_budget", "off_target_mismatch_budget"),
        "off_target_weighted_risk_score": (
            _first_measured_value(row, "Off_target_weighted_risk_score", "off_target_weighted_risk_score")
        ),
        "off_target_genes_by_mismatch": _first_measured_value(row, "Off_target_genes_by_mismatch", "off_target_genes_by_mismatch"),
        "off_target_gene_ids_by_mismatch": (
            _first_measured_value(row, "Off_target_gene_ids_by_mismatch", "off_target_gene_ids_by_mismatch")
        ),
        "off_target_expression_sum": _first_measured_value(row, "Off_target_expression_sum", "off_target_expression_sum"),
        "off_target_expression_ratio": _first_measured_value(row, "Off_target_expression_ratio", "off_target_expression_ratio"),
        "off_target_expression_sum_0mm": row.get("Off_target_expression_sum_0mm"),
        "off_target_expression_sum_1mm": row.get("Off_target_expression_sum_1mm"),
        "off_target_expression_sum_2mm": row.get("Off_target_expression_sum_2mm"),
        "off_target_expression_sum_3mm": row.get("Off_target_expression_sum_3mm"),
        "off_target_expression_weighted_risk": row.get("Off_target_expression_weighted_risk"),
        "secondary_hit": _first_measured_value(row, "Secondary_hit", "secondary_hit"),
        "isoform_conservation_score": _first_measured_value(row, "isoform_conservation_score", "isoform_uniqueness_score"),
        "isoform_conservation_count": _first_measured_value(row, "isoform_conservation_count", "isoform_uniqueness_count"),
        "isoform_conservation_class": _first_measured_value(row, "isoform_conservation_class", "isoform_uniqueness_class"),
        "source_path": row.get("_source_path"),
    }
    kept.update(report_recommendation_fields(row))
    kept["recorded_scientific_fields"] = {key: deepcopy(row[key]) for key in (
        "role_assignments",
        "isoform_uniqueness_score", "isoform_uniqueness_class", "isoform_coverage_fraction",
        "isoform_group_definitions", "isoform_ranking_status", "target_isoform_catalog_size",
        "target_group_coverage_fraction", "unclassified_isoform_match_count", "unclassified_isoform_matches",
        "isoform_hit_count", "isoform_total", "isoform_uniqueness_target_hits", "isoform_uniqueness_beneficial_hits",
        "off_target_gene_count", "off_target_exact_count_unit", "off_target_count_scope", "off_target_count_status",
        "selection_rank", "selection_score_components", "knockdown_proxy_rank", "knockdown_proxy_score_components",
        "target_accessibility", "target_accessibility_min_probability", "off_target_screening_status_by_species",
        "sequence_role", "synthesized_antisense_sequence", "target_binding_sequence", "chemistry_length", "chemistry_label",
    ) if key in row}
    return {key: value for key, value in kept.items() if value not in (None, "", [], {})}


def _compact_provided_aso_for_ranking(
    row: Dict[str, Any],
    generated_rows: List[Dict[str, Any]],
    target_locus: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    from . import recommendations as panel_review
    sequence = str(row.get("sequence") or row.get("raw_sequence") or "").strip().upper()
    comparison_sequence = str(row.get("comparison_sequence") or row.get("normalized_sequence") or sequence).strip().upper()
    nearest: List[Dict[str, Any]] = []
    for candidate in generated_rows:
        candidate_sequence = panel_review._candidate_row_sequence(candidate)
        if not candidate_sequence:
            continue
        overlap = max(
            panel_review._max_contiguous_sequence_overlap(comparison_sequence, candidate_sequence),
            panel_review._max_contiguous_sequence_overlap(sequence, candidate_sequence),
        )
        if overlap <= 0:
            continue
        compact_candidate = _compact_candidate_row_for_ranking(candidate)
        compact_candidate["max_contiguous_sequence_overlap"] = overlap
        nearest.append(compact_candidate)
    nearest.sort(
        key=lambda item: (
            -int(item.get("max_contiguous_sequence_overlap") or 0),
            _optional_int(item.get("times_mapped")) if _optional_int(item.get("times_mapped")) is not None else 10**9,
            -float(item.get("score") or 0) if str(item.get("score") or "").replace(".", "", 1).isdigit() else 0,
        )
    )
    from ..comparison_evidence import comparison_binding_evidence
    genomic_span = row.get("genomic_span") if isinstance(row.get("genomic_span"), dict) else {}
    kept = {
        "name": row.get("name") or row.get("aso_id"),
            "input_row_id": row.get("input_row_id"),
            "input_reconciliation": deepcopy(row.get("input_reconciliation")),
        "sequence": sequence,
        "comparison_sequence": comparison_sequence,
        "length": row.get("length"),
        "gc_fraction": row.get("gc_fraction"),
        "mapping_status": row.get("mapping_status"),
        "transcript_id": row.get("transcript_id"),
        "isoform_label": row.get("isoform_label"),
        "genomic_span": deepcopy(genomic_span) if genomic_span else None,
        "target_locus_overlap_bp": panel_review._locus_overlap_bp(genomic_span, target_locus),
        "mapping_hit_count": row.get("mapping_hit_count"),
        "reference_candidate_hit_count": row.get("reference_candidate_hit_count"),
        "terminal_classification": row.get("terminal_classification"),
        "first_drop_stage": row.get("first_drop_stage"),
        "first_drop_reason": row.get("first_drop_reason"),
        "stage_presence": deepcopy(row.get("stage_presence")) if isinstance(row.get("stage_presence"), dict) else None,
        "nearest_generated_candidates": nearest[:5],
        "reference_binding_evidence": comparison_binding_evidence(row),
        "input_metadata": deepcopy(row.get("input_metadata")),
        "source_file": row.get("source_file"),
        "source_row": row.get("source_row"),
        "chemistry": deepcopy(row.get("chemistry")),
    }
    return {key: value for key, value in kept.items() if value not in (None, "", [], {})}


def _first_measured_value(row, *keys):
    return next((row[k] for k in keys if row.get(k) not in (None, "")), None)


def _compact_existing_aso_evaluation_for_response(payload: Dict[str, Any]) -> Dict[str, Any]:
    rows = payload.get("provided_asos") if isinstance(payload.get("provided_asos"), list) else []
    compact_rows: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        genomic_span = row.get("genomic_span") if isinstance(row.get("genomic_span"), dict) else {}
        splice_eval = row.get("splice_eval_summary") if isinstance(row.get("splice_eval_summary"), dict) else {}
        orientation = row.get("orientation_interpretation") if isinstance(row.get("orientation_interpretation"), dict) else {}
        stage_results = row.get("stage_results") if isinstance(row.get("stage_results"), dict) else {}
        stage_statuses = {
            key: value.get("status")
            for key, value in stage_results.items()
            if isinstance(value, dict) and value.get("status") not in (None, "", [], {})
        }
        compact = {
            "name": row.get("name") or row.get("aso_id"),
            "input_row_id": row.get("input_row_id"),
            "input_reconciliation": deepcopy(row.get("input_reconciliation")),
            "sequence": row.get("sequence"),
            "length": row.get("length"),
            "gc_fraction": row.get("gc_fraction"),
            "maximum_homopolymer_run_nt": row.get("maximum_homopolymer_run_nt"),
            "principal_reference_exon_membership": deepcopy(row.get("principal_reference_exon_membership")),
            "chemistry_present": bool(row.get("chemistry")),
            "chemistry": deepcopy(row.get("chemistry")),
            "mapping_hits": deepcopy(row.get("mapping_hits")),
            "near_match_candidates": deepcopy(row.get("near_match_candidates")),
            "near_match_search": deepcopy(row.get("near_match_search")),
            "binding_evidence": deepcopy(row.get("binding_evidence")),
            "requested_feature_membership": deepcopy(row.get("requested_feature_membership")),
            "rna_context": row.get("rna_context"),
            "source_file": row.get("source_file"),
            "source_row": row.get("source_row"),
            "input_metadata": deepcopy(row.get("input_metadata")),
            "mapping_status": row.get("mapping_status"),
            "mapping_scope": row.get("mapping_scope"),
            "mapping_hit_count": row.get("mapping_hit_count"),
            "transcript_id": row.get("transcript_id"),
            "isoform_label": row.get("isoform_label"),
            "genomic_span": deepcopy(genomic_span) if genomic_span else None,
            "phastcons": row.get("phastcons"),
            "phylop": row.get("phylop"),
            "provided_sequence_role": orientation.get("provided_sequence_role"),
            "orientation_interpretation": {
                key: orientation.get(key)
                for key in (
                    "provided_sequence_role",
                    "match_orientation",
                    "input_sequence",
                    "matched_target_sequence",
                    "synthesized_antisense_sequence",
                    "evaluated_molecule_sequence",
                    "conditional_reverse_complement_sequence",
                    "requires_confirmation",
                    "original_molecule_exact_binding",
                    "sequence_role_confirmation",
                    "interpretation_note",
                )
                if orientation.get(key) not in (None, "", [], {})
            }
            or None,
            # Site identity and explicit missing values are part of the
            # measurement. Lossless prompt encoding handles repeated records.
            "splice_eval_summary": deepcopy(splice_eval) or None,
            "stage_statuses": stage_statuses or None,
            "near_match_skipped_reason": row.get("near_match_skipped_reason"),
            "off_target_genes": row.get("Off_target_genes") or row.get("off_target_genes"),
            "off_target_gene_ids": row.get("Off_target_gene_ids") or row.get("off_target_gene_ids"),
            "off_target_gene_count": row.get("off_target_gene_count"),
            "off_target_transcript_count": row.get("off_target_transcript_count"),
            "off_target_exact_count": _first_measured_value(row, "Off_target_exact_count", "off_target_exact_count"),
            "off_target_1mm_count": _first_measured_value(row, "Off_target_1mm_count", "off_target_1mm_count"),
            "off_target_2mm_count": _first_measured_value(row, "Off_target_2mm_count", "off_target_2mm_count"),
            "off_target_3mm_count": _first_measured_value(row, "Off_target_3mm_count", "off_target_3mm_count"),
            "off_target_total_upto_mismatch_count": (
                _first_measured_value(row, "Off_target_total_upto_mismatch_count", "off_target_total_upto_mismatch_count")
            ),
            "off_target_weighted_risk_score": (
                _first_measured_value(row, "Off_target_weighted_risk_score", "off_target_weighted_risk_score")
            ),
            "off_target_expression_sum": _first_measured_value(row, "Off_target_expression_sum", "off_target_expression_sum"),
            "off_target_expression_ratio": _first_measured_value(row, "Off_target_expression_ratio", "off_target_expression_ratio"),
            "off_target_expression_weighted_risk": (
                _first_measured_value(row, "Off_target_expression_weighted_risk", "off_target_expression_weighted_risk")
            ),
            "isoform_uniqueness_score": row.get("isoform_uniqueness_score"),
            "isoform_group_definitions": row.get("isoform_group_definitions"),
            "isoform_ranking_status": row.get("isoform_ranking_status"),
            "target_isoform_catalog_size": row.get("target_isoform_catalog_size"),
            "target_group_coverage_fraction": row.get("target_group_coverage_fraction"),
            "unclassified_isoform_match_count": row.get("unclassified_isoform_match_count"),
            "isoform_uniqueness_count": row.get("isoform_uniqueness_count"),
            "isoform_hit_count": _first_measured_value(row, "isoform_hit_count", "isoform_uniqueness_count"),
            "isoform_uniqueness_class": row.get("isoform_uniqueness_class"),
            "no_secondary_structure": row.get("No_secondary_structure"),
            "rnafold_mfe": row.get("RNAfold_MFE"),
            "selection_rank": row.get("selection_rank"),
            "selection_score_components": row.get("selection_score_components"),
            "knockdown_proxy_rank": row.get("knockdown_proxy_rank"),
            "knockdown_proxy_score_components": row.get("knockdown_proxy_score_components"),
            "ranking_scope": row.get("ranking_scope"),
            "ranking_status": row.get("ranking_status"),
            "off_target_exact_count_unit": row.get("off_target_exact_count_unit"),
            "off_target_count_scope": deepcopy(row.get("off_target_count_scope")),
            "off_target_count_status": row.get("off_target_count_status"),
            "off_target_query_sequence": row.get("off_target_query_sequence"),
            "off_target_query_role": row.get("off_target_query_role"),
            "off_target_observed_gene_count": row.get("off_target_observed_gene_count"),
            "off_target_mapping_capped": row.get("off_target_mapping_capped"),
            "off_target_mapping_count_lower_bound": row.get("off_target_mapping_count_lower_bound"),
        }
        compact_rows.append({key: value for key, value in compact.items() if value not in (None, "", [], {})})

    limitations = payload.get("limitations") if isinstance(payload.get("limitations"), list) else []
    scoring = payload.get("provided_aso_scoring") if isinstance(payload.get("provided_aso_scoring"), dict) else {}
    compact_scoring = {
        key: deepcopy(scoring.get(key))
        for key in (
            "status",
            "method",
            "row_count",
            "notes",
            "gene_resolution",
            "off_target_mapping",
            "off_target_count_scope",
            "off_target_expression",
            "isoform_uniqueness",
            "selection_ranking",
            "merge",
            "scored_tiles_path",
        )
        if scoring.get(key) not in (None, "", [], {})
    }
    compact_payload = {
        "task_type": payload.get("task_type"),
        "request_summary": payload.get("request_summary"),
        "provided_aso_count": payload.get("provided_aso_count"),
        "provided_asos": compact_rows,
        "evaluation_targets": payload.get("evaluation_targets"),
        "context_summary": payload.get("context_summary"),
        "mapping_strategy": payload.get("mapping_strategy"),
        "catalog_notes": payload.get("catalog_notes"),
        "reference_catalog": payload.get("reference_catalog"),
        "splice_related_request": payload.get("splice_related_request"),
        "near_match_scanning": payload.get("near_match_scanning"),
        "provided_aso_scoring": compact_scoring or None,
        "limitations_count": len(limitations),
        "limitations": limitations[:40],
        "response_payload_note": (
            "This is a compact response view. The full evaluation_summary artifact preserves all "
            "provided rows, chemistry strings, mapping hits, and stage details."
        ),
    }
    return attach_measurement_references({key: value for key, value in compact_payload.items() if value not in (None, "", [], {})})


def _comparison_response_fallback_markdown(
    provided_rows: List[Dict[str, Any]],
    generated_rows: List[Dict[str, Any]],
    comparison_payload: Dict[str, Any],
) -> str:
    lines = ["## ASO Comparison And Ranking"]
    lines.append(
        f"- Compared {comparison_payload.get('provided_count', len(provided_rows))} provided ASO(s) with "
        f"{comparison_payload.get('generated_count', len(generated_rows))} generated candidate sequence(s)."
    )
    lines.append(f"- Exact normalized overlaps: {comparison_payload.get('overlap_count', 0)}.")
    if provided_rows:
        lines.extend(["", "## Provided ASOs"])
        sorted_rows = sorted(
            provided_rows,
            key=lambda item: (
                -(item.get("target_locus_overlap_bp") if isinstance(item.get("target_locus_overlap_bp"), int) else -1),
                abs(float(item.get("gc_fraction") or 0.5) - 0.5),
            ),
        )
        for idx, row in enumerate(sorted_rows, start=1):
            overlap = row.get("target_locus_overlap_bp")
            overlap_text = f"; target_overlap_bp={overlap}" if isinstance(overlap, int) else ""
            nearest = row.get("nearest_generated_candidates") if isinstance(row.get("nearest_generated_candidates"), list) else []
            nearest_text = ""
            if nearest:
                best = nearest[0]
                nearest_text = (
                    f"; nearest_generated_overlap={best.get('max_contiguous_sequence_overlap')} bp"
                    f"; nearest_score={best.get('score')}"
                    f"; nearest_times_mapped={best.get('times_mapped')}"
                )
            lines.append(
                f"{idx}. `{row.get('name')}` `{row.get('sequence')}`: "
                f"mapped={row.get('mapping_status')}; GC={row.get('gc_fraction')}{overlap_text}{nearest_text}."
            )
    if generated_rows:
        lines.extend(["", "## Generated Candidates"])
        for idx, row in enumerate(generated_rows[:10], start=1):
            lines.append(
                f"{idx}. `{row.get('sequence')}` {row.get('chrom')}:{row.get('start')}-{row.get('end')}; "
                f"score={row.get('score')}; GC={row.get('gc_fraction')}; times_mapped={row.get('times_mapped')}."
            )
    return "\n".join(lines).strip()


def _build_compare_aso_sets_response(
    *,
    state: Dict[str, Any],
    request_envelope: Dict[str, Any],
    comparison_payload: Dict[str, Any],
    evaluated_payload: Dict[str, Any],
    generated_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    from . import request_tools as task_tools
    # When every set is a submitted physical molecule set, use the verified
    # alignment and overlap records directly. Free-form synthesis has confused
    # reverse-complement target equivalence with submitted-sequence identity.
    set_summaries = comparison_payload.get("sets") if isinstance(comparison_payload.get("sets"), list) else []
    if len(set_summaries) >= 2 and all(
        isinstance(item, dict) and item.get("source_type") == "provided" for item in set_summaries
    ):
        evaluated_rows = evaluated_payload.get("provided_asos") if isinstance(evaluated_payload.get("provided_asos"), list) else []
        grouped = []
        for item in set_summaries:
            set_id = str(item.get("set_id") or "")
            rows = [row for row in evaluated_rows if isinstance(row, dict) and
                    str(row.get("set_id") or (
                        row.get("input_metadata", {}).get("set_id")
                        if isinstance(row.get("input_metadata"), dict) else ""
                    )) == set_id]
            grouped.append({"set_id": set_id, "source_type": "provided", "rows": rows})
        from ..provided_set_comparison import submitted_set_response
        grounded = submitted_set_response(grouped, evaluated_payload, comparison_payload)
        if grounded is not None:
            return grounded
    target_context = request_envelope.get("target_context")
    if not isinstance(target_context, dict):
        task_context = request_envelope.get("task_context") if isinstance(request_envelope.get("task_context"), dict) else {}
        target_context = task_context.get("target_context") if isinstance(task_context.get("target_context"), dict) else {}
    target_locus = target_context.get("locus") if isinstance(target_context.get("locus"), dict) else None
    provided_asos = (evaluated_payload.get("provided_asos")
        if isinstance(evaluated_payload.get("provided_asos"), list)
        else provided_inputs._normalize_provided_asos(request_envelope))
    # A multi-set payload already carries a balanced, explicitly scoped sample
    # of each set. Repeating one set's full rows can exceed provider context and
    # biases the response toward whichever child happened to finish first.
    per_set_evidence = comparison_payload.get("candidate_evidence_by_set") or []
    compact_generated = ([_compact_candidate_row_for_ranking(row) for row in generated_rows[:200]]
                         if not per_set_evidence else [])
    compact_provided = [
        _compact_provided_aso_for_ranking(row, generated_rows, target_locus)
        for row in provided_asos
        if isinstance(row, dict)
    ]
    response_meta = task_results._task_scoped_response_metadata(
        parent_request_text=state.get("request"),
        request_envelope=request_envelope,
        task_context=request_envelope.get("task_context") if isinstance(request_envelope.get("task_context"), dict) else {},
    )
    from ..comparison_evidence import response_comparison_context
    response_input = {
        "task_type": "compare_aso_sets",
        "request_text": response_meta.get("request_text"),
        "request_summary": response_meta.get("request_summary"),
        "analysis_instruction": (
            "Compare the sets listed in comparison_summary using only their recorded source types and candidate "
            "evidence. Rank candidates only when the evidence supports it, preserve submitted physical sequence "
            "identity separately from reverse-complement target interpretations, and state missing evidence or limitations."
        ),
        "comparison_summary": response_comparison_context(comparison_payload),
        "provided_aso_evaluation": {
            "context_summary": evaluated_payload.get("context_summary"),
            "mapping_strategy": evaluated_payload.get("mapping_strategy"),
            "reference_context_coverage": evaluated_payload.get("reference_context_coverage"),
            "provided_asos": compact_provided,
            "limitations": evaluated_payload.get("limitations") or [],
        },
        "generated_candidate_rows_examined": compact_generated,
        "generated_candidate_row_count": len(generated_rows),
        "request_envelope": response_meta.get("request_envelope"),
    }
    try:
        response = task_tools._run_workbench_response_sync(response_input)
    except ProviderInterruption:
        raise
    except Exception as exc:
        response = {
            "answer_summary": "ASO comparison completed, but LLM response synthesis failed.",
            "markdown": _comparison_response_fallback_markdown(compact_provided, compact_generated, comparison_payload),
            "assumptions": [],
            "limitations": [f"workbench_response_failed: {exc}"],
            "evidence_refs": [],
            "suggested_followups": [],
        }
    if not isinstance(response, dict):
        response = {}
    markdown = str(response.get("markdown") or "").strip()
    if not markdown:
        markdown = _comparison_response_fallback_markdown(compact_provided, compact_generated, comparison_payload)
        response["markdown"] = markdown
    response.setdefault("answer_summary", "ASO comparison and ranking summary generated.")
    response.setdefault("assumptions", [])
    response.setdefault("limitations", [])
    response.setdefault("evidence_refs", [])
    response.setdefault("suggested_followups", [])
    response["analysis_context"] = {
        "provided_asos": compact_provided,
        "generated_candidate_rows_examined": compact_generated,
        "generated_candidate_row_count": len(generated_rows),
    }
    return response
