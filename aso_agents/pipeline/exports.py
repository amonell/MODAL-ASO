"""Assemble composite reports and materialize requested export formats."""

import csv
import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifacts as file_inventory, runtime as runtime_services, state as run_state, tasks as task_results,
)
from aso_agents.excel_values import (
    excel_cell_value as _v2_excel_cell_value, ordered_columns as _v2_excel_columns,
)
from aso_agents.report_rows import _summary_markdown_answer_lead
from aso_agents.report_summary import _chooser_focused_v2_markdown
from aso_agents.report_workbook import (
    _native_evaluation_table_rows, _provided_aso_export_rows, _V2_EXCEL_SHEETS, _write_v2_excel_outputs,
    _write_v2_rows_excel,
)
from aso_agents.run_layout import ensure_run_parent


def _basic_html_document(title: str, body_markdown: str, *, run_dir=None) -> str:
    from ..readable_report import basic_document
    return basic_document(title, body_markdown, run_dir)


def _iter_completed_design_payloads(response_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()

    completed_context = (
        response_payload.get("completed_task_context")
        if isinstance(response_payload.get("completed_task_context"), dict)
        else {}
    )
    for value in completed_context.values():
        if not isinstance(value, dict):
            continue
        if str(value.get("task_type") or "").strip() != "design_new_asos":
            continue
        task_id = str(value.get("task_id") or "").strip()
        child_run_dir = str(value.get("child_run_dir") or "").strip()
        key = (task_id, child_run_dir)
        if key in seen:
            continue
        seen.add(key)
        payloads.append(deepcopy(value))

    completed_tasks = response_payload.get("completed_tasks")
    if not isinstance(completed_tasks, list):
        return payloads
    for entry in completed_tasks:
        if not isinstance(entry, dict):
            continue
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else entry
        if not isinstance(payload, dict):
            continue
        task_type = str(payload.get("task_type") or entry.get("task_type") or "").strip()
        if task_type != "design_new_asos":
            continue
        normalized = deepcopy(payload)
        if not normalized.get("task_id") and entry.get("task_id"):
            normalized["task_id"] = entry.get("task_id")
        if not normalized.get("task_label") and entry.get("label"):
            normalized["task_label"] = entry.get("label")
        task_id = str(normalized.get("task_id") or "").strip()
        child_run_dir = str(normalized.get("child_run_dir") or "").strip()
        key = (task_id, child_run_dir)
        if key in seen:
            continue
        seen.add(key)
        payloads.append(normalized)
    return payloads


def _composite_design_tab_entries(response_payload: Dict[str, Any], run_dir: str) -> List[Dict[str, str]]:
    from ..report_presentation import artifact_href, local_report_artifact
    entries: List[Dict[str, str]] = []
    for idx, payload in enumerate(_iter_completed_design_payloads(response_payload), start=1):
        child_run_dir = str(payload.get("child_run_dir") or "").strip()
        if not child_run_dir:
            continue
        child_path = local_report_artifact(run_dir, child_run_dir)
        if child_path is None or not child_path.is_dir():
            continue
        child_run_dir = str(child_path)
        child_html_path = run_state._run_path(child_run_dir, "report.html")
        if not child_html_path.exists():
            continue
        child_md_path = run_state._run_path(child_run_dir, "report.md")
        structured_goal = payload.get("child_structured_goal") if isinstance(payload.get("child_structured_goal"), dict) else {}
        task_context = payload.get("task_context") if isinstance(payload.get("task_context"), dict) else {}
        program_key = task_results._design_program_key_from_structured_goal(structured_goal, task_context)
        program_label = {"gapmer_knockdown": "Gapmer ASOs", "splice_switching": "Splicing ASOs"}.get(program_key, "ASO design")
        gene_label = str(structured_goal.get("gene_symbol") or task_context.get("gene_symbol") or "").strip()
        tab_label = f"{gene_label} · {program_label}" if gene_label else program_label
        title = str(payload.get("task_label") or payload.get("label") or "").strip() or tab_label
        summary = task_results._report_summary_line(str(payload.get("report_excerpt") or ""))
        rel_html = artifact_href(child_html_path, run_dir)
        rel_md = artifact_href(child_md_path, run_dir) if child_md_path.exists() else ""
        rel_dir = artifact_href(child_run_dir, run_dir)
        html_uri = child_html_path.resolve().as_uri()
        md_uri = child_md_path.resolve().as_uri() if child_md_path.exists() else ""
        run_dir_uri = Path(child_run_dir).resolve().as_uri()
        entries.append(
            {
                "tab_id": f"design-tab-{idx}",
                "tab_label": tab_label,
                "title": title,
                "summary": summary,
                "html_href": rel_html,
                "md_href": rel_md,
                "run_dir_href": rel_dir,
                "html_uri": html_uri,
                "md_uri": md_uri,
                "run_dir_uri": run_dir_uri,
            }
        )
    return entries


def _composite_html_document(
    *,
    title: str,
    body_markdown: str,
    response_payload: Dict[str, Any],
    run_dir: str,
) -> str:
    from ..report_presentation import link_child_report_excerpts
    from ..readable_report import composite_document
    design_tabs = _composite_design_tab_entries(response_payload, run_dir)
    body_markdown = link_child_report_excerpts(body_markdown, response_payload, run_dir)
    if not design_tabs:
        return _basic_html_document(title, body_markdown, run_dir=run_dir)
    return composite_document(title, body_markdown, design_tabs, run_dir)


def _requested_output_paths(run_dir: str, requested_outputs: Optional[List[Dict[str, Any]]]) -> List[Path]:
    """Resolve filenames or explicit directories without inferring table semantics."""
    from ..requested_artifacts import requested_file_destination
    paths: List[Path] = []
    for item in requested_outputs or []:
        if not isinstance(item, dict):
            continue
        explicit = str(item.get("path") or "").strip()
        candidates = [explicit] if explicit else []
        if not explicit:
            for field in ("kind", "label"):
                text = str(item.get(field) or "")
                candidates.extend(re.findall(r"(?<![\w/])(?:[\w./-]+\.(?:csv|tsv|md|markdown|json|xlsx))\b", text, re.I))
        for name in candidates:
            path = Path(name).expanduser()
            if not path.is_absolute():
                path = Path(run_dir) / path
            if explicit:
                path = requested_file_destination(item, path)
            if path not in paths:
                paths.append(path)
    return paths


def _write_requested_evaluation_exports(
    run_dir: str, response_payload: Dict[str, Any], markdown_text: str,
    requested_outputs: Optional[List[Dict[str, Any]]],
    evidence_outputs: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Honor explicit evaluation filenames without guessing from the input paths."""
    paths = _requested_output_paths(run_dir, requested_outputs)
    outputs: Dict[str, str] = {}
    rows = _provided_aso_export_rows(response_payload)
    for index, path in enumerate(paths, 1):
        suffix = path.suffix.lower()
        if suffix in {".html", ".htm"}:
            # The canonical HTML is written after these evidence exports.
            # Final delivery copies it with its bounded, portable downloads.
            continue
        if suffix not in {".csv", ".tsv", ".md", ".markdown", ".json", ".xlsx"}:
            raise ValueError(f"unsupported_evaluation_export: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if suffix in {".csv", ".tsv"}:
            if not rows:
                raise ValueError("evaluation_export_has_no_rows")
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=_v2_excel_columns(rows), delimiter="\t" if suffix == ".tsv" else ",")
                writer.writeheader()
                writer.writerows({key: _v2_excel_cell_value(value) for key, value in row.items()} for row in rows)
        elif suffix in {".md", ".markdown"}:
            from ..evaluation_report import package_evaluation_evidence
            exported_markdown, assets = package_evaluation_evidence(
                markdown_text, path, evidence_outputs or {},
            )
            path.write_text(exported_markdown, encoding="utf-8")
            for asset_name, asset_path in assets.items():
                outputs[f"requested_export_{index}_asset_{asset_name}"] = asset_path
        elif suffix == ".json":
            path.write_text(json.dumps(response_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            written, error = _write_v2_rows_excel(rows, path, sheet_groups=_V2_EXCEL_SHEETS)
            if error or not written:
                raise ValueError(f"evaluation_export_failed: {error}")
        outputs["requested_export_" + str(index)] = str(path)
    return outputs


def _native_design_producer(state: Dict[str, Any], run_dir: str, task_id: str) -> Optional[Path]:
    """Resolve one completed design's root from its own recorded task result."""
    envelope = state.get("request_envelope") or {}
    tasks = envelope.get("tasks") or []
    task = next((item for item in tasks if item.get("task_id") == task_id), None)
    if task is None or task.get("task_type") != "design_new_asos":
        return None
    producer = Path(run_dir).resolve()
    root_name = "v3_tasks" if envelope.get("schema_version") == "v3" else "v2_tasks"
    result_path = run_state._run_path(run_dir, root_name, task_id, "design_task_result.json")
    if result_path.is_file():
        result = run_state._read_json(result_path)
        child = Path(result.get("child_run_dir") or "").resolve()
        child_root = producer / "child_runs"
        if (result.get("task_id") != task_id or child == child_root
                or not child.is_relative_to(child_root)
                or result.get("child_status") not in {"run_complete", "completed"}):
            raise ValueError("requested_output_native_producer_invalid:" + task_id)
        return child
    return producer if len(tasks) == 1 else None


def _native_export_catalog(state: Dict[str, Any], run_dir: str, task_id: str) -> Dict[str, str]:
    """Bind artifacts to their recorded producer, without selecting a sibling."""
    envelope = state.get("request_envelope") or {}
    tasks = envelope.get("tasks") or []
    task = next((item for item in tasks if item.get("task_id") == task_id), None)
    if task is None:
        return {}
    producer = Path(run_dir).resolve()
    if task.get("task_type") == "design_new_asos":
        producer = _native_design_producer(state, run_dir, task_id)
        if producer is None:
            return {}
    elif task.get("task_type") == "compare_aso_sets" or (
        task.get("task_type") != "build_composite_report" and len(tasks) != 1
    ):
        # Native analytical tasks can own their own Markdown result. A final
        # output bound to that task must not silently borrow a sibling's or
        # the parent's report.
        root_name = "v3_tasks" if envelope.get("schema_version") == "v3" else "v2_tasks"
        task_root = run_state._run_path(run_dir, root_name, task_id)
        manifest = task_root / "task_outputs_manifest.json"
        if not manifest.is_file():
            return {}
        record = run_state._read_json(manifest)
        candidate = Path((record.get("artifacts") or {}).get("markdown") or "").resolve()
        if record.get("task_id") != task_id or not candidate.is_relative_to(task_root.resolve()) or not candidate.is_file():
            return {}
        catalog = {"report_md": str(candidate)}
        if task.get("task_type") in {"compare_aso_sets", "evaluate_existing_aso_set"}:
            table = Path((record.get("artifacts") or {}).get("comparison_table_csv") or "").resolve()
            if table.is_relative_to(task_root.resolve()) and table.is_file():
                catalog["comparison_table_csv"] = str(table)
        return catalog
    artifacts = run_state._core_artifact_paths(str(producer))
    from ..requested_artifacts import NATIVE_EXPORT_FORMATS
    catalog = {key: artifacts[key] for key in NATIVE_EXPORT_FORMATS if key in artifacts}
    if "generated_aso_set_json" in artifacts:
        catalog["design_panel_csv"] = str(Path(artifacts["generated_aso_set_json"]).with_name("design_panel.csv"))
    catalog = {key: path for key, path in catalog.items() if Path(path).is_file()}
    if task.get("task_type") == "build_composite_report":
        # A composite owns its report, while a design dependency owns its panel.
        # Inherit a native role only if exactly one completed direct design
        # dependency supplies it. Distinct child panels must stay distinct.
        child_catalogs = [
            _native_export_catalog(state, run_dir, child_id)
            for child_id in task.get("depends_on") or []
            if any(item.get("task_id") == child_id and item.get("task_type") == "design_new_asos"
                   for item in tasks)
        ]
        for key in ("design_panel_csv", "generated_aso_set_json"):
            if key in catalog:
                continue
            sources = {child[key] for child in child_catalogs if key in child}
            if len(sources) == 1:
                catalog[key] = sources.pop()
    return catalog


def _composite_design_output_producer(task, tasks_by_id, spec, destination, key):
    """Resolve a design panel bound to a composite only with unique typed identity."""
    if (not isinstance(task, dict) or task.get("task_type") != "build_composite_report"
            or key not in {"design_panel_csv", "generated_aso_set_json"}):
        return None
    candidates = []
    for task_id in task.get("depends_on") or []:
        child = tasks_by_id.get(task_id)
        if not isinstance(child, dict) or child.get("task_type") != "design_new_asos":
            continue
        context = child.get("context") if isinstance(child.get("context"), dict) else {}
        structured = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
        symbol = str(context.get("gene_symbol") or structured.get("gene_symbol") or "").strip()
        if symbol:
            candidates.append((task_id, symbol))
    if len(candidates) < 2 or len({symbol.casefold() for _, symbol in candidates}) != len(candidates):
        return None

    def mentions(symbol, text):
        symbol, text = symbol.casefold(), str(text or "").casefold()
        offset = 0
        while (index := text.find(symbol, offset)) >= 0:
            before = text[index - 1] if index else ""
            end = index + len(symbol)
            after = text[end] if end < len(text) else ""
            if not before.isalnum() and not after.isalnum():
                return True
            offset = index + 1
        return False

    label_matches = {task_id for task_id, symbol in candidates if mentions(symbol, spec.get("label"))}
    path_matches = {task_id for task_id, symbol in candidates if mentions(symbol, destination.stem)}
    if len(label_matches) > 1 or len(path_matches) > 1:
        return None
    if label_matches and path_matches and label_matches != path_matches:
        return None
    selected = label_matches or path_matches
    return next(iter(selected)) if len(selected) == 1 else None


def _bounded_completed_evaluation_evidence(
    state: Dict[str, Any], *, evidence_directory: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Carry attested per-molecule measurements to downstream report writers."""
    _, completed_tasks = task_results._collect_completed_task_outputs(state)
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    evaluation_evidence = []
    for task in completed_tasks:
        if task.get("task_type") != "evaluate_existing_aso_set":
            continue
        payload = task.get("payload") if isinstance(task.get("payload"), dict) else {}
        source = payload.get("evaluation_summary") if isinstance(payload.get("evaluation_summary"), dict) else payload
        if not isinstance(source.get("provided_asos"), list):
            continue
        from ..reference_report_projection import evaluation_projection, alignment_export_observation
        projection = evaluation_projection(source)
        rows = []
        for row in source["provided_asos"][:100]:
            if not isinstance(row, dict):
                continue
            hits = row.get("mapping_hits") if isinstance(row.get("mapping_hits"), list) else []
            near = row.get("near_match_candidates") if isinstance(row.get("near_match_candidates"), list) else []
            rows.append({
                "name": row.get("name") or row.get("aso_id"),
                "input_row_id": row.get("input_row_id"),
                "source_file": row.get("source_file"), "source_row": row.get("source_row"),
                "input_metadata": row.get("input_metadata"),
                "sequence": row.get("sequence"),
                "length": row.get("length"),
                "gc_fraction": row.get("gc_fraction"),
                "maximum_homopolymer_run_nt": row.get("maximum_homopolymer_run_nt"),
                "orientation_interpretation": row.get("orientation_interpretation"),
                "principal_reference_exon_membership": row.get("principal_reference_exon_membership"),
                "mapping_hits": [alignment_export_observation(hit)
                    for hit in hits[:5] if isinstance(hit, dict)],
                "mapping_hits_total": len(hits),
                "mapping_hits_preview_truncated": len(hits) > 5,
                "near_match_candidates": [alignment_export_observation(hit)
                    for hit in near[:3] if isinstance(hit, dict)],
                "near_match_candidates_total": len(near),
                "near_match_candidates_preview_truncated": len(near) > 3,
                "off_target_count_scope": row.get("off_target_count_scope"),
            })
        entry = {
            "task_id": task.get("task_id"),
            "context_summary": source.get("context_summary"),
            "total_rows": len(source["provided_asos"]),
            "rows_truncated": len(source["provided_asos"]) > len(rows),
            "source_json_path": str(
                (task_artifacts.get(task.get("task_id")) or {}).get("json")
                or (task_artifacts.get(task.get("task_id")) or {}).get("response_json") or ""
            ),
            "rows": rows,
            "reference_projection_is_complete": True,
            "reference_projection_scope": "All supplied observations and all retained alignment records. This does not establish exhaustive reference search coverage; retain each recorded search_scope.",
            "preview_count_scope": "Counts describe recorded observations across reference groups, RNA contexts, orientations and mismatch criteria. They are not the expected count for a requested subset or a newly computed search.",
        }
        if evidence_directory is None:
            entry["reference_projection"] = projection
        else:
            from ..output_evidence import store_reference_projection
            entry["reference_projection_file"] = store_reference_projection(projection, evidence_directory)
        evaluation_evidence.append(entry)
    return evaluation_evidence


def _materialize_requested_final_outputs(state: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    """Render explicit files from native results without replacing those results."""
    from . import request_tools as task_tools
    from ..analysis_execution import execute_analysis_program
    from ..requested_artifacts import (
        requested_artifact_errors, requested_artifact_sha256,
        native_export_key, copy_native_export,
    )
    envelope = state.get("request_envelope") or {}
    requested = _requested_output_paths(run_dir, envelope.get("final_outputs"))
    directory = run_state._write_run_path(run_dir, "requested_artifacts")
    receipt_path = directory / "delivery.json"
    prior_delivery = run_state._read_json(receipt_path) if receipt_path.is_file() else {}
    # A generic exporter or failed program may already have created these
    # paths without satisfying the custom output contract. Reuse requires a
    # completed analysis task or a successful delivery of the same bytes for
    # this request. File existence alone must not bypass content review.
    contract_sha256 = hashlib.sha256(json.dumps({
        "request_text": str(state.get("request") or ""),
        "request_envelope": envelope,
    }, sort_keys=True).encode()).hexdigest()
    prior_verified = (prior_delivery.get("ok") is True
                      and prior_delivery.get("contract_sha256") == contract_sha256)
    completed_native_paths: Set[str] = set()
    tasks_by_id = {
        str(task.get("task_id") or ""): task
        for task in envelope.get("tasks") or [] if isinstance(task, dict)
    }
    for spec in envelope.get("final_outputs") or []:
        if not isinstance(spec, dict):
            continue
        task_id = str(spec.get("task_id") or "")
        task = tasks_by_id.get(task_id)
        if not task or str(task.get("task_type") or "") != "sandbox_analysis":
            continue
        task_root = run_state._run_path(run_dir,
                              "v3_tasks" if envelope.get("schema_version") == "v3" else "v2_tasks",
                              task_id)
        status_path = task_root / "task_status.json"
        status = run_state._read_json(status_path) if status_path.is_file() else {}
        if (status.get("task_id") != task_id
                or status.get("status") not in {"sandbox_analysis_ready", "report_ready", "completed"}):
            continue
        artifact_paths = {
            str(value) for key, value in (status.get("artifacts") or {}).items()
            if key.startswith("requested_export_") and isinstance(value, str)
        }
        for path in _requested_output_paths(run_dir, [spec]):
            if str(path) in artifact_paths and not requested_artifact_errors([path]):
                completed_native_paths.add(str(path))
    current_hashes = {str(path): requested_artifact_sha256(path) for path in requested
                      if not requested_artifact_errors([path])}
    pending = [path for path in requested if str(path) not in current_hashes
               or (str(path) not in completed_native_paths
                   and (not prior_verified or (prior_delivery.get("output_sha256") or {}).get(str(path))
                        != current_hashes[str(path)]))]
    if not requested or not pending:
        return {"ok": True, "already_present": True, "paths": [str(path) for path in requested]}
    directory.mkdir(parents=True, exist_ok=True)
    native_exports, native_sources, bindings = [], {}, {}
    for spec in envelope.get("final_outputs") or []:
        if not isinstance(spec, dict):
            continue
        for path in _requested_output_paths(run_dir, [spec]):
            if path not in pending:
                continue
            key = native_export_key(spec, path)
            task_id = str(spec.get("task_id") or "")
            task = tasks_by_id.get(task_id)
            if (key is None and isinstance(task, dict)
                    and task.get("task_type") == "compare_aso_sets"
                    and path.suffix.lower() == ".csv"
                    and "comparison_table_csv" in _native_export_catalog(state, run_dir, task_id)):
                key = "comparison_table_csv"
            producer = _composite_design_output_producer(task, tasks_by_id, spec, path, key)
            if producer:
                task_id = producer
            scope = spec.get("source_scope") or {}
            if scope and key != "design_panel_csv":
                raise ValueError(f"requested_output_scope_unsupported:{key}:{path}")
            binding = (task_id, key, json.dumps(scope, sort_keys=True))
            if path in bindings and bindings[path] != binding:
                raise ValueError(f"requested_output_ambiguous_producer:{path}")
            bindings[path] = binding
    for path, (task_id, key, scope_json) in bindings.items():
        catalog = _native_export_catalog(state, run_dir, task_id)
        native_sources[task_id] = catalog
        if key:
            if key not in catalog:
                raise ValueError(f"requested_output_native_source_unavailable:{task_id}:{key}")
            native_exports.append(copy_native_export(Path(catalog[key]), path, scope=json.loads(scope_json),
                                                     source_root=Path(run_dir)))
    attempted_paths = list(pending)
    copied = {item["destination"] for item in native_exports}
    pending = [path for path in pending if str(path) not in copied]
    if not pending:
        from ..report_presentation import refresh_delivered_report_downloads
        native_exports = refresh_delivered_report_downloads(run_dir, envelope.get("final_outputs"), native_exports)
        receipt = {"ok": True, "paths": [str(path) for path in requested],
                   "attempted_paths": [str(path) for path in attempted_paths],
                   "native_exports": native_exports, "execution_attempts": [], "validation_errors": []}
        receipt.update(contract_sha256=contract_sha256,
                       output_sha256={str(path): requested_artifact_sha256(path) for path in requested})
        receipt_path.write_text(json.dumps(receipt, indent=2))
        return receipt
    prior_attempts = [p for p in (directory / "execution_attempts").glob("*") if p.is_dir() and p.name.isdigit()]
    if len(prior_attempts) >= 3:
        return {"ok": False, "error": "requested_output_execution_budget_exhausted"}
    declared = task_results._build_sandbox_declared_inputs(state, envelope)
    # Inputs can belong to individual task contexts rather than the outer
    # envelope. Retain those producer boundaries and actual source schemas;
    # the writer must not reconstruct them from a prose result or a sibling.
    declared["task_inputs"] = [
        {"task_id": task_id, "task_type": task.get("task_type"),
         "declared_inputs": task_results._build_sandbox_declared_inputs(
             {}, task_results._task_scoped_request_envelope(envelope, task))}
        for task_id, task in tasks_by_id.items()
    ]
    # Generated code reads this manifest at runtime. Keep its task-scoped
    # native catalog identical to the catalog supplied to the model below;
    # core-artifact inventories need not contain every final export source.
    declared["native_export_sources"] = native_sources
    # The generated program sees the same public request contract at runtime
    # as the coder saw in its payload, without guessing it from source reports.
    declared["request_text"] = str(state.get("request") or "")
    declared["request_envelope"] = deepcopy(envelope)
    # Keep the source paths and a bounded inventory. Large completed runs can
    # have hundreds of intermediate files; sending every indexed sample to the
    # report provider can exceed its context window before export begins.
    completed_context = file_inventory._build_artifact_context({"artifact_refs": [{"path": run_dir}]})
    completed_index = completed_context.get("artifact_index") or {}
    declared["completed_run"] = {
        "run_dir": run_dir,
        "artifacts": run_state._discover_core_artifacts(run_dir),
        "artifact_context": {
            "artifact_refs": completed_context.get("artifact_refs", []),
            "entries": completed_context.get("entries", []),
            "key_tables": file_inventory._artifact_index_key_tables(completed_index, limit=20),
            "key_artifacts": [
                item for ref in completed_index.get("refs", [])
                for item in (ref.get("key_artifacts") or [])
            ][:40],
            "indexed_file_count": (completed_index.get("aggregate") or {}).get("file_count_indexed", 0),
            "index_truncated": (completed_index.get("aggregate") or {}).get("file_count_truncated", False),
        },
    }
    # Give the output writer measured task evidence directly. A file inventory
    # and prose report can omit reference identity, exon membership or exact
    # mapping coordinates even though the completed evaluation recorded them.
    # Keep this bounded per molecule; full alignment catalogs stay on disk.
    evaluation_evidence = _bounded_completed_evaluation_evidence(
        state, evidence_directory=directory / "evaluation_observations")
    if evaluation_evidence:
        declared["completed_run"]["evaluation_evidence"] = evaluation_evidence
    evaluation_sources = [Path(entry["reference_projection_file"]["path"])
                          for entry in evaluation_evidence if entry.get("reference_projection_file")]
    supplied_sources = [
        Path(item["path"])
        for inputs in [declared, *(entry["declared_inputs"] for entry in declared["task_inputs"])]
        for key in ("artifact_refs", "provided_input_files")
        for item in inputs.get(key) or []
        if isinstance(item, dict) and item.get("path") and Path(item["path"]).is_file()
        and (key != "artifact_refs" or Path(item["path"]) not in requested)
    ]
    from ..design_export_evidence import design_export_evidence
    from ..design_observation_tables import write_design_observations
    design_evidence = []
    for task_id, task in tasks_by_id.items():
        if task.get("task_type") != "design_new_asos":
            continue
        try:
            producer = _native_design_producer(state, run_dir, task_id)
        except ValueError as exc:
            design_evidence.append({"task_id": task_id, "sources": [], "resolution_error": str(exc)})
            continue
        if producer is not None:
            evidence = design_export_evidence(task_id, producer, run_state._run_path)
            observations = write_design_observations(
                evidence, directory / "design_observations",
                runtime_services._goal_runtime_module()._tile_row_overlap_intervals)
            if observations:
                evidence["observations"] = observations
                evidence["sources"].append(observations)
            design_evidence.append(evidence)
    if design_evidence:
        declared["completed_run"]["design_evidence"] = design_evidence
    # The file inventory identifies the native report but does not convey its
    # scientific statements to the output writer. Include bounded source text
    # so chemistry, screening scope, unknown bins and ranking provenance can
    # be carried into requested exports without being guessed from filenames.
    native_report = Path(run_dir) / "report.md"
    if native_report.is_file():
        report_text = native_report.read_text(encoding="utf-8", errors="replace")
        report_limit = 60000
        declared["completed_run"]["native_report"] = {
            "path": str(native_report),
            "text": report_text if len(report_text) <= report_limit else
                report_text[:report_limit // 2] + "\n[Middle omitted; read the source file for complete evidence.]\n" + report_text[-report_limit // 2:],
            "truncated": len(report_text) > report_limit,
        }
    resolved_goal = run_state._read_json(Path(run_dir) / "artifacts/intake/structured_goal.json")
    if isinstance(resolved_goal, dict):
        chemistry = resolved_goal.get("chemistry")
        declared["completed_run"]["resolved_design_context"] = {
            "intent": resolved_goal.get("intent"),
            "target_region": resolved_goal.get("target_region"),
            "transcript_lock": resolved_goal.get("transcript_lock"),
            "chemistry": chemistry.get("recommendation") if isinstance(chemistry, dict) else chemistry,
            "candidate_selection_policy": resolved_goal.get("candidate_selection_policy"),
            "candidate_minimum_genomic_gap_nt": resolved_goal.get("candidate_minimum_genomic_gap_nt"),
            "candidate_panel_objectives": resolved_goal.get("candidate_panel_objectives"),
            "candidate_role_selection": resolved_goal.get("candidate_role_selection"),
        }
    bound_design_tasks = {entry["task_id"] for entry in design_evidence if entry.get("observations")}
    source_bound_workbooks = [str(path) for path in pending if path.suffix.lower() == ".xlsx"
                              and bindings.get(path, (None,))[0] in bound_design_tasks]
    design_catalog = None
    if source_bound_workbooks:
        from ..design_workbooks import write_design_catalog
        design_catalog = write_design_catalog(declared, directory / "design_catalog.json")
        declared["completed_run"]["design_catalog"] = design_catalog
        declared["requested_design_workbooks"] = [{"path": path, "task_id": bindings[Path(path)][0]}
                                                   for path in source_bound_workbooks]
    from ..analysis_input_paths import write_analysis_manifest
    readonly_outputs = list(dict.fromkeys(
        [path for path in requested if path not in pending]
        + [Path(path) for catalog in native_sources.values() for path in catalog.values()
           if Path(path) not in pending]
        + [Path(source["path"]) for evidence in design_evidence for source in evidence["sources"]]
        + evaluation_sources + supplied_sources
        + ([Path(design_catalog["path"])] if design_catalog else [])))
    write_analysis_manifest(directory, declared, pending, readonly_outputs)
    from ..analysis_process import analysis_timeout_seconds
    execution_timeout = analysis_timeout_seconds()
    result = execute_analysis_program(
        directory=directory,
        payload={"operation": "render_requested_outputs", "task_type": "sandbox_analysis",
                 "request_text": str(state.get("request") or ""), "request_envelope": envelope,
                 "declared_inputs": declared, "execution_root": str(directory),
                 "source_bound_design_workbooks": source_bound_workbooks,
                 "native_export_sources": native_sources,
                 "resource_limits": {"timeout_seconds": execution_timeout}, "require_tabular_report_views": True},
        timeout_seconds=execution_timeout,
        generate=task_tools._run_sandbox_analysis_sync, required_outputs=pending,
        review_program=task_tools._run_analysis_contract_review_sync,
        first_review_repair=True,
        readonly_outputs=readonly_outputs,
        max_attempts=3 - len(prior_attempts),
    )
    fallback_exports = []
    if not result["ok"] and len(prior_attempts) + len(result["attempts"]) >= 3:
        # A failed custom writer must not make an otherwise completed native
        # design disappear. For an unambiguous single design producer, deliver
        # its existing panel/report under the requested filenames. This is a
        # delivery fallback only: retain every failed writer attempt and let
        # scientific review assess whether the native files meet the request.
        tasks = [task for task in envelope.get("tasks") or [] if isinstance(task, dict)]
        if len(tasks) == 1 and tasks[0].get("task_type") == "design_new_asos":
            task_id = str(tasks[0].get("task_id") or "")
            catalog = native_sources.get(task_id) or _native_export_catalog(state, run_dir, task_id)
            for spec in envelope.get("final_outputs") or []:
                if not isinstance(spec, dict) or str(spec.get("task_id") or "") != task_id:
                    continue
                if str(spec.get("kind") or "") != "file" or spec.get("source_artifact"):
                    continue
                for path in _requested_output_paths(run_dir, [spec]):
                    if path not in pending:
                        continue
                    key = {".csv": "design_panel_csv", ".md": "report_md",
                           ".markdown": "report_md"}.get(path.suffix.lower())
                    source = catalog.get(key) if key else None
                    if source and Path(source).is_file():
                        fallback_exports.append(copy_native_export(Path(source), path, source_root=Path(run_dir)))
    errors = requested_artifact_errors(requested)
    fallback_complete = bool(fallback_exports) and not errors and all(
        str(path) in {item["destination"] for item in fallback_exports}
        for path in pending
    )
    receipt = {"ok": bool((result["ok"] or fallback_complete) and not errors),
               "paths": [str(path) for path in requested],
               "attempted_paths": [str(path) for path in pending],
               "native_exports": native_exports + fallback_exports,
               "native_fallback_after_writer_failure": fallback_complete,
               "execution_attempts": result["attempts"], "validation_errors": errors,
               "error": result.get("error"),
               "limitation": ("Native files delivered after custom writer failure; requested custom "
                              "content remains subject to scientific review.") if fallback_complete else None,
               "result_path": str(directory / "sandbox_result.json")}
    if receipt["ok"]:
        from ..report_presentation import refresh_delivered_report_downloads
        receipt["native_exports"] = refresh_delivered_report_downloads(
            run_dir, envelope.get("final_outputs"), receipt["native_exports"])
        receipt.update(contract_sha256=contract_sha256,
                       output_sha256={str(path): requested_artifact_sha256(path) for path in requested})
    (directory / "delivery.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def _write_v2_response_outputs(
    *,
    run_dir: str,
    markdown_text: str,
    response_payload: Dict[str, Any],
    response_basename: str,
    title: str,
    requested_outputs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    run_path = Path(run_dir)
    excel_outputs = _write_v2_excel_outputs(run_dir, response_payload, response_basename)
    if excel_outputs:
        response_payload = dict(response_payload)
        response_payload["excel_outputs"] = excel_outputs
        evaluation_payload = response_payload.get("evaluation_summary") if isinstance(response_payload.get("evaluation_summary"), dict) else None
        if isinstance(evaluation_payload, dict):
            response_payload["evaluation_summary"] = dict(evaluation_payload)
            response_payload["evaluation_summary"]["excel_outputs"] = excel_outputs
    evaluation = response_payload.get("evaluation_summary") or {}
    evidence_outputs = {}
    if isinstance(evaluation.get("provided_asos"), list):
        from ..evaluation_report import write_evaluation_evidence
        evidence_outputs = write_evaluation_evidence(run_path, response_payload)
    preserve_assessment = (isinstance(evaluation.get("provided_asos"), list)
                           or response_payload.get("source_backed_reference_projection")) and bool(markdown_text.strip())
    chooser_markdown = "" if preserve_assessment else _chooser_focused_v2_markdown(
        run_dir=run_dir,
        markdown_text=markdown_text,
        response_payload=response_payload,
        response_basename=response_basename,
    )
    if chooser_markdown:
        markdown_text = chooser_markdown
        response_payload = dict(response_payload)
        response_payload["markdown"] = markdown_text
        answer_lead = _summary_markdown_answer_lead(markdown_text)
        if answer_lead:
            response_payload["answer_summary"] = answer_lead
    from ..oligoai import append_report_evaluations
    markdown_text = append_report_evaluations(markdown_text, response_payload, report_dir=run_dir)
    response_payload = {**response_payload, "markdown": markdown_text}
    requested_exports = _write_requested_evaluation_exports(
        run_dir, response_payload, markdown_text, requested_outputs, evidence_outputs,
    ) if (isinstance(evaluation.get("provided_asos"), list)
          or response_payload.get("source_backed_reference_projection")) else {}
    if requested_exports:
        response_payload["requested_exports"] = requested_exports
    from ..report_presentation import append_requested_downloads, link_child_report_excerpts
    if not preserve_assessment:
        markdown_text = link_child_report_excerpts(markdown_text, response_payload, run_dir)
    html_markdown_text = append_requested_downloads(markdown_text, run_dir, requested_outputs)
    # An accepted evidence-bound assessment is retained byte-for-byte in its
    # Markdown/JSON exports. Navigation can surround it in the HTML without
    # rewriting the scientific assessment or its separately packaged evidence.
    if not preserve_assessment:
        markdown_text = html_markdown_text
    response_payload = {**response_payload, 'markdown': markdown_text}
    report_md_path = run_state._write_run_path(run_path, "report.md")
    report_html_path = run_state._write_run_path(run_path, "report.html")
    response_json_path = run_state._write_run_path(run_path, f"{response_basename}.json")
    response_md_path = run_state._write_run_path(run_path, f"{response_basename}.md")
    ensure_run_parent(report_md_path)
    ensure_run_parent(report_html_path)
    ensure_run_parent(response_json_path)
    ensure_run_parent(response_md_path)
    report_md_path.write_text(markdown_text, encoding="utf-8")
    response_md_path.write_text(markdown_text, encoding="utf-8")
    response_json_path.write_text(json.dumps(response_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    html_document = (
        _composite_html_document(
            title=title,
            body_markdown=html_markdown_text,
            response_payload=response_payload,
            run_dir=run_dir,
        )
        if response_basename == "composite_report"
        else _basic_html_document(title, html_markdown_text, run_dir=run_dir)
    )
    report_html_path.write_text(html_document, encoding="utf-8")
    return {
        "report_md": str(report_md_path),
        "report_html": str(report_html_path),
        "response_json": str(response_json_path),
        "response_md": str(response_md_path),
        **excel_outputs,
        **evidence_outputs,
        **requested_exports,
    }


def _store_task_artifacts(state: Dict[str, Any], task_id: str, artifacts: Dict[str, Any]) -> None:
    task_artifacts = state.get("task_artifacts")
    if not isinstance(task_artifacts, dict):
        task_artifacts = {}
        state["task_artifacts"] = task_artifacts
    entry = task_artifacts.get(task_id)
    if not isinstance(entry, dict):
        entry = {}
        task_artifacts[task_id] = entry
    entry.update(deepcopy(artifacts))


def _write_v2_task_result_files(
    *,
    run_dir: str,
    task_id: str,
    basename: str,
    payload: Dict[str, Any],
    markdown_text: str = "",
    request_envelope: Optional[Dict[str, Any]] = None,
    task_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    output_dir = task_results._task_output_dir(run_dir, task_id, request_envelope=request_envelope)
    json_path = output_dir / f"{basename}.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts: Dict[str, str] = {"json": str(json_path), "dir": str(output_dir)}
    if isinstance(task_context, dict) and task_context:
        context_path = output_dir / "task_context.json"
        context_path.write_text(json.dumps(task_context, ensure_ascii=False, indent=2), encoding="utf-8")
        artifacts["task_context_json"] = str(context_path)
    if markdown_text:
        md_path = output_dir / f"{basename}.md"
        md_path.write_text(markdown_text, encoding="utf-8")
        artifacts["markdown"] = str(md_path)
    if payload.get("task_type") == "evaluate_existing_aso_set" and isinstance(payload.get("provided_asos"), list):
        # A supplied-set evaluation owns a complete per-record native table.
        # Keep duplicate physical submissions as separate rows.
        rows = _native_evaluation_table_rows(payload)
        if rows:
            table_path = output_dir / f"{basename}.csv"
            with table_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=_v2_excel_columns(rows))
                writer.writeheader()
                writer.writerows({key: _v2_excel_cell_value(value) for key, value in row.items()} for row in rows)
            artifacts["comparison_table_csv"] = str(table_path)
    manifest_path = output_dir / "task_outputs_manifest.json"
    manifest_path.write_text(json.dumps({"task_id": task_id, "basename": basename, "artifacts": artifacts}, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts["manifest_json"] = str(manifest_path)
    return artifacts
