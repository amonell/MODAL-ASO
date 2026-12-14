"""Write saved result tables to workbooks and prepare rows for table downloads."""

from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .input_rows import assessment_row_lookup
from .report_rows import _summary_rel_path, _summary_text
from .run_layout import canonical_run_path as _write_run_path, glob_run_paths as _glob_run_paths
from .sequence_orientation import interpret_orientation as _provided_aso_orientation_interpretation


_V2_EXCEL_SHEETS: List[Tuple[str, List[str]]] = [
    (
        "Chooser",
        [
            "selection_rank",
            "name",
            "aso_id",
            "Sequence",
            "sequence",
            "provided_input_sequence",
            "comparison_sequence",
            "Synthesis",
            "synthesis",
            "chemistry",
            "GC",
            "gc_fraction",
            "isoform_uniqueness_class",
            "isoform_uniqueness_score",
            "Off_target_exact_count",
            "off_target_exact_count",
            "off_target_gene_count",
            "splice_eval_status",
            "splice_eval_backend", "splice_eval_model", "perturbation_model",
            "splice_reference_transcript", "splice_reference_scope", "supplied_variant_overlap", "population_variant_screen",
            "cryptic_splice_evidence",
            "splice_eval_skip_reason",
            "delta_inclusion_deletion",
            "delta_inclusion_replacement",
        ],
    ),
    (
        "Mapping",
        [
            "selection_rank",
            "name",
            "aso_id",
            "Sequence",
            "sequence",
            "mapping_status",
            "mapping_scope",
            "transcript_id",
            "isoform_label",
            "cdna_start",
            "cdna_end",
            "locus_relative_start",
            "locus_relative_end",
            "genomic_span",
            "genomic_segments",
            "nearest_splice_site_label",
            "nearest_splice_site_distance_bp",
        ],
    ),
    (
        "OffTargets",
        [
            "selection_rank",
            "name",
            "aso_id",
            "Sequence",
            "sequence",
            "Off_target_exact_count",
            "off_target_exact_count",
            "Off_target_1mm_count",
            "Off_target_2mm_count",
            "Off_target_3mm_count",
            "Off_target_total_upto_mismatch_count",
            "off_target_total_upto_mismatch_count",
            "Off_target_weighted_risk_score",
            "off_target_gene_count",
            "off_target_transcript_count",
            "Off_target_genes",
            "off_target_genes",
            "Off_target_gene_ids",
            "off_target_gene_ids",
            "Off_target_genes_by_mismatch",
            "Off_target_gene_ids_by_mismatch",
        ],
    ),
    (
        "Splice",
        [
            "selection_rank",
            "name",
            "aso_id",
            "Sequence",
            "sequence",
            "provided_input_sequence",
            "splice_eval_status",
            "splice_eval_backend", "splice_eval_model", "perturbation_model",
            "splice_reference_transcript", "splice_reference_scope", "supplied_variant_overlap", "population_variant_screen",
            "splice_eval_skip_reason",
            "nearest_splice_site_distance_bp",
            "nearest_splice_site_kind",
            "nearest_splice_site_position",
            "nearest_splice_site_label",
            "nearest_splice_site_exon_index",
            "delta_inclusion_deletion",
            "delta_inclusion_replacement",
            "delta_names",
            "delta_deletion",
            "delta_replacement",
            "shared_context_label",
            "shared_context_delta",
            "shared_context_abs_delta",
            "shared_context_site_kind",
            "shared_context_covers_all",
            "nmd_prediction",
            "nmd_status",
            "ptc_prediction",
            "premature_stop_codon_prediction",
        ],
    ),
]

_V2_EXCEL_FLATTEN_DICT_FIELDS = {
    "splice_eval_summary",
    "splice_prediction",
    "splice_predictions",
    "splicing_prediction",
    "splicing_predictions",
    "nmd_prediction",
    "nmd_predictions",
    "nmd_summary",
    "ptc_prediction",
    "ptc_predictions",
    "premature_stop_codon_prediction",
    "premature_stop_codon_predictions",
    "coding_consequence",
    "coding_consequence_prediction",
    "transcript_consequence",
    "transcript_consequence_prediction",
}

_V2_EXCEL_IDENTITY_COLUMNS = {
    "selection_rank",
    "name",
    "aso_id",
    "id",
    "sequence",
    "provided_input_sequence",
}


def _v2_excel_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower()).strip("_")


def _v2_excel_should_flatten_dict(key: str, value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    normalized = _v2_excel_key(key)
    if normalized in _V2_EXCEL_FLATTEN_DICT_FIELDS:
        return True
    signal_terms = ("splice", "splicing", "nmd", "ptc", "premature_stop", "prediction", "consequence")
    return any(term in normalized for term in signal_terms)


def _v2_excel_has_splice_delta(row: Dict[str, Any]) -> bool:
    from .splice_coverage import recorded_delta
    return recorded_delta(row)


def _v2_excel_expand_row(row: Dict[str, Any]) -> Dict[str, Any]:
    expanded = dict(row)
    for key, value in row.items():
        if not _v2_excel_should_flatten_dict(key, value):
            continue
        for nested_key, nested_value in value.items():
            if nested_key not in expanded:
                expanded[nested_key] = nested_value
                continue
            prefixed_key = f"{key}_{nested_key}"
            if prefixed_key not in expanded:
                expanded[prefixed_key] = nested_value
    if not expanded.get("splice_eval_status") and _v2_excel_has_splice_delta(expanded):
        expanded["splice_eval_status"] = "scored"
    if not expanded.get("splice_eval_status"):
        stage_results = row.get("stage_results") if isinstance(row.get("stage_results"), dict) else {}
        splice_stage = stage_results.get("splice_eval") if isinstance(stage_results.get("splice_eval"), dict) else {}
        stage_status = str(splice_stage.get("status") or "").strip()
        if stage_status:
            expanded["splice_eval_status"] = stage_status
        stage_reason = str(splice_stage.get("reason_code") or splice_stage.get("details") or "").strip()
        if stage_reason and not expanded.get("splice_eval_skip_reason"):
            expanded["splice_eval_skip_reason"] = stage_reason
    return expanded


def _v2_excel_columns(rows: List[Dict[str, Any]]) -> List[str]:
    columns: List[str] = []
    seen: Set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                columns.append(key)
    return columns


def _v2_excel_cell_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    try:
        return json.dumps(value, ensure_ascii=True)
    except Exception:
        return str(value)


def _v2_excel_sheet_has_non_identity_columns(columns: List[str]) -> bool:
    for col in columns:
        normalized = _v2_excel_key(col)
        if normalized not in _V2_EXCEL_IDENTITY_COLUMNS:
            return True
    return False


def _write_v2_rows_excel(
    rows: List[Dict[str, Any]],
    output_path: Path,
    *,
    sheet_groups: Optional[List[Tuple[str, List[str]]]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    if not rows:
        return None, "excel_no_rows"
    try:
        import openpyxl
    except Exception as exc:
        return None, f"excel_dependency_missing: {exc}"

    excel_rows = [_v2_excel_expand_row(row) for row in rows]
    columns = _v2_excel_columns(excel_rows)
    if not columns:
        return None, "excel_no_columns"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    norm_map = {_v2_excel_key(col): col for col in columns}
    from .excel_values import LosslessExcelValues
    long_values = LosslessExcelValues(workbook, columns, ['All', *(name for name, _ in (sheet_groups or []))])

    def _write_sheet(sheet_name: str, sheet_columns: List[str]) -> None:
        if not sheet_columns:
            return
        worksheet = workbook.create_sheet(title=(sheet_name or "Sheet")[:31])
        worksheet.append(sheet_columns)
        for row_index, row in enumerate(excel_rows):
            long_values.append(worksheet, row_index, sheet_columns,
                               [_v2_excel_cell_value(row.get(col, "")) for col in sheet_columns])
        worksheet.freeze_panes = "A2"

    _write_sheet("All", columns)
    for sheet_name, requested_columns in sheet_groups or []:
        resolved: List[str] = []
        for col in requested_columns:
            actual = norm_map.get(_v2_excel_key(col))
            if actual and actual not in resolved:
                resolved.append(actual)
        if sheet_name == "Splice" and not _v2_excel_sheet_has_non_identity_columns(resolved):
            continue
        if resolved:
            _write_sheet(sheet_name, resolved)
    long_values.finish()
    try:
        workbook.save(output_path)
    except Exception as exc:
        return None, f"excel_write_failed: {exc}"
    return str(output_path), None


def _load_v2_rows_json(path: Path) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], "json_not_found"
    except json.JSONDecodeError as exc:
        return [], f"json_invalid: {exc}"
    except Exception as exc:
        return [], f"json_read_failed: {exc}"
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if isinstance(payload, list):
        rows = payload
    if not isinstance(rows, list):
        return [], "json_rows_missing"
    dict_rows = [row for row in rows if isinstance(row, dict)]
    return dict_rows, None if dict_rows else "json_rows_empty"


def _write_v2_table_excel_from_json(path_value: Any) -> Tuple[Optional[str], Optional[str]]:
    path_text = _summary_text(path_value)
    if not path_text:
        return None, "json_path_missing"
    path = Path(path_text).expanduser()
    rows, error = _load_v2_rows_json(path)
    if error:
        return None, error
    return _write_v2_rows_excel(rows, path.with_suffix(".xlsx"), sheet_groups=_V2_EXCEL_SHEETS)


def _write_v2_excel_outputs(run_dir: str, response_payload: Dict[str, Any], response_basename: str) -> Dict[str, str]:
    run_path = Path(run_dir)
    outputs: Dict[str, str] = {}
    evaluation = response_payload.get("evaluation_summary") if isinstance(response_payload.get("evaluation_summary"), dict) else {}
    if isinstance(evaluation.get("provided_asos"), list):
        provided_rows = [row for row in evaluation.get("provided_asos") if isinstance(row, dict)]
        xlsx_path, error = _write_v2_rows_excel(
            provided_rows,
            _write_run_path(run_path, f"{response_basename}.xlsx"),
            sheet_groups=_V2_EXCEL_SHEETS,
        )
        if xlsx_path:
            outputs[f"{response_basename}_xlsx"] = xlsx_path
        elif error:
            outputs[f"{response_basename}_xlsx_error"] = error
        scoring = evaluation.get("provided_aso_scoring") if isinstance(evaluation.get("provided_aso_scoring"), dict) else {}
        path_candidates: List[Any] = [
            scoring.get("scored_tiles_path"),
            scoring.get("tiles_json_path"),
        ]
        path_candidates.extend(str(path) for path in sorted(_glob_run_paths(run_path, "v2_tasks/*/scored_tiles.json")))
        path_candidates.extend(str(path) for path in sorted(_glob_run_paths(run_path, "v2_tasks/*/scored_tiles.constraint_filtered.json")))
        seen_paths: Set[str] = set()
        for path_value in path_candidates:
            path_text = _summary_text(path_value)
            if not path_text or path_text in seen_paths:
                continue
            seen_paths.add(path_text)
            xlsx_path, error = _write_v2_table_excel_from_json(path_text)
            key = "xlsx_" + _v2_excel_key(_summary_rel_path(path_text, run_dir))
            if xlsx_path:
                outputs[key] = xlsx_path
            elif error:
                outputs[f"{key}_error"] = error
    return outputs


def _provided_aso_export_rows(response_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Retain every molecule and all measured data alongside attributed assessments."""
    if response_payload.get("source_backed_reference_projection"):
        return deepcopy(response_payload.get("reference_projection_rows") or [])
    evaluation = response_payload.get("evaluation_summary") or {}
    context = evaluation.get("context_summary") or {}
    assessments = response_payload.get("evaluation_assessments") or []
    source_rows = [row for row in evaluation.get("provided_asos") or [] if isinstance(row, dict)]
    resolve = assessment_row_lookup(source_rows)
    by_row: Dict[int, List[Dict[str, Any]]] = {}
    for assessment in assessments if isinstance(assessments, list) else []:
        row = resolve(assessment)
        if row is not None:
            by_row.setdefault(id(row), []).append(assessment)
    rows = []
    for row in source_rows:
        if not isinstance(row, dict):
            continue
        exported = _v2_excel_expand_row(deepcopy(row))
        metadata = row.get("input_metadata") if isinstance(row.get("input_metadata"), dict) else {}
        if metadata.get("set_id") is not None:
            exported.setdefault("set_id", metadata["set_id"])
        for key, value in context.items():
            exported.setdefault("context_" + key, value)
        matching = by_row.get(id(row), [])
        # Never let generated assessment fields replace a sequence or measurement.
        exported["model_assessment_status"] = "provided" if len(matching) == 1 else "missing_or_ambiguous"
        if len(matching) == 1:
            exported["model_assessment"] = matching[0]
        rows.append(exported)
    return rows


def _native_evaluation_table_rows(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Bounded, one-row-per-physical-molecule view of recorded evaluation facts."""
    result = []
    for row in payload.get("provided_asos") or []:
        if not isinstance(row, dict):
            continue
        sequence = str(row.get("sequence") or "").upper()
        exact = [hit for hit in row.get("mapping_hits") or [] if isinstance(hit, dict)
                 and hit.get("match_orientation") == "reverse_complement"]
        same_strand = [hit for hit in row.get("mapping_hits") or [] if isinstance(hit, dict)
                       and hit.get("match_orientation") == "input_sequence"]
        near = [hit for hit in row.get("near_match_candidates") or [] if isinstance(hit, dict)
                and type(hit.get("mismatch_count")) is int]
        metadata = row.get("input_metadata") if isinstance(row.get("input_metadata"), dict) else {}
        orientation = _provided_aso_orientation_interpretation(row)
        target_site_input = orientation.get("provided_sequence_role") == "target_site_sequence"
        physical_orientation = "input_sequence" if target_site_input else "reverse_complement"
        physical_exact = same_strand if target_site_input else exact
        alternative_exact = exact if target_site_input else same_strand
        physical_near = sorted(
            (hit for hit in near if hit.get("match_orientation") == physical_orientation),
            key=lambda hit: hit["mismatch_count"],
        )
        site = physical_exact[0] if physical_exact else physical_near[0] if physical_near else {}
        identity = site.get("reference_identity") if isinstance(site.get("reference_identity"), dict) else {}
        alternative_sequence = sequence if target_site_input else row.get("reverse_complement_sequence")
        result.append({
            "set_id": metadata.get("set_id"),
            "aso_id": row.get("aso_id") or row.get("name"),
            "input_row_id": row.get("input_row_id"),
            "source_row": row.get("source_row"),
            "sequence": sequence,
            "evaluated_molecule_5to3": orientation.get("evaluated_molecule_sequence"),
            "chemistry": row.get("chemistry"),
            "length": row.get("length") if row.get("length") is not None else len(sequence),
            "gc_fraction": row.get("gc_fraction"),
            "maximum_homopolymer_run_nt": row.get("maximum_homopolymer_run_nt"),
            "declared_sequence_role": orientation.get("provided_sequence_role"),
            "physical_exact_antisense_hit_count": len(physical_exact),
            "physical_best_antisense_mismatch_count": 0 if physical_exact else physical_near[0]["mismatch_count"] if physical_near else None,
            "exact_same_strand_hit_count": len(same_strand),
            "opposite_orientation_alternative_5to3": alternative_sequence,
            "opposite_orientation_alternative_exact_antisense_hit_count": len(alternative_exact),
            "reverse_complement_alternative_5to3": row.get("reverse_complement_sequence") if not target_site_input else None,
            "reverse_complement_alternative_exact_antisense_hit_count": len(same_strand) if not target_site_input else None,
            "hit_count_unit": "recorded_transcript_hits",
            "mapping_transcript_id": identity.get("transcript_id") or site.get("transcript_id"),
            "mapping_scope": site.get("mapping_scope"),
            "mature_cdna_start_1based": site.get("cdna_start"),
            "mature_cdna_end_1based": site.get("cdna_end"),
            "genomic_segments_1based_inclusive": json.dumps(site.get("genomic_segments") or [], sort_keys=True),
            "target_genomic_strand": site.get("strand") or row.get("strand"),
            "off_target_observed_gene_count": row.get("off_target_observed_gene_count"),
            "off_target_count_status": row.get("off_target_count_status"),
            "selection_rank": row.get("selection_rank"),
        })
    return result
