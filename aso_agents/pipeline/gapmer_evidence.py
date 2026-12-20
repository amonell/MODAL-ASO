"""Reconcile species, cohort and selection evidence for gapmer jobs."""

import json
import math
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    comparisons as set_comparison, expression as expression_worker, jobs as design_jobs,
    orthologs as ortholog_selection, recommendations as panel_review, references as reference_checks,
    runtime as runtime_services, scoring as scoring_tools, screening as screening_inputs,
    tiling as tiling_tools,
)
from .runtime import _coerce_positive_int
from aso_agents.report_rows import _optional_int
from aso_agents.species_config import normalize_species
from aso_agents.tile_table import write_tile_table


def _resolve_gapmer_atomic_context(
    *,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    runtime: Any,
) -> Dict[str, Any]:
    ensure_isoforms = getattr(runtime, "_ensure_isoform_transcripts_for_knockdown", None)
    if callable(ensure_isoforms):
        try:
            ensure_isoforms(structured_goal)
        except Exception as exc:
            return {"error": f"ensure_isoforms_failed: {exc}"}
    isoform_transcripts = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    if not isoform_transcripts:
        return {"error": "isoform_transcripts_missing"}

    all_transcripts_full = structured_goal.get("all_transcripts_full")
    if not isinstance(all_transcripts_full, dict) or not all_transcripts_full:
        loader = getattr(runtime, "_load_all_transcripts_for_gene", None)
        if callable(loader):
            try:
                loaded = loader(structured_goal)
            except Exception as exc:
                return {"error": f"load_all_transcripts_failed: {exc}"}
            if isinstance(loaded, dict) and loaded:
                all_transcripts_full = loaded
                structured_goal["all_transcripts_full"] = loaded
                final_payload["all_transcripts_full"] = list(loaded.keys())
        if not isinstance(all_transcripts_full, dict):
            all_transcripts_full = {}

    transcript_id = str(final_payload.get("gapmer_primary_transcript_id") or "").strip()
    iso_label_primary = str(final_payload.get("gapmer_primary_iso_label") or "").strip()
    selector = getattr(runtime, "_select_primary_transcript", None)
    if callable(selector):
        try:
            selected_tx, selected_label = selector(structured_goal, all_transcripts_full)
        except Exception as exc:
            return {"error": f"select_primary_transcript_failed: {exc}"}
        if selected_tx:
            transcript_id = str(selected_tx)
        if selected_label:
            iso_label_primary = str(selected_label)
    if not iso_label_primary or iso_label_primary not in isoform_transcripts:
        if transcript_id and transcript_id in isoform_transcripts:
            iso_label_primary = transcript_id
        else:
            iso_label_primary = next(iter(isoform_transcripts.keys()), "")
    if not transcript_id:
        entry = isoform_transcripts.get(iso_label_primary) if iso_label_primary else None
        if isinstance(entry, dict):
            transcript_id = str(entry.get("transcript_id") or entry.get("id") or "").strip()
    if not iso_label_primary:
        return {"error": "primary_isoform_missing"}

    return {
        "isoform_transcripts": isoform_transcripts,
        "all_transcripts_full": all_transcripts_full if isinstance(all_transcripts_full, dict) else {},
        "transcript_id": transcript_id or None,
        "iso_label_primary": iso_label_primary,
    }


_SPECIES_OFFTARGET_FIELDS: Tuple[str, ...] = (
    "Off_target_transcript_ids",
    "Off_target_gene_ids",
    "Off_target_genes",
    "off_target_transcript_count",
    "off_target_gene_count",
    "Times_mapped_off_target_genes",
    "off_target_mapping_capped",
    "off_target_mapping_count_lower_bound",
    "off_target_unclassified_alignments",
    "off_target_count_status",
    "off_target_search_status",
    "off_target_reference_coverage",
    "off_target_incomplete_reasons",
    "off_target_observed_gene_count",
    "off_target_observed_gene_ids_by_mismatch",
    "off_target_observed_genes_by_mismatch",
    "off_target_exact_count_unit",
    "off_target_count_scope",
    "off_target_query_sequence",
    "off_target_query_role",
    "Off_target_exact_count",
    "Off_target_total_upto_mismatch_count",
    "Off_target_mismatch_budget",
    "Off_target_weighted_risk_score",
    "Off_target_0mm_gene_ids",
    "Off_target_0mm_genes",
    "Off_target_1mm_count",
    "Off_target_2mm_count",
    "Off_target_3mm_count",
    "Off_target_1mm_gene_ids",
    "Off_target_2mm_gene_ids",
    "Off_target_3mm_gene_ids",
    "Off_target_1mm_genes",
    "Off_target_2mm_genes",
    "Off_target_3mm_genes",
    "Off_target_gene_ids_by_mismatch",
    "Off_target_genes_by_mismatch",
)
_SPECIES_EXPRESSION_FIELDS: Tuple[str, ...] = (
    "Off_target_expression_sum",
    "Off_target_expression_sum_0mm",
    "Off_target_expression_sum_1mm",
    "Off_target_expression_sum_2mm",
    "Off_target_expression_sum_3mm",
    "Off_target_expression_ratio",
    "Off_target_expression_weighted_risk",
    "Off_target_expression_tissue",
    "Target_gene_expression",
    "Off_target_expression_details",
    "off_target_expression_details",
)


def _finite_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except Exception:
        return None
    return parsed if math.isfinite(parsed) else None


def _species_expression_risk(
    expression_values: Dict[str, Any],
    off_target_gene_count: Optional[int],
) -> Dict[str, Any]:
    metric_fields = (
        ("mismatch_weighted_expression", "Off_target_expression_weighted_risk"),
        ("off_target_to_target_ratio", "Off_target_expression_ratio"),
        ("absolute_off_target_expression", "Off_target_expression_sum"),
    )
    risk_value: Optional[float] = None
    risk_metric = "none"
    for metric, field in metric_fields:
        candidate = _finite_float(expression_values.get(field))
        if candidate is not None:
            risk_value = candidate
            risk_metric = metric
            break

    missing_genes: Set[str] = set()
    for detail_field in ("Off_target_expression_details", "off_target_expression_details"):
        details = expression_values.get(detail_field)
        if not isinstance(details, list):
            continue
        for detail in details:
            if not isinstance(detail, dict):
                continue
            missing_genes.update(
                str(item).strip()
                for item in (detail.get("missing_genes") or [])
                if str(item).strip()
            )
    incomplete = bool(missing_genes or off_target_gene_count is None or (off_target_gene_count > 0 and risk_value is None))
    if off_target_gene_count is None:
        risk_value = None
        risk_metric = "unavailable_gene_screen"
    if off_target_gene_count == 0 and risk_value is None:
        risk_value = 0.0
    return {
        "value": risk_value,
        "metric": risk_metric,
        "incomplete": incomplete,
        "missing_genes": sorted(missing_genes),
    }


def _apply_gapmer_species_risk_summary(
    row: Dict[str, Any],
    off_target_by_species: Dict[str, Dict[str, Any]],
    expression_rows_by_species: Dict[str, Dict[str, Any]],
    primary_species: str,
) -> None:
    statuses = row.get("off_target_screening_status_by_species")
    statuses = statuses if isinstance(statuses, dict) else {}
    species_keys = (set(off_target_by_species) | set(expression_rows_by_species)
                    | set(statuses) | {primary_species})
    # Project only the current primary-species evidence. Missing fields must
    # not retain measurements from a prior search or another primary species.
    for field in _SPECIES_OFFTARGET_FIELDS + _SPECIES_EXPRESSION_FIELDS:
        row.pop(field, None)
    gene_counts: List[Optional[int]] = []
    risk_values: List[float] = []
    risk_by_species: Dict[str, Dict[str, Any]] = {}
    for species_key in sorted(species_keys):
        if statuses.get(species_key) == "not_applicable_no_ortholog":
            continue
        off_target_values = off_target_by_species.get(species_key) or {}
        expression_values = expression_rows_by_species.get(species_key) or {}
        gene_count = _optional_int(off_target_values.get("off_target_gene_count"))
        if off_target_values.get("off_target_mapping_capped") or off_target_values.get("off_target_count_status") in {"incomplete", "unavailable"}:
            gene_count = None
        gene_counts.append(gene_count)
        risk = _species_expression_risk(expression_values, gene_count)
        risk_by_species[species_key] = risk
        if isinstance(risk.get("value"), (int, float)):
            risk_values.append(float(risk["value"]))
        if species_key == primary_species:
            for field, value in {**off_target_values, **expression_values}.items():
                row[field] = deepcopy(value)

    row["off_target_by_species"] = off_target_by_species
    row["off_target_expression_by_species"] = expression_rows_by_species
    row["off_target_expression_risk_by_species"] = risk_by_species
    row["worst_species_off_target_gene_count"] = max(gene_counts) if gene_counts and all(value is not None for value in gene_counts) else None
    row["worst_species_off_target_expression_incomplete"] = any(
        bool(item.get("incomplete")) for item in risk_by_species.values()
    )
    row["worst_species_off_target_expression_risk"] = max(risk_values) if risk_values and not row["worst_species_off_target_expression_incomplete"] else None


def _refresh_gapmer_species_risk_file(tiles_json_path: str, primary_species: str) -> Dict[str, Any]:
    path = Path(tiles_json_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"species_risk_input_invalid:{exc}", "path": str(path)}
    rows = payload.get("rows") if isinstance(payload, dict) else []
    if not isinstance(rows, list):
        return {"error": "species_risk_rows_invalid", "path": str(path)}
    for row in rows:
        if not isinstance(row, dict):
            continue
        off_target_by_species = (
            row.get("off_target_by_species") if isinstance(row.get("off_target_by_species"), dict) else {}
        )
        expression_by_species = (
            row.get("off_target_expression_by_species")
            if isinstance(row.get("off_target_expression_by_species"), dict)
            else {}
        )
        _apply_gapmer_species_risk_summary(
            row,
            off_target_by_species,
            expression_by_species,
            normalize_species(primary_species),
        )
    schema = payload.get("schema") if isinstance(payload.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns["off_target_expression_risk_by_species"] = "object"
    columns["worst_species_off_target_expression_risk"] = "number"
    columns["worst_species_off_target_expression_incomplete"] = "boolean"
    schema["columns"] = columns
    payload["schema"] = schema
    payload["rows"] = rows
    write_tile_table(path, payload)
    return {"status": "complete", "row_count": len(rows), "path": str(path)}


def _candidate_sequence(row: Dict[str, Any]) -> str:
    return str(
        row.get("Sequence")
        or row.get("sequence")
        or row.get("Seq")
        or row.get("seq")
        or ""
    ).strip().upper()


def _prefilter_required_cross_species_rows(initial_tiles_path: str) -> Dict[str, Any]:
    """Restrict expensive scoring to candidates that passed required species matching."""
    input_path = Path(initial_tiles_path)
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"cross_species_prefilter_input_invalid:{exc}"}
    rows = payload.get("rows") if isinstance(payload, dict) else []
    if not isinstance(rows, list):
        return {"error": "cross_species_prefilter_rows_invalid"}

    checked_rows = [
        (row, ortholog_selection._row_cross_species_pass(row))
        for row in rows
        if isinstance(row, dict)
    ]
    unchecked_rows = [row for row, passed in checked_rows if passed is None]
    if unchecked_rows:
        return {
            "error": "cross_species_evidence_incomplete",
            "total_count": len(checked_rows),
            "unchecked_count": len(unchecked_rows),
        }

    passing_rows = [row for row, passed in checked_rows if passed is True]
    excluded_rows = [row for row, passed in checked_rows if passed is False]
    eligible_path = input_path.with_name(f"{input_path.stem}.cross_species_eligible{input_path.suffix or '.json'}")
    excluded_path = input_path.with_name(f"{input_path.stem}.cross_species_excluded{input_path.suffix or '.json'}")
    # The writer does not mutate the metadata. Avoid copying the entire input
    # table twice immediately before replacing its rows.
    eligible_payload = {**payload, "rows": passing_rows}
    excluded_payload = {**payload, "rows": excluded_rows}
    write_tile_table(eligible_path, eligible_payload)
    write_tile_table(excluded_path, excluded_payload)
    return {
        "applied": True,
        "input_path": str(input_path),
        "eligible_path": str(eligible_path),
        "excluded_path": str(excluded_path),
        "total_count": len(checked_rows),
        "checked_count": len(checked_rows),
        "passing_count": len(passing_rows),
        "failed_count": len(excluded_rows),
        "unchecked_count": 0,
    }


def _annotate_gapmer_offtargets_by_species(
    *,
    initial_tiles_path: str,
    structured_goal: Dict[str, Any],
    parameter_constraints: Optional[Dict[str, Any]],
    annotate_offtargets: Any,
) -> Dict[str, Any]:
    """Run off-target mapping and context expression independently per species."""
    if not callable(annotate_offtargets):
        return {"error": "off_target_mapping_helper_missing", "status_by_species": {}}
    input_path = Path(initial_tiles_path)
    try:
        base_payload = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"off_target_input_invalid:{exc}", "status_by_species": {}}
    base_rows = base_payload.get("rows") if isinstance(base_payload, dict) else []
    if not isinstance(base_rows, list):
        return {"error": "off_target_input_rows_invalid", "status_by_species": {}}

    requested_species = panel_review._requested_species_from_contexts(None, structured_goal)
    if not requested_species:
        requested_species = [normalize_species(structured_goal.get("species"))]
    requested_species = list(dict.fromkeys(requested_species +
        [normalize_species(key) for key in structured_goal.get("off_target_species") or []]))
    targets = (
        structured_goal.get("cross_species_targets")
        if isinstance(structured_goal.get("cross_species_targets"), dict)
        else {}
    )
    raw_primary_species = structured_goal.get("species")
    if isinstance(raw_primary_species, list):
        raw_primary_species = next((item for item in raw_primary_species if item not in (None, "")), None)
    primary_species = normalize_species(raw_primary_species)
    mapping_by_species: Dict[str, Any] = {}
    search_provenance_by_species: Dict[str, Any] = {}
    expression_by_species: Dict[str, Any] = {}
    status_by_species: Dict[str, str] = {}
    row_data_by_species: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for species_key in requested_species:
        target = targets.get(species_key) if isinstance(targets.get(species_key), dict) else {}
        target_status = str(target.get("status") or "resolved").strip().lower()
        if target_status == "no_ortholog":
            status_by_species[species_key] = "not_applicable_no_ortholog"
            mapping_by_species[species_key] = {"status": "not_applicable_no_ortholog"}
            expression_by_species[species_key] = {"status": "not_applicable_no_ortholog"}
            continue
        if target_status != "resolved":
            status_by_species[species_key] = "unavailable"
            error = str(target.get("error") or "target_resolution_unavailable")
            mapping_by_species[species_key] = {"status": "unavailable", "error": error}
            expression_by_species[species_key] = {"status": "unavailable", "error": error}
            continue

        species_payload = deepcopy(base_payload)
        species_rows = species_payload.get("rows") if isinstance(species_payload.get("rows"), list) else []
        for row in species_rows:
            if not isinstance(row, dict):
                continue
            for field in _SPECIES_OFFTARGET_FIELDS + _SPECIES_EXPRESSION_FIELDS:
                row.pop(field, None)
        species_path = input_path.with_name(f"{input_path.stem}.{species_key}.offtargets.json")
        write_tile_table(species_path, species_payload)
        species_goal = deepcopy(structured_goal)
        species_goal["species"] = species_key
        species_goal["gene_id"] = target.get("gene_id") or structured_goal.get("gene_id")
        species_goal["gene_symbol"] = target.get("gene_symbol") or structured_goal.get("gene_symbol")

        mapping = annotate_offtargets(str(species_path), species_goal, parameter_constraints)
        mapping_by_species[species_key] = mapping if isinstance(mapping, dict) else {"error": "invalid_mapping_result"}
        if not isinstance(mapping, dict) or mapping.get("error"):
            status_by_species[species_key] = "mapping_failed"
            expression_by_species[species_key] = {"status": "not_run"}
            continue
        search_provenance_by_species[species_key] = deepcopy(mapping.get("search_provenance") or {})
        count_scope = runtime_services.exact_gene_count_scope(
            runtime_services.get_species_config(species_key), species_goal.get("gene_id"), mapping)
        count_annotation = screening_inputs._enrich_exact_off_target_bins_for_tiles(
            str(species_path), count_scope)
        if count_annotation.get("error"):
            status_by_species[species_key] = "mapping_failed"
            expression_by_species[species_key] = {"status": "not_run", "error": count_annotation["error"]}
            continue
        expression = expression_worker._run_offtarget_expression_with_timeout(
            initial_filter_json_path=str(species_path),
            structured_goal=species_goal,
        )
        expression_by_species[species_key] = expression
        if (mapping.get("junction_mapping") or {}).get("error"):
            status_by_species[species_key] = "partial_junction_unavailable"
        else:
            status_by_species[species_key] = (
                "complete" if isinstance(expression, dict) and not expression.get("error") else "expression_failed"
            )
        try:
            species_output = json.loads(species_path.read_text(encoding="utf-8"))
        except Exception:
            species_output = {}
        output_rows = species_output.get("rows") if isinstance(species_output, dict) else []
        if status_by_species[species_key] == "partial_junction_unavailable":
            for species_row in output_rows or []:
                if isinstance(species_row, dict):
                    species_row["off_target_count_status"] = "incomplete"
        row_data_by_species[species_key] = {
            _candidate_sequence(row): row
            for row in output_rows or []
            if isinstance(row, dict) and _candidate_sequence(row)
        }

    for row in base_rows:
        if not isinstance(row, dict):
            continue
        sequence = _candidate_sequence(row)
        off_target_by_species: Dict[str, Dict[str, Any]] = {}
        expression_rows_by_species: Dict[str, Dict[str, Any]] = {}
        for species_key, sequence_rows in row_data_by_species.items():
            species_row = sequence_rows.get(sequence) or {}
            off_target_values = {
                field: deepcopy(species_row.get(field))
                for field in _SPECIES_OFFTARGET_FIELDS
                if field in species_row
            }
            expression_values = {
                field: deepcopy(species_row.get(field))
                for field in _SPECIES_EXPRESSION_FIELDS
                if field in species_row
            }
            off_target_by_species[species_key] = off_target_values
            expression_rows_by_species[species_key] = expression_values
        row["off_target_screening_status_by_species"] = deepcopy(status_by_species)
        row["off_target_search_provenance_by_species"] = deepcopy(search_provenance_by_species)
        for species_key, values in off_target_by_species.items():
            if values.get("off_target_count_status") in {"incomplete", "unavailable"}:
                row["off_target_screening_status_by_species"][species_key] = values["off_target_count_status"]
        _apply_gapmer_species_risk_summary(
            row,
            off_target_by_species,
            expression_rows_by_species,
            primary_species,
        )

    schema = base_payload.get("schema") if isinstance(base_payload.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns["off_target_by_species"] = "object"
    columns["off_target_search_provenance_by_species"] = "object"
    columns["off_target_expression_by_species"] = "object"
    columns["off_target_expression_risk_by_species"] = "object"
    columns["worst_species_off_target_gene_count"] = "number"
    columns["worst_species_off_target_expression_risk"] = "number"
    columns["worst_species_off_target_expression_incomplete"] = "boolean"
    schema["columns"] = columns
    base_payload["schema"] = schema
    base_payload["rows"] = base_rows
    write_tile_table(input_path, base_payload)
    return {
        "requested_species": requested_species,
        "status_by_species": status_by_species,
        "mapping_by_species": mapping_by_species,
        "search_provenance_by_species": search_provenance_by_species,
        "expression_by_species": expression_by_species,
        "complete": all(
            status in {"complete", "not_applicable_no_ortholog"}
            for status in status_by_species.values()
        ) and len(status_by_species) == len(requested_species),
    }


def _score_gapmer_tiles_json(
    *,
    gapmer_results: Dict[str, Any],
    structured_goal: Dict[str, Any],
    runtime: Any,
    isoform_transcripts: Dict[str, Dict[str, Any]],
    all_transcripts_full: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Dict[str, Any]:
    updated_results = dict(gapmer_results) if isinstance(gapmer_results, dict) else {}
    json_path = str(updated_results.get("json_path") or "").strip()
    if not json_path or not Path(json_path).exists():
        return {"error": f"gapmer_tiles_json_missing: {json_path or '<unset>'}"}

    annotate_genomic = getattr(runtime, "_annotate_gapmer_genomic_coords", None)
    annotate_conservation = getattr(runtime, "_annotate_gapmer_conservation", None)
    annotate_cross_species = getattr(runtime, "_annotate_gapmer_cross_species_matches", None)
    strip_cdna = getattr(runtime, "_strip_cdna_location_columns", None)
    initial_filters = getattr(runtime, "_apply_initial_tiling_filters", None)
    annotate_offtargets = getattr(runtime, "_annotate_gapmer_off_targets", None)
    resolve_patient_fasta = getattr(runtime, "_resolve_patient_reference_fasta", None)
    build_cdna = getattr(runtime, "_build_isoform_cdna_sequences", None)
    project_patient_variant = getattr(runtime, "_patient_variant_cdna_projection", None)
    build_kmer_index = getattr(runtime, "_build_gapmer_kmer_index_by_len", None)
    annotate_uniqueness = getattr(runtime, "_annotate_gapmer_uniqueness", None)
    export_uniqueness_csv = getattr(runtime, "_export_gapmer_uniqueness_csv", None)
    resolve_uniqueness_target = getattr(runtime, "_resolve_uniqueness_target_label", None)
    resolve_uniqueness_context = getattr(runtime, "_resolve_gapmer_uniqueness_context", None)
    annotate_target_feature_overlaps = getattr(runtime, "_annotate_tiles_target_feature_overlaps", None)
    ensure_rnafold_annotations = getattr(runtime, "_ensure_tiles_json_rnafold_annotations", None)

    base_json_path = str(updated_results.get("json_path_unfiltered") or json_path).strip()
    if not Path(base_json_path).exists():
        base_json_path = json_path
    if callable(ensure_rnafold_annotations):
        rnafold_annotation = ensure_rnafold_annotations(json_path)
        if isinstance(rnafold_annotation, dict):
            if rnafold_annotation.get("error"):
                return {"error": f"gapmer_rnafold_annotation_failed: {rnafold_annotation.get('error')} ({json_path})"}
            updated_results["rnafold_annotation"] = rnafold_annotation
        if base_json_path and base_json_path != json_path:
            raw_rnafold_annotation = ensure_rnafold_annotations(base_json_path)
            if isinstance(raw_rnafold_annotation, dict):
                if raw_rnafold_annotation.get("error"):
                    return {"error": f"gapmer_rnafold_annotation_failed: {raw_rnafold_annotation.get('error')} ({base_json_path})"}
                updated_results["rnafold_annotation_raw"] = raw_rnafold_annotation
    if callable(annotate_genomic):
        if base_json_path and base_json_path != json_path:
            raw_genomic = annotate_genomic(base_json_path, isoform_transcripts, iso_label_primary)
            if isinstance(raw_genomic, dict):
                updated_results["genomic_annotation_raw"] = raw_genomic
            if callable(annotate_target_feature_overlaps):
                raw_overlap_summary = annotate_target_feature_overlaps(
                    base_json_path,
                    structured_goal,
                    output_space="genomic",
                )
                if isinstance(raw_overlap_summary, dict):
                    updated_results["target_feature_overlap_annotation_raw"] = raw_overlap_summary
        genomic_summary = annotate_genomic(json_path, isoform_transcripts, iso_label_primary)
        if isinstance(genomic_summary, dict):
            updated_results["genomic_annotation"] = genomic_summary
        if callable(annotate_target_feature_overlaps):
            overlap_summary = annotate_target_feature_overlaps(
                json_path,
                structured_goal,
                output_space="genomic",
            )
            if isinstance(overlap_summary, dict):
                updated_results["target_feature_overlap_annotation"] = overlap_summary
    if callable(annotate_conservation):
        conservation = annotate_conservation(
            json_path,
            structured_goal,
            isoform_transcripts,
            iso_label_primary,
        )
        if isinstance(conservation, dict):
            updated_results["conservation_annotation"] = conservation
    if callable(annotate_cross_species):
        cross_species = annotate_cross_species(json_path, structured_goal)
        if isinstance(cross_species, dict):
            updated_results["cross_species_annotation"] = cross_species
            species_errors = (
                cross_species.get("species_errors")
                if isinstance(cross_species.get("species_errors"), dict)
                else {}
            )
            if ortholog_selection._cross_species_required(None, structured_goal) and (
                cross_species.get("error") or species_errors
            ):
                return {
                    "error": "cross_species_target_sequence_resolution_failed",
                    "cross_species_annotation": cross_species,
                }
    if structured_goal.get("target_accessibility") is True:
        from aso_agents.target_accessibility import annotate_target_accessibility
        accessibility = annotate_target_accessibility(json_path, structured_goal, runtime, isoform_transcripts)
        updated_results["target_accessibility"] = accessibility
        if accessibility.get("status") == "incomplete":
            return {"error": "target_accessibility_reference_or_prediction_unavailable", "target_accessibility": accessibility}
    if callable(strip_cdna):
        if base_json_path and base_json_path != json_path:
            stripped_raw = strip_cdna(base_json_path)
            if isinstance(stripped_raw, dict):
                updated_results["cdna_columns_removed_raw"] = stripped_raw
        stripped_filtered = strip_cdna(json_path)
        if isinstance(stripped_filtered, dict):
            updated_results["cdna_columns_removed"] = stripped_filtered

    if not callable(initial_filters):
        return {"error": "initial_filtering_helper_missing"}
    parameter_constraints = tiling_tools._merge_parameter_constraints(structured_goal)
    filter_summary = initial_filters(json_path, parameter_constraints)
    if not isinstance(filter_summary, dict):
        return {"error": "initial_filtering_invalid"}
    updated_results["initial_filtering"] = filter_summary
    initial_tiles_info = filter_summary.get("passed") if isinstance(filter_summary.get("passed"), dict) else {}
    initial_tiles_path = str(initial_tiles_info.get("path") or "").strip()
    if not initial_tiles_path or not Path(initial_tiles_path).exists():
        return {"error": f"gapmer_initial_filtering_path_missing: {initial_tiles_path or '<unset>'}"}

    if ortholog_selection._cross_species_required(None, structured_goal):
        cross_species_prefilter = _prefilter_required_cross_species_rows(initial_tiles_path)
        if cross_species_prefilter.get("error"):
            return {
                "error": str(cross_species_prefilter.get("error")),
                "cross_species_annotation": updated_results.get("cross_species_annotation"),
                "cross_species_prefilter": cross_species_prefilter,
            }
        updated_results["cross_species_prefilter"] = cross_species_prefilter
        initial_tiles_path = str(cross_species_prefilter.get("eligible_path") or "").strip()
        if int(cross_species_prefilter.get("passing_count") or 0) == 0:
            updated_results["scored_tiles_path"] = initial_tiles_path
            updated_results["row_count"] = 0
            updated_results["off_target_mapping"] = {
                "requested_species": panel_review._requested_species_from_contexts(None, structured_goal),
                "status": "not_required_no_cross_species_candidates",
                "status_by_species": {},
                "complete": True,
            }
            return {
                "gapmer_results": updated_results,
                "scored_tiles_path": initial_tiles_path,
                "uniqueness_csv": None,
            }

    off_target_summary = _annotate_gapmer_offtargets_by_species(
        initial_tiles_path=initial_tiles_path,
        structured_goal=structured_goal,
        parameter_constraints=parameter_constraints,
        annotate_offtargets=annotate_offtargets,
    )
    if isinstance(off_target_summary, dict):
        updated_results["off_target_mapping"] = off_target_summary
        updated_results.setdefault("initial_filtering", {})["off_target_expression"] = {
            "by_species": off_target_summary.get("expression_by_species") or {},
            "status_by_species": off_target_summary.get("status_by_species") or {},
        }

    lengths: List[int] = []
    try:
        with open(initial_tiles_path, "r", encoding="utf-8") as handle:
            initial_tiles_payload = json.load(handle)
        for row in initial_tiles_payload.get("rows") or []:
            if not isinstance(row, dict):
                continue
            seq_value = str(row.get("Sequence") or row.get("sequence") or row.get("Seq") or "")
            if seq_value:
                lengths.append(len(seq_value))
    except Exception:
        lengths = []
    if not lengths:
        lengths = [int(updated_results.get("tile_len") or structured_goal.get("tile_len") or 20)]

    if not callable(resolve_patient_fasta) or not callable(build_cdna) or not callable(build_kmer_index):
        return {"error": "gapmer_uniqueness_helpers_missing"}
    cdna_source = all_transcripts_full or isoform_transcripts or {}
    patient_fasta = resolve_patient_fasta(structured_goal)
    cdna_map = build_cdna(
        cdna_source,
        structured_goal.get("species") or "human",
        reference_fasta=patient_fasta,
    )
    if not isinstance(cdna_map, dict) or not cdna_map:
        return {"error": "gapmer_cdna_map_empty"}
    if (
        isinstance(structured_goal.get("patient_variant"), dict)
        and callable(project_patient_variant)
        and iso_label_primary
        and isinstance(isoform_transcripts.get(iso_label_primary), dict)
        and str(cdna_map.get(iso_label_primary) or "")
    ):
        variant_projection = project_patient_variant(
            structured_goal,
            isoform_transcripts[iso_label_primary],
            iso_label_primary,
            str(cdna_map[iso_label_primary]),
        )
        if isinstance(variant_projection, dict) and variant_projection.get("error"):
            return {
                "error": str(variant_projection.get("error")),
                "variant_projection": variant_projection,
            }
        if isinstance(variant_projection, dict) and variant_projection.get("mutant_cdna"):
            cdna_map[iso_label_primary] = str(variant_projection["mutant_cdna"])
            updated_results["variant_projection"] = {
                key: deepcopy(variant_projection.get(key))
                for key in (
                    "status",
                    "transcript_id",
                    "cdna_position",
                    "wildtype_allele",
                    "mutant_allele",
                    "source",
                )
            }
    kmer_index_by_len = build_kmer_index(cdna_map, lengths)
    if not callable(annotate_uniqueness):
        return {"error": "gapmer_uniqueness_annotator_missing"}
    uniqueness_context = (
        resolve_uniqueness_context(structured_goal, iso_label_primary)
        if callable(resolve_uniqueness_context)
        else {}
    )
    if not isinstance(uniqueness_context, dict):
        uniqueness_context = {}
    from aso_agents.gapmer_selectivity import bind_uniqueness_context, annotate_preservation
    try:
        uniqueness_context = bind_uniqueness_context(uniqueness_context, cdna_source, isoform_transcripts)
    except ValueError as exc:
        return {"error": str(exc)}
    target_label_for_uniqueness = str(uniqueness_context.get("target_label") or "").strip()
    if not target_label_for_uniqueness and not uniqueness_context.get('has_target_group'):
        target_label_for_uniqueness = (
            resolve_uniqueness_target(structured_goal, iso_label_primary)
            if callable(resolve_uniqueness_target)
            else iso_label_primary
        ) or ""
    uniqueness_path = annotate_uniqueness(
        initial_tiles_path,
        kmer_index_by_len,
        target_label_for_uniqueness or None,
        total_isoforms=len(cdna_map),
        beneficial_isoform_labels=uniqueness_context.get("beneficial_labels"),
        pathogenic_isoform_labels=uniqueness_context.get("pathogenic_labels"),
        transcript_catalog={label: cdna_source[label] for label in cdna_map if label in cdna_source},
        resolved_transcripts=isoform_transcripts,
        structured_goal=structured_goal,
    )
    if not uniqueness_path:
        return {"error": "gapmer_uniqueness_annotation_failed"}
    try:
        chemistry_resolver = getattr(runtime, "_resolve_gapmer_chemistry", None)
        chemistry = chemistry_resolver(structured_goal, tile_len=lengths[0]) if callable(chemistry_resolver) else structured_goal.get("chemistry")
        updated_results["preservation_assessment"] = annotate_preservation(
            uniqueness_path, structured_goal, uniqueness_context, cdna_map, chemistry,
            catalog=cdna_source, resolved=isoform_transcripts)
    except ValueError as exc:
        return {"error": str(exc)}
    repeat_annotation_summary = scoring_tools._annotate_repeat_risk_json(
        tiles_json_path=uniqueness_path,
        structured_goal=structured_goal,
        primary_transcript_id=str(
            (
                isoform_transcripts.get(iso_label_primary, {}).get("transcript_id")
                if iso_label_primary and isinstance(isoform_transcripts.get(iso_label_primary), dict)
                else ""
            )
            or ""
        ).strip() or None,
        patient_reference_fasta=patient_fasta,
        splice_eval=False,
        modality="gapmer",
    )
    if isinstance(repeat_annotation_summary, dict) and not repeat_annotation_summary.get("error"):
        updated_results["repeat_hit_annotation"] = repeat_annotation_summary
    updated_results["scored_tiles_path"] = uniqueness_path
    uniqueness_csv = None
    if callable(export_uniqueness_csv):
        uniqueness_csv = export_uniqueness_csv(
            uniqueness_path,
            os.path.join(os.path.dirname(uniqueness_path), "gapmer_uniqueness_ranked.csv"),
        )
        if uniqueness_csv:
            updated_results["uniqueness_csv"] = uniqueness_csv
    return {
        "gapmer_results": updated_results,
        "scored_tiles_path": uniqueness_path,
        "uniqueness_csv": uniqueness_csv,
    }


def _gapmer_selection_ranking_is_materialized(
    tiles_json_path: str,
    ranking_summary: Any,
) -> bool:
    if not isinstance(ranking_summary, dict):
        return False
    if str(ranking_summary.get("status") or "").strip().lower() != "complete":
        return False
    path = Path(str(tiles_json_path or "").strip())
    if not path.exists():
        return False
    summary_path = Path(str(ranking_summary.get("path") or "").strip())
    if not summary_path.exists():
        return False
    try:
        if path.resolve() != summary_path.resolve():
            return False
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return False
    ranked_rows = [row for row in rows if isinstance(row, dict)]
    if not ranked_rows:
        return int(ranking_summary.get("row_count") or 0) == 0
    ranks = [_optional_int(row.get("selection_rank")) for row in ranked_rows]
    return bool(
        all(rank is not None for rank in ranks)
        and len(set(ranks)) == len(ranked_rows)
        and int(ranking_summary.get("row_count") or 0) == len(ranked_rows)
    )


def _gapmer_cohort_programs(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        program for program in structured_goal.get("design_programs") or []
        if isinstance(program, dict)
        and str(program.get("modality") or "").casefold() == "gapmer"
    ]


def _gapmer_program_declares_cohort(program):
    # The canonical plural field is a cohort contract, not an alternative
    # annotation list. The optional target_type cannot disable that contract.
    members = program.get("transcript_ids")
    return (str(program.get("target_type") or "").casefold() == "transcript_cohort"
            or isinstance(members, list) and len({str(x).strip() for x in members if x}) > 1)


def _required_gapmer_cohort_transcripts(
    structured_goal: Dict[str, Any], program: Dict[str, Any], *, single_program: bool,
) -> Set[str]:
    """Resolve typed cohort identities without reading a program's prose label."""
    identities = {
        reference_checks._compact_target_transcript_identity(value)
        for value in (
            program.get("transcript_id"),
            program.get("isoform_label"),
            *(program.get("transcript_ids") if isinstance(program.get("transcript_ids"), list) else []),
        )
        if value
    }
    targets = program.get("evaluation_targets")
    if not isinstance(targets, list) and single_program:
        targets = structured_goal.get("evaluation_targets") or []
    for target in (targets if isinstance(targets, list) else []):
        if not isinstance(target, dict):
            continue
        if not (
            str(target.get("target_type") or "").casefold() == "transcript"
            and str(target.get("objective_type") or "").casefold() == "primary_outcome"
            and str(target.get("desired_delta") or "").casefold() == "decrease"
            and target.get("transcript_id")
        ):
            continue
        identities.add(reference_checks._compact_target_transcript_identity(target["transcript_id"]))
    return identities - {""}


def _gapmer_cohort_binding_identities(
    row: Dict[str, Any], structured_goal: Dict[str, Any],
) -> Set[str]:
    """Join same-species catalog hits with independently resolved cDNA hits.

    The anchor isoform catalog cannot contain another species' transcripts.
    Additional identities require the exact-search observation, its placement,
    and matching species/version provenance from reference resolution.
    """
    identities = {
        reference_checks._compact_target_transcript_identity(label)
        for label in row.get("isoform_uniqueness_labels") or []
    }
    if (row.get("cross_species_method") != "target_cdna_exact_sequence_search"
            or ortholog_selection._row_cross_species_pass(row) is not True):
        return identities
    matches = row.get("cross_species_matches")
    placements = row.get("cross_species_match_placements")
    targets = structured_goal.get("cross_species_targets")
    if not all(isinstance(value, dict) for value in (matches, placements, targets)):
        return identities
    for species, hits in matches.items():
        target = targets.get(species)
        if not isinstance(hits, list) or not isinstance(target, dict) or target.get("status") != "resolved":
            continue
        searched = set(target.get("resolved_transcript_ids") or [])
        evidence = target.get("reference_evidence") or []
        positions = placements.get(species) or []
        for hit in hits:
            if not isinstance(hit, str) or hit not in searched:
                continue
            if not any(
                isinstance(record, dict)
                and hit == (record.get("versioned_id") or record.get("id"))
                and normalize_species(record.get("species") or species) == normalize_species(species)
                for record in evidence
            ):
                continue
            if not any(
                isinstance(position, dict)
                and position.get("reference_id") == hit
                and position.get("coordinate_scope") == "transcript_cdna"
                and (_optional_int(position.get("start_1based")) or 0) > 0
                and (_optional_int(position.get("end_1based")) or 0)
                    >= (_optional_int(position.get("start_1based")) or 0)
                for position in positions
            ):
                continue
            identities.add(reference_checks._compact_target_transcript_identity(hit))
    return identities - {""}


def _apply_gapmer_constraints_to_result(
    *,
    gapmer_results: Dict[str, Any],
    structured_goal: Dict[str, Any],
    runtime: Any,
    apply_candidate_limit: bool = False,
    program_scope: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    updated_results = dict(gapmer_results) if isinstance(gapmer_results, dict) else {}
    scored_tiles_path = str(updated_results.get("scored_tiles_path") or "").strip()
    if not scored_tiles_path or not Path(scored_tiles_path).exists():
        return {"error": "gapmer_scored_tiles_missing"}
    if design_jobs._tiles_json_row_count(scored_tiles_path) == 0:
        initial_filtering = (
            updated_results.get("initial_filtering")
            if isinstance(updated_results.get("initial_filtering"), dict)
            else {}
        )
        passed_count = (
            _coerce_positive_int((initial_filtering.get("passed") or {}).get("count"))
            if isinstance(initial_filtering.get("passed"), dict)
            else None
        )
        if passed_count is None and isinstance(initial_filtering.get("passed"), dict):
            passed_raw = (initial_filtering.get("passed") or {}).get("count")
            if str(passed_raw).strip() == "0":
                passed_count = 0
        total_rows = _coerce_positive_int(initial_filtering.get("total_rows"))
        constraint_summary = (
            initial_filtering.get("constraint_summary")
            if isinstance(initial_filtering.get("constraint_summary"), dict)
            else {}
        )
        empty_after_parameter_constraints = bool(
            total_rows
            and total_rows > 0
            and passed_count == 0
            and (
                initial_filtering.get("filtered_no_homopolymer")
                or initial_filtering.get("filtered_gc_out_of_range")
                or initial_filtering.get("filtered_binding_sites_exceed")
                or constraint_summary
            )
        )
        required_filter: Optional[Dict[str, Any]] = None
        if ortholog_selection._cross_species_required(None, structured_goal):
            cross_species_prefilter = (
                updated_results.get("cross_species_prefilter")
                if isinstance(updated_results.get("cross_species_prefilter"), dict)
                else {}
            )
            cross_species_annotation = (
                updated_results.get("cross_species_annotation")
                if isinstance(updated_results.get("cross_species_annotation"), dict)
                else {}
            )
            required_filter = {
                "name": "cross_species_exact_match",
                "required": True,
                "status": "complete",
                "input_path": str(cross_species_prefilter.get("input_path") or scored_tiles_path),
                "output_path": scored_tiles_path,
                "total_count": int(cross_species_prefilter.get("total_count") or 0),
                "checked_count": int(cross_species_prefilter.get("checked_count") or 0),
                "passing_count": 0,
                "failed_count": int(cross_species_prefilter.get("failed_count") or 0),
                "unchecked_count": 0,
                "prefilter_checked_count": int(cross_species_prefilter.get("checked_count") or 0),
                "prefilter_excluded_path": cross_species_prefilter.get("excluded_path"),
                "species_status": deepcopy(cross_species_annotation.get("species_status") or {}),
                "species_errors": deepcopy(cross_species_annotation.get("species_errors") or {}),
                "verified_no_ortholog_species": list(
                    cross_species_annotation.get("verified_no_ortholog_species") or []
                ),
            }
            updated_results["required_evidence_filtering"] = required_filter
        updated_results["constraint_filtering"] = {
            "applied": empty_after_parameter_constraints,
            "reason": (
                "no_gapmer_candidates_after_parameter_constraints"
                if empty_after_parameter_constraints
                else "no_gapmer_candidates_after_region_constraints"
            ),
            "output_path": scored_tiles_path,
        }
        if empty_after_parameter_constraints:
            updated_results["constraint_filtering"]["kept_count"] = 0
            updated_results["constraint_filtering"]["removed_count"] = int(total_rows or 0)
            updated_results["constraint_filtering"]["constraint_summary"] = deepcopy(constraint_summary)
            for key in (
                "filtered_no_homopolymer",
                "filtered_gc_out_of_range",
                "filtered_binding_sites_exceed",
            ):
                if isinstance(initial_filtering.get(key), dict):
                    updated_results["constraint_filtering"][key] = deepcopy(initial_filtering[key])
        updated_results["constraint_output_path"] = scored_tiles_path
        result = {
            "gapmer_results": updated_results,
            "constraint_filtering": updated_results["constraint_filtering"],
        }
        if required_filter is not None:
            result["required_evidence_filtering"] = required_filter
        return result

    parameter_constraints = tiling_tools._merge_parameter_constraints(structured_goal)
    final_path = scored_tiles_path
    if parameter_constraints:
        filter_tiles = getattr(runtime, "filter_tiles_json", None)
        if not callable(filter_tiles):
            return {"error": "constraint_filter_helper_missing"}
        filter_report = filter_tiles(scored_tiles_path, parameter_constraints)
        if not isinstance(filter_report, dict):
            return {"error": "constraint_filter_invalid"}
        filtered_path = str(filter_report.get("output_path") or "").strip()
        if filter_report.get("applied") and filtered_path:
            final_path = filtered_path
        if final_path != scored_tiles_path:
            updated_results["scored_tiles_path_unfiltered"] = scored_tiles_path
    else:
        filter_report = {
            "applied": False,
            "reason": "no_parameter_constraints",
            "output_path": scored_tiles_path,
        }
    updated_results["constraint_filtering"] = filter_report

    required_filter: Dict[str, Any] = {
        "name": "cross_species_exact_match",
        "required": ortholog_selection._cross_species_required(None, structured_goal),
        "input_path": final_path,
        "output_path": final_path,
    }
    if required_filter["required"]:
        cross_species_annotation = (
            updated_results.get("cross_species_annotation")
            if isinstance(updated_results.get("cross_species_annotation"), dict)
            else {}
        )
        species_errors = (
            cross_species_annotation.get("species_errors")
            if isinstance(cross_species_annotation.get("species_errors"), dict)
            else {}
        )
        species_status = (
            cross_species_annotation.get("species_status")
            if isinstance(cross_species_annotation.get("species_status"), dict)
            else {}
        )
        verified_no_ortholog = [
            str(item)
            for item in cross_species_annotation.get("verified_no_ortholog_species") or []
            if str(item).strip()
        ]
        required_filter["species_status"] = species_status
        required_filter["species_errors"] = species_errors
        required_filter["verified_no_ortholog_species"] = verified_no_ortholog
        try:
            payload = json.loads(Path(final_path).read_text(encoding="utf-8"))
        except Exception as exc:
            return {"error": f"cross_species_filter_input_invalid: {exc}"}
        rows = payload.get("rows") if isinstance(payload, dict) and isinstance(payload.get("rows"), list) else []
        checked_rows: List[Tuple[Dict[str, Any], Optional[bool]]] = [
            (row, ortholog_selection._row_cross_species_pass(row)) for row in rows if isinstance(row, dict)
        ]
        unchecked_count = sum(1 for _row, passed in checked_rows if passed is None)
        passing_rows = [row for row, passed in checked_rows if passed is True]
        failed_count = sum(1 for _row, passed in checked_rows if passed is False)
        cross_species_prefilter = (
            updated_results.get("cross_species_prefilter")
            if isinstance(updated_results.get("cross_species_prefilter"), dict)
            else {}
        )
        prefiltered_failed_count = int(cross_species_prefilter.get("failed_count") or 0)
        prefiltered_checked_count = int(cross_species_prefilter.get("checked_count") or 0)
        required_filter.update(
            {
                "checked_count": len(checked_rows) - unchecked_count + prefiltered_failed_count,
                "passing_count": len(passing_rows),
                "failed_count": failed_count + prefiltered_failed_count,
                "unchecked_count": unchecked_count,
                "total_count": len(checked_rows) + prefiltered_failed_count,
                "prefilter_checked_count": prefiltered_checked_count,
                "prefilter_excluded_path": cross_species_prefilter.get("excluded_path"),
            }
        )
        if species_errors or any(str(status).strip().lower() == "error" for status in species_status.values()):
            required_filter["status"] = "incomplete"
            required_filter["unchecked_count"] = len(checked_rows)
            required_filter["checked_count"] = 0
            required_filter["failed_count"] = 0
            updated_results["required_evidence_filtering"] = required_filter
            return {
                "error": "cross_species_evidence_incomplete",
                "required_evidence_filtering": required_filter,
            }
        if unchecked_count:
            required_filter["status"] = "incomplete"
            updated_results["required_evidence_filtering"] = required_filter
            return {
                "error": "cross_species_evidence_incomplete",
                "required_evidence_filtering": required_filter,
            }
        required_filter["status"] = "complete"
        if failed_count:
            input_path = Path(final_path)
            output_path = input_path.with_name(f"{input_path.stem}.cross_species_filtered{input_path.suffix or '.json'}")
            payload["rows"] = passing_rows
            write_tile_table(output_path, payload)
            final_path = str(output_path)
            required_filter["output_path"] = final_path
        ranker = getattr(runtime, "_annotate_gapmer_selection_ranks", None)
        if callable(ranker):
            ranking_summary = ranker(final_path)
            if isinstance(ranking_summary, dict):
                updated_results["selection_ranking"] = ranking_summary
    else:
        required_filter["status"] = "not_required"

    all_gapmer_programs = _gapmer_cohort_programs(structured_goal)
    gapmer_programs = [program_scope] if program_scope is not None else all_gapmer_programs
    cohort_programs = [
        program for program in gapmer_programs
        if _gapmer_program_declares_cohort(program)
    ]
    if cohort_programs:
        required_by_program = {
            str(program.get("program_id") or ""): _required_gapmer_cohort_transcripts(
                structured_goal, program, single_program=len(all_gapmer_programs) == 1,
            )
            for program in cohort_programs
        }
        if any(len(ids) < 2 for ids in required_by_program.values()):
            return {"error": "gapmer_transcript_cohort_identities_incomplete"}
        if len(gapmer_programs) > 1 and ("" in required_by_program or len(required_by_program) != len(cohort_programs)):
            return {"error": "gapmer_transcript_cohort_program_identity_incomplete"}
        try:
            cohort_payload = json.loads(Path(final_path).read_text(encoding="utf-8"))
        except Exception as exc:
            return {"error": f"gapmer_transcript_cohort_input_invalid: {exc}"}
        cohort_rows = cohort_payload.get("rows") if isinstance(cohort_payload, dict) else None
        if not isinstance(cohort_rows, list):
            return {"error": "gapmer_transcript_cohort_rows_missing"}
        if any(not isinstance(row, dict) for row in cohort_rows):
            return {"error": "gapmer_transcript_cohort_rows_invalid"}
        if program_scope is not None and any(
            row.get("program_id") and row["program_id"] != program_scope.get("program_id")
            for row in cohort_rows
        ):
            return {"error": "gapmer_transcript_cohort_job_program_mismatch"}
        if len(gapmer_programs) > 1 and any(not row.get("program_id") for row in cohort_rows):
            return {"error": "gapmer_transcript_cohort_row_program_identity_missing"}
        if any(
            (len(gapmer_programs) == 1 or str(row.get("program_id")) in required_by_program)
            and not isinstance(row.get("isoform_uniqueness_labels"), list)
            for row in cohort_rows
        ):
            return {"error": "gapmer_transcript_cohort_evidence_incomplete"}
        passing_rows = [
            row for row in cohort_rows
            if (len(gapmer_programs) > 1 and str(row.get("program_id")) not in required_by_program)
            or required_by_program[
                str(row.get("program_id")) if len(gapmer_programs) > 1 else str(cohort_programs[0].get("program_id") or "")
            ].issubset(_gapmer_cohort_binding_identities(row, structured_goal))
        ]
        cohort_filter = {
            "name": "shared_transcript_exact_match",
            "evidence_sources": ["isoform_uniqueness_labels", "resolved_cross_species_cdna_matches"],
            "required": True,
            "status": "complete",
            "required_transcript_ids_by_program": {
                program_id: sorted(ids) for program_id, ids in required_by_program.items()
            },
            "checked_count": sum(
                len(gapmer_programs) == 1 or str(row.get("program_id")) in required_by_program
                for row in cohort_rows
            ),
            "passing_count": sum(
                len(gapmer_programs) == 1 or str(row.get("program_id")) in required_by_program
                for row in passing_rows
            ),
            "failed_count": len(cohort_rows) - len(passing_rows),
            "input_path": final_path,
        }
        if len(passing_rows) != len(cohort_rows):
            input_path = Path(final_path)
            output_path = input_path.with_name(
                f"{input_path.stem}.transcript_cohort_filtered{input_path.suffix or '.json'}"
            )
            cohort_payload["rows"] = passing_rows
            output_path.write_text(json.dumps(cohort_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            final_path = str(output_path)
            updated_results.pop("selection_ranking", None)
        cohort_filter["output_path"] = final_path
        updated_results["transcript_cohort_filtering"] = cohort_filter

    from aso_agents.gapmer_selectivity import filter_preservation
    try:
        preservation_filter = filter_preservation(final_path)
    except ValueError as exc:
        return {"error": str(exc)}
    if preservation_filter["status"] == "complete":
        updated_results["preservation_filtering"] = preservation_filter
        final_path = preservation_filter["output_path"]
        updated_results.pop("selection_ranking", None)

    if not _gapmer_selection_ranking_is_materialized(
        final_path,
        updated_results.get("selection_ranking"),
    ):
        ranker = getattr(runtime, "_annotate_gapmer_selection_ranks", None)
        if callable(ranker):
            ranking_summary = ranker(final_path)
            if isinstance(ranking_summary, dict):
                updated_results["selection_ranking"] = ranking_summary

    candidate_limit = (
        panel_review._structured_candidate_limit(structured_goal)
        if (apply_candidate_limit and not panel_review._structured_candidate_limit_is_per_site(structured_goal)
            and structured_goal.get("candidate_role_selection") is None)
        else None
    )
    if candidate_limit is not None:
        if not _gapmer_selection_ranking_is_materialized(
            final_path,
            updated_results.get("selection_ranking"),
        ):
            ranker = getattr(runtime, "_annotate_gapmer_selection_ranks", None)
            if callable(ranker):
                ranking_summary = ranker(final_path)
                if isinstance(ranking_summary, dict):
                    updated_results["selection_ranking"] = ranking_summary
        try:
            selection_payload = json.loads(Path(final_path).read_text(encoding="utf-8"))
        except Exception as exc:
            return {"error": f"candidate_limit_input_invalid: {exc}"}
        selection_rows = (
            selection_payload.get("rows")
            if isinstance(selection_payload, dict) and isinstance(selection_payload.get("rows"), list)
            else []
        )
        eligible_count = len(selection_rows)
        from aso_agents.target_accessibility import select_panel_rows
        diversify = structured_goal.get("candidate_selection_policy") == "diverse_target_sites"
        candidate_minimum = _coerce_positive_int(structured_goal.get("candidate_minimum"))
        hard_nonoverlap = (structured_goal.get("candidate_selection_policy") == "nonoverlapping_target_sites"
                           or "candidate_minimum_genomic_gap_nt" in structured_goal)
        panel_objectives = structured_goal.get("candidate_panel_objectives")
        hard_selection = {}
        if hard_nonoverlap or panel_objectives is not None:
            from ..region_panel_selection import select_region_minimum_panel
            hard_minimum = structured_goal.get("candidate_minimum", 1)
            if type(hard_minimum) is not int or hard_minimum < 0:
                hard_minimum = 1
            selected_rows, hard_selection = select_region_minimum_panel(
                selection_rows, [], panel_review._candidate_binding_intervals_for_exon_annotation,
                global_limit=candidate_limit, global_minimum=hard_minimum,
                nonoverlap=hard_nonoverlap,
                minimum_genomic_gap_nt=structured_goal.get("candidate_minimum_genomic_gap_nt", 0),
                panel_objectives=panel_objectives,
                reference_catalog=structured_goal.get("isoform_transcripts") or {})
        else:
            selected_rows = select_panel_rows(
                selection_rows, candidate_limit, diversify=diversify,
                minimum=candidate_minimum if diversify else None)
        # The constrained selector returns independent evidence records. Match
        # their serialized values with multiplicity, rather than object IDs,
        # so the unselected appendix never contains the selected panel again.
        from collections import Counter
        retained = Counter(json.dumps(row, sort_keys=True) for row in selected_rows)
        unselected_rows = []
        for row in selection_rows:
            record = json.dumps(row, sort_keys=True)
            if retained[record]:
                retained[record] -= 1
            else:
                unselected_rows.append(row)
        candidate_selection: Dict[str, Any] = {
            "status": "complete",
            "method": ("ranked_nonoverlapping_targets_then_minimum_fill"
                       if diversify and candidate_minimum is not None else
                       "ranked_nonoverlapping_targets_then_nearby_alternatives" if diversify
                       else "top_ranked_after_required_evidence_and_constraints"),
            "candidate_limit": candidate_limit,
            "eligible_count": eligible_count,
            "selected_count": len(selected_rows),
            "unselected_count": len(unselected_rows),
            "output_path": final_path,
            "eligible_record_count": eligible_count,
            "selected_record_count": len(selected_rows),
            "unselected_record_count": len(unselected_rows),
            **hard_selection,
        }
        if unselected_rows:
            input_path = Path(final_path)
            unselected_path = set_comparison._gapmer_unselected_path(input_path)
            unselected_payload = deepcopy(selection_payload)
            unselected_payload["rows"] = unselected_rows
            unselected_payload["candidate_selection"] = deepcopy(candidate_selection)
            unselected_path.write_text(
                json.dumps(unselected_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            candidate_selection["unselected_path"] = str(unselected_path)
            selection_payload["rows"] = selected_rows
            selection_payload["candidate_selection"] = deepcopy(candidate_selection)
            Path(final_path).write_text(
                json.dumps(selection_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        updated_results["candidate_selection"] = candidate_selection
        updated_results["row_count"] = len(selected_rows)

    if structured_goal.get("candidate_role_selection") is not None:
        updated_results["candidate_selection"] = {
            "status": "deferred", "method": "ordered_roles_after_merged_hard_eligible_pool",
            "contract": deepcopy(structured_goal["candidate_role_selection"]),
            "reason": "Retain every eligible row until final selection across all role programs."}
    updated_results["required_evidence_filtering"] = required_filter
    updated_results["scored_tiles_path"] = final_path
    updated_results["constraint_output_path"] = final_path
    return {
        "gapmer_results": updated_results,
        "constraint_filtering": filter_report,
        "required_evidence_filtering": required_filter,
    }


def _aggregate_empty_gapmer_job_constraint_reports(
    job_reports: List[Dict[str, Any]],
    *,
    output_path: str,
) -> Optional[Dict[str, Any]]:
    if not job_reports:
        return None
    parameter_reports = [
        report
        for report in job_reports
        if isinstance(report, dict)
        and report.get("applied") is True
        and str(report.get("reason") or "") == "no_gapmer_candidates_after_parameter_constraints"
    ]
    if len(parameter_reports) != len(job_reports):
        return None

    aggregate: Dict[str, Any] = {
        "applied": True,
        "reason": "no_gapmer_candidates_after_parameter_constraints",
        "mode": "per_job",
        "job_count": len(parameter_reports),
        "output_path": output_path,
        "kept_count": 0,
        "removed_count": 0,
    }

    first_summary = None
    for report in parameter_reports:
        removed = _optional_int(report.get("removed_count"))
        if removed is not None and removed > 0:
            aggregate["removed_count"] += removed
        if isinstance(report.get("constraint_summary"), dict) and first_summary is None:
            first_summary = deepcopy(report["constraint_summary"])
        for key in (
            "filtered_no_homopolymer",
            "filtered_gc_out_of_range",
            "filtered_binding_sites_exceed",
        ):
            bucket = report.get(key)
            if not isinstance(bucket, dict):
                continue
            count = _optional_int(bucket.get("count"))
            if count is None:
                continue
            aggregate.setdefault(key, {"count": 0})
            aggregate[key]["count"] += count
    if first_summary is not None:
        aggregate["constraint_summary"] = first_summary
    return aggregate


def _aggregate_cross_species_job_evidence(
    gapmer_results: Dict[str, Any],
    gapmer_results_by_job: Dict[str, Any],
) -> None:
    """Promote per-job cross-species audit counts into the merged result."""
    filters: Dict[str, Dict[str, Any]] = {}
    annotations: Dict[str, Dict[str, Any]] = {}
    prefilters: Dict[str, Dict[str, Any]] = {}
    off_targets: Dict[str, Dict[str, Any]] = {}
    for job_id, raw_result in gapmer_results_by_job.items():
        if not isinstance(raw_result, dict):
            continue
        required_filter = raw_result.get("required_evidence_filtering")
        if isinstance(required_filter, dict):
            filters[str(job_id)] = required_filter
        annotation = raw_result.get("cross_species_annotation")
        if isinstance(annotation, dict):
            annotations[str(job_id)] = annotation
        prefilter = raw_result.get("cross_species_prefilter")
        if isinstance(prefilter, dict):
            prefilters[str(job_id)] = prefilter
        off_target = raw_result.get("off_target_mapping")
        if isinstance(off_target, dict):
            off_targets[str(job_id)] = off_target
    if not filters:
        return

    aggregate = (
        deepcopy(gapmer_results.get("required_evidence_filtering"))
        if isinstance(gapmer_results.get("required_evidence_filtering"), dict)
        else {}
    )
    aggregate.update(
        {
            "name": "cross_species_exact_match",
            "required": True,
            "status": (
                "complete"
                if all(str(item.get("status") or "").strip().lower() == "complete" for item in filters.values())
                else "incomplete"
            ),
            "total_count": sum(int(item.get("total_count") or 0) for item in filters.values()),
            "checked_count": sum(int(item.get("checked_count") or 0) for item in filters.values()),
            "passing_count": sum(int(item.get("passing_count") or 0) for item in filters.values()),
            "failed_count": sum(int(item.get("failed_count") or 0) for item in filters.values()),
            "unchecked_count": sum(int(item.get("unchecked_count") or 0) for item in filters.values()),
            "prefilter_checked_count": sum(
                int(
                    item.get("prefilter_checked_count")
                    or (prefilters.get(job_id) or {}).get("checked_count")
                    or 0
                )
                for job_id, item in filters.items()
            ),
            "job_filters": deepcopy(filters),
        }
    )
    species_status: Dict[str, str] = {}
    species_errors: Dict[str, Any] = {}
    verified_no_ortholog: List[str] = []
    for item in filters.values():
        for species_key, status in (item.get("species_status") or {}).items():
            species_status[str(species_key)] = str(status)
        for species_key, error in (item.get("species_errors") or {}).items():
            species_errors[str(species_key)] = deepcopy(error)
        for species_key in item.get("verified_no_ortholog_species") or []:
            species_text = str(species_key).strip()
            if species_text and species_text not in verified_no_ortholog:
                verified_no_ortholog.append(species_text)
    aggregate["species_status"] = species_status
    aggregate["species_errors"] = species_errors
    aggregate["verified_no_ortholog_species"] = verified_no_ortholog
    gapmer_results["required_evidence_filtering"] = aggregate
    if annotations:
        gapmer_results["cross_species_annotation_by_job"] = deepcopy(annotations)
    if prefilters:
        gapmer_results["cross_species_prefilter_by_job"] = deepcopy(prefilters)
    if off_targets:
        gapmer_results["off_target_mapping_by_job"] = deepcopy(off_targets)
