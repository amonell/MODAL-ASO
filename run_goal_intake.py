#!/usr/bin/env python3
"""Run goal intake from the CLI, GUI or a Python caller."""

import csv
import gzip
import hashlib
import io
import json
import math
import os
import pickle
import re
import requests
import subprocess
import sys
import time
import zipfile
from Bio.Seq import Seq
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from pyfaidx import Fasta
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

from agents import Agent, Runner
from aso_agents.annotation_catalog import AnnotationCatalogError, catalog_path, verify_catalogs
from aso_agents.exon_nomenclature import resolve_transcript_exon_nomenclature_sync
from aso_agents.goal_contract import (
    canonical_gapmer_programs_exclude_splicing, evaluation_target_direction_issues,
    explicit_target_metadata,
)
from aso_agents.goal_values import (
    has_splice_objective_signal as _has_splice_objective_signal,
    normalize_design_program_site_context as _normalize_design_program_site_context,
    normalize_design_program_site_kind as _normalize_design_program_site_kind,
    normalize_isoform_transcript_confirmation_items as _normalize_isoform_transcript_confirmation_items,
    parse_bool as _coerce_bool,
)
from aso_agents.intake import (
    cli as session, exports as report_exports, html as html_report, intake as goal_intake,
    overlap as overlap_rules, programs as program_rules, services,
)
from aso_agents.intake.normalization import (
    _coerce_positive_int, _normalize_splice_aggregate_class, _normalize_splice_objective_scope,
    _safe_float, _safe_int, _splice_aggregate_class_key,
    _splice_objective_has_transcript_or_artifact_reference,
)
from aso_agents.intake.services import _vienna_rna
from aso_agents.intake.terminal import _prompt_yes_no
from aso_agents.llm_provider import get_provider_config
from aso_agents.model_defaults import DEFAULT_MODEL, DEFAULT_SMALL_MODEL
from aso_agents.parameter_constraints import (
    candidate_constraint_sequence, DEFAULT_HOMOPOLYMER_LIMIT, get_binding_count_from_row, get_gc_bounds,
    get_gc_inclusive_flags, get_homopolymer_per_base_limits, get_max_binding_sites,
    sequence_passes_homopolymer_limits, _word_to_int,
)
from aso_agents.preservation_context import (
    preservation_reference_context, preservation_resolution_objectives, preserved_catalog_labels,
    product_goals, shared_accession_labels,
)
from aso_agents.ranking_contracts import gapmer_selection_key, gapmer_selection_order
from aso_agents.reference_exon_identity import verified_reference_exon
from aso_agents.run_layout import canonical_run_path, ensure_run_parent, scored_table_output_path
from aso_agents.snapgene_ingestion import (
    ingest_snapgene_file, _write_patient_reference, _write_patient_vcf,
)
from aso_agents.species_config import get_species_config, normalize_requested_species, normalize_species
from aso_agents.splice_safeguards import DEFAULT_GUARD_TOLERANCE
from aso_agents.splice_strategy_agent import (
    generate_splice_strategy_report, resolve_mixed_junction_directions,
)
from aso_agents.tile_table import write_tile_table
from aso_agents.transcript_choice import (
    automatic_choice_record, automatic_reference, choice_text, cross_reference_matches, default_basis,
    existing_choice, genomic_span, locked_accession, provisional_listing_match,
    RequestedTranscriptUnavailable, rule_choice, structure_matches_choice,
)
from aso_agents.transcript_chooser_agent import (
    auto_match_isoform_transcript, delegated_transcript_candidate, EnsemblServiceError,
    FrozenDependencyUnavailableError, get_gene_transcript_structures, get_transcript_structure,
    gtex_transcript_expression, list_transcripts, local_reference_gene_transcripts, lookup_gene_by_id,
    lookup_gene_id, product_catalog, product_comparison, resolve_external_transcript_accession,
    resolve_ortholog_gene, _source_identifier_matches, _transcript_reference_identity,
)
from aso_agents.transcript_metadata import reference_annotation_flags, resolved_transcript_metadata

# Keep established imports available to callers.
from aso_agents.chemistry_agent import chemistry_agent  # noqa: F401
from aso_agents.cli_progress import TerminalProgress  # noqa: F401
from aso_agents.goal_intake_agent import (  # noqa: F401
    binding_site_constraint_repair_agent, goal_intake_agent, goal_intake_clarification_review_agent,
    goal_schema_repair_agent, physical_site_scope_agent,
)
from aso_agents.goal_values import register_pipeline_alert as _register_pipeline_alert  # noqa: F401
from aso_agents.html_report import build_goal_intake_html_payload, render_goal_intake_html  # noqa: F401
from aso_agents.intake.exports import (  # noqa: F401
    ASO_EXCEL_SHEETS, _auto_export_genbank, _extract_requested_binding_limit,
    _extract_requested_gc_bounds, _make_run_dir, _persist_outputs, ROUTER_CSV_DEFAULT_FIELDS,
    _run_splice_strategy_routing, _write_aso_excel, _write_excel_for_results, _write_steric_bed,
    _write_strategy_route_csv, _write_tiles_excel_from_json,
)
from aso_agents.intake.html import (  # noqa: F401
    _build_bed_targets, _build_bed_targets_from_rows, _build_gene_structure, _build_pipeline_decisions,
    _build_targets, _collect_ranked_asos, _collect_route_data, _compact_route_goal_for_html,
    _compact_strategy_routing_for_html, _compute_mean_splice_delta, _format_exon_suffix,
    _generate_goal_intake_html_report, _load_ranked_asos_csv, _match_score, _normalize_label,
    _reported_candidate_intervals, _route_goal_primary_labels, _stringify_pipeline_value,
    _strip_request_preface, _target_rank_value, _target_sort_key,
)
from aso_agents.intake.intake import (  # noqa: F401
    _audit_request_obligations, _audit_supplied_observation_count,
    _BINDING_CONSTRAINT_REPAIR_ALLOWED_FIELDS, _binding_constraint_repair_enabled,
    _binding_constraint_repair_schema, _build_binding_constraint_repair_prompt,
    _build_goal_schema_repair_prompt, _compact_binding_constraint_repair_intake,
    _find_goal_schema_key_violations, _goal_has_binding_execution_scope,
    _goal_intake_clarification_review_schema, _goal_intake_runtime_capabilities,
    _goal_schema_repair_enabled, _goal_schema_repair_max_attempts, _merge_binding_constraint_repair,
    _normalize_intake_output, _normalize_requested_accessibility_provenance, _quoted_request_obligation,
    _quoted_translation_window, _reconcile_redundant_inline_observations,
    _recover_explicit_physical_site_scope, _remove_unattested_absolute_start_windows,
    _remove_unattested_splice_windows_for_start, _repair_binding_site_constraints_if_needed,
    _repair_binding_site_constraints_sync, _repair_goal_schema_if_needed,
    _review_goal_intake_clarifications_if_needed, _run_goal_intake_agent_once, run_goal_intake_flow,
    run_goal_intake_step,
)
from aso_agents.intake.normalization import (  # noqa: F401
    _AGGREGATE_BASIS_ALIASES, _AGGREGATE_PRESENCE_ALIASES, _build_completion_prompt,
    _CANONICAL_AGGREGATE_BASES, _CANONICAL_SPLICE_OBJECTIVE_SCOPES,
    _find_splice_objective_schema_violations, _GOAL_SCHEMA_ALIAS_REPLACEMENTS,
    _iter_splice_isoform_objective_records, _load_json_path, _normalize_aggregate_basis,
    _normalize_aggregate_presence, _normalize_safeguards, _normalize_strand, _parse_agent_json,
    _parse_site_label, _SPLICE_OBJECTIVE_AGGREGATE_ALIAS_KEYS, _SPLICE_OBJECTIVE_SCOPE_ALIASES,
    _SPLICE_OBJECTIVE_TRANSCRIPT_FIELDS,
)
from aso_agents.intake.overlap import (  # noqa: F401
    _apply_intake_guards, _apply_motif_target_level_guard,
    _apply_nonstandard_splice_exon_coordinate_guard, _apply_region_overlap_hints_from_request_text,
    _apply_region_overlap_requirement_guard, _apply_requirement, _apply_site_coordinate_guard,
    _apply_translation_start_guard, _collect_nonstandard_splice_exon_labels,
    _enforce_motif_target_level_requirement, _enforce_region_constraint_overlap_requirement,
    _has_explicit_splice_coordinate_span, _infer_aso_overlap_requirement_from_request_text,
    _infer_minimum_overlap_bp_from_request_text, _motif_constraint_request_unresolved,
    _motif_tiling_request_is_broad_region_tiling, _normalize_aso_overlap_requirement,
    _normalize_motif_target_level, _raw_motif_tiling_request,
    _region_constraint_entry_requests_localization, _scope_requirement,
    _site_constraint_coordinates_required,
)
from aso_agents.intake.programs import (  # noqa: F401
    _apply_explicit_transcript_lock_from_request_text, ASO_REQUEST_PREFACE, _build_followup_prompt,
    CONSTRAINT_OVERLAP_REQUIREMENT_QUESTION, _design_program_modality,
    _design_program_requires_splice_eval, _design_program_requires_splice_router, _design_program_text,
    _extract_explicit_transcript_accessions_from_text, _iter_design_programs, LOW_CONFIDENCE_LEVELS,
    MOTIF_TARGET_LEVEL_QUESTION, _normalize_design_programs_in_goal, _normalize_envelope_design_programs,
    _normalize_envelope_user_transcript_locks, _normalize_isoform_scope_source,
    _normalize_isoform_scope_source_in_goal, _normalize_splice_isoform_objectives_in_goal,
    _normalize_steric_targeting_policy, _normalize_steric_targeting_policy_in_goal, _relabel_region_rows,
    _remove_unquoted_user_transcript_lock, SITE_COORDINATES_REQUIRED_QUESTION,
    _structured_goal_requests_gapmer_knockdown, _synthesize_default_gapmer_program_if_needed,
)
from aso_agents.intake.services import (  # noqa: F401
    _export_asos_to_genbank, _GENBANK_EXPORT_IMPORT_ERROR, provider_credentials_available,
    resolve_run_path, _select_encode_rbp_dataset,
)
from aso_agents.intake.terminal import (  # noqa: F401
    _agentic_progress_signature, _captured_log_highlights, _cli_message_for_tool, CLI_SILENT_TOOLS,
    _CliNarrator, _default_goal_intake_clarification_answer, _normalize_prompt_items,
    _partition_defaultable_goal_intake_questions, _prompt_user_for_answers, _render_clarification_history,
)
from aso_agents.markdown_agent import markdown_agent  # noqa: F401
from aso_agents.num_mismatch_agent import num_mismatch_agent  # noqa: F401
from aso_agents.off_target_expression_agent import annotate_off_target_expression  # noqa: F401
from aso_agents.parameter_constraints import _coerce_fraction, filter_tiles_json  # noqa: F401
from aso_agents.provider_recovery import ProviderInterruption  # noqa: F401
from aso_agents.report_explainer import (  # noqa: F401
    build_report_explainer_context, report_explainer_is_valid,
)
from aso_agents.splice_strategy_agent import resolve_ambiguous_safeguards  # noqa: F401
from aso_agents.splicing_agent import evaluate_splice_shifts_on_tiles  # noqa: F401
from aso_agents.tiling_agent import collect_results_json, emit_pipeline_config  # noqa: F401


def main(*, argv=None, clarification_resolver=None, result_callback=None, event_callback=None) -> None:
    """Start a terminal or GUI session with the caller's interaction hooks."""
    from aso_agents.intake.cli import main as run

    return run(argv=argv, clarification_resolver=clarification_resolver,
               result_callback=result_callback, event_callback=event_callback)


TARGETSCAN_RELEASE = str(os.environ.get("ASO_TARGETSCAN_RELEASE") or "vert_80").strip() or "vert_80"
TARGETSCAN_SOURCE_BASE = str(os.environ.get("ASO_TARGETSCAN_BASE_URL") or "https://www.targetscan.org").rstrip("/")
TARGETSCAN_DEFAULT_FILES = {
    "predicted_targets_info": "Predicted_Targets_Info.default_predictions.txt.zip",
    "mir_family_info": "miR_Family_Info.txt.zip",
    "utr_sequences": "UTR_Sequences.txt.zip",
}
TARGETSCAN_SPECIES_TAXON_IDS = {
    "human": "9606",
    "mouse": "10090",
    "rattus_norvegicus": "10116",
}


def _normalize_exon_label_collection(value: Any) -> List[int]:
    from aso_agents.feature_identity import exon_number
    values = value if isinstance(value, list) else [value]
    normalized: List[int] = []
    seen: Set[int] = set()
    for item in values:
        exon_label = exon_number(item)
        if exon_label is None or exon_label in seen:
            continue
        seen.add(exon_label)
        normalized.append(exon_label)
    return normalized


def _coerce_standard_exon_constraint_label(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            parsed = int(round(float(value)))
        except Exception:
            return None
        return parsed if parsed > 0 else None
    text = str(value).strip()
    if not text:
        return None
    if re.search(r"\d+[A-Za-z]", text):
        return None
    match = re.search(r"\bexons?\s*#?\s*(\d+)\b", text, flags=re.IGNORECASE)
    if not match and re.fullmatch(r"#?\s*(\d+)(?:\s*\([^)]*\))?", text):
        match = re.search(r"\d+", text)
    if not match:
        return None
    try:
        parsed = int(match.group(1) if match.lastindex else match.group(0))
    except Exception:
        return None
    return parsed if parsed > 0 else None


def _region_constraint_exon_label(entry: Dict[str, Any]) -> Optional[int]:
    if not isinstance(entry, dict):
        return None
    containers = [entry]
    for nested_key in ("region", "target_region", "region_definition", "target"):
        nested = entry.get(nested_key)
        if isinstance(nested, dict):
            containers.append(nested)
    for container in containers:
        for key in (
            "exon_label",
            "target_exon",
            "exon",
            "exon_number",
            "target_exon_label",
        ):
            exon_label = _coerce_standard_exon_constraint_label(container.get(key))
            if exon_label is not None:
                return exon_label
    return None


def _is_exon_region_constraint_hint(source_type_hint: str) -> bool:
    hint = str(source_type_hint or "").strip().lower().replace("-", "_").replace(" ", "_")
    return hint in {
        "exon",
        "exons",
        "target_exon",
        "target_exons",
        "transcript_exon",
        "exon_region",
        "exonic_region",
        "exon_constraint",
    }


def _normalize_region_coordinate_space(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "genome": "genomic",
        "genomic_dna": "genomic",
        "dna": "genomic",
        "bed": "genomic",
        "premrna": "genomic",
        "pre_mrna": "genomic",
        "transcript": "cdna",
        "transcriptome": "cdna",
        "rna": "cdna",
        "mrna": "cdna",
        "mature_mrna": "cdna",
        "spliced_transcript": "cdna",
        "cdna_space": "cdna",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in {"genomic", "cdna"} else ""


def _normalize_constraint_rows_payload(
    rows: Any, *, coordinate_space: str, coordinate_convention: Optional[str] = None,
) -> List[List[Any]]:
    normalized: List[List[Any]] = []
    for idx, row in enumerate(rows if isinstance(rows, list) else [], start=1):
        if isinstance(row, list):
            if len(row) < 3:
                continue
            try:
                start0 = int(row[1])
                end_val = int(row[2])
                if coordinate_convention == "one_based_inclusive":
                    start0 -= 1
            except Exception:
                continue
            if start0 < 0 or end_val <= start0:
                continue
            chrom_val = str(row[0] or "").strip()
            if not chrom_val:
                continue
            label_val = str(row[3] or f"{coordinate_space}_region_{idx}") if len(row) > 3 else f"{coordinate_space}_region_{idx}"
            score_val = row[4] if len(row) > 4 else 0
            strand_val = row[5] if len(row) > 5 else "."
            normalized.append([chrom_val, start0, end_val, label_val, score_val, strand_val])
            continue
        if not isinstance(row, dict):
            continue
        chrom_val = row.get("chrom")
        if chrom_val is None:
            chrom_val = row.get("transcript_id") or row.get("isoform_label") or row.get("name")
        chrom_text = str(chrom_val or "").strip()
        if not chrom_text:
            continue
        start0_raw = row.get("start0")
        if start0_raw is None and row.get("start") is not None:
            try:
                start0_raw = max(0, int(row.get("start")) - 1)
            except Exception:
                start0_raw = None
        end_raw = row.get("end")
        try:
            start0 = int(start0_raw)
            end_val = int(end_raw)
        except Exception:
            continue
        if end_val <= start0:
            continue
        label_val = str(
            row.get("label")
            or row.get("name")
            or row.get("id")
            or f"{coordinate_space}_region_{idx}"
        ).strip()
        score_val = row.get("score", 0)
        strand_val = row.get("strand", ".")
        normalized.append([chrom_text, start0, end_val, label_val, score_val, strand_val])
    return normalized


def _normalize_region_rows(rows: Any) -> List[List[Any]]:
    return _normalize_constraint_rows_payload(rows, coordinate_space="genomic")


def _dedupe_region_rows(rows: Any) -> List[List[Any]]:
    deduped: List[List[Any]] = []
    seen: Set[Tuple[str, int, int, str]] = set()
    for row in _normalize_region_rows(rows):
        strand = str(row[5] or ".").strip() if len(row) > 5 else "."
        key = (str(row[0] or "").strip(), int(row[1]), int(row[2]), strand)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def _canonicalize_overlap_keys(request: Dict[str, Any]) -> Optional[str]:
    if not isinstance(request, dict):
        return None
    overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
        request.get("aso_overlap_requirement")
        or request.get("overlap_requirement")
        or request.get("tile_overlap_requirement")
        or request.get("overlap_rule")
    )
    for alias in ("overlap_requirement", "tile_overlap_requirement", "overlap_rule"):
        request.pop(alias, None)
    if overlap_requirement:
        request["aso_overlap_requirement"] = overlap_requirement
    else:
        request.pop("aso_overlap_requirement", None)
    return overlap_requirement


def _normalize_splice_anchor_site(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "3ss": "acceptor",
        "3_splice_site": "acceptor",
        "three_prime_splice_site": "acceptor",
        "acceptor_site": "acceptor",
        "splice_acceptor": "acceptor",
        "5ss": "donor",
        "5_splice_site": "donor",
        "five_prime_splice_site": "donor",
        "donor_site": "donor",
        "splice_donor": "donor",
    }
    text = aliases.get(text, text)
    return text if text in {"acceptor", "donor"} else ""


def _coerce_relative_offset(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except Exception:
        pass
    text = str(value).strip().lower()
    if not text:
        return None
    text = text.replace("nt", "").replace("bp", "").strip()
    match = re.search(r"[+-]?\d+", text)
    if not match:
        return None
    try:
        return int(match.group(0))
    except Exception:
        return None


def _coerce_relative_range(value: Any) -> Optional[Tuple[int, int]]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        start = _coerce_relative_offset(value[0])
        end = _coerce_relative_offset(value[1])
        if start is not None and end is not None:
            return (start, end) if start <= end else (end, start)
    if isinstance(value, dict):
        start = _coerce_relative_offset(
            value.get("start")
            or value.get("start_nt")
            or value.get("relative_start_nt")
            or value.get("from_nt")
        )
        end = _coerce_relative_offset(
            value.get("end")
            or value.get("end_nt")
            or value.get("relative_end_nt")
            or value.get("to_nt")
        )
        if start is not None and end is not None:
            return (start, end) if start <= end else (end, start)
    text = str(value or "").strip().lower()
    if text:
        nums = [_coerce_relative_offset(match.group(0)) for match in re.finditer(r"[+-]?\d+", text)]
        nums = [num for num in nums if num is not None]
        if len(nums) >= 2:
            start, end = int(nums[0]), int(nums[1])
            return (start, end) if start <= end else (end, start)
    return None


def _nested_dict_value(*objects: Any, keys: Tuple[str, ...]) -> Any:
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        for key in keys:
            value = obj.get(key)
            if value not in (None, "", [], {}):
                return value
    return None


def _splice_relative_window_from_mapping(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(entry, dict):
        return None
    motif_entry = entry.get("motif_tiling") if isinstance(entry.get("motif_tiling"), dict) else {}
    window = None
    for key in (
        "splice_relative_window",
        "relative_splice_window",
        "relative_window",
        "splice_window",
        "junction_window",
        "window",
        "fallback_window",
        "region_hint",
    ):
        if isinstance(entry.get(key), dict):
            window = dict(entry.get(key) or {})
            break
        if isinstance(motif_entry, dict) and isinstance(motif_entry.get(key), dict):
            window = dict(motif_entry.get(key) or {})
            break
    if window is None:
        window = {}

    anchor = (
        window.get("relative_to")
        if isinstance(window.get("relative_to"), dict)
        else window.get("anchor")
        if isinstance(window.get("anchor"), dict)
        else entry.get("relative_to")
        if isinstance(entry.get("relative_to"), dict)
        else entry.get("anchor")
        if isinstance(entry.get("anchor"), dict)
        else motif_entry.get("relative_to")
        if isinstance(motif_entry, dict) and isinstance(motif_entry.get("relative_to"), dict)
        else motif_entry.get("anchor")
        if isinstance(motif_entry, dict) and isinstance(motif_entry.get("anchor"), dict)
        else {}
    )
    if not isinstance(anchor, dict):
        anchor = {}

    site = _normalize_splice_anchor_site(
        _nested_dict_value(
            window,
            anchor,
            motif_entry,
            entry,
            keys=("splice_site", "site", "anchor_site", "junction_site", "site_kind"),
        )
    )
    exon_label = _coerce_standard_exon_constraint_label(
        _nested_dict_value(
            window,
            anchor,
            motif_entry,
            entry,
            keys=("exon_label", "junction_exon_label", "target_exon", "exon", "exon_number"),
        )
    )
    exon_index = _nested_dict_value(window, anchor, motif_entry, entry, keys=('exon_index',))
    if type(exon_index) is not int or exon_index < 1:
        exon_index = None
    transcript_id = str(
        _nested_dict_value(
            window,
            anchor,
            motif_entry,
            entry,
            keys=(
                "reference_transcript_id",
                "exon_numbering_transcript_id",
                "transcript_id",
                "isoform_transcript_id",
            ),
        )
        or ""
    ).strip()

    rel_start = _coerce_relative_offset(
        _nested_dict_value(
            window,
            entry,
            keys=(
                "relative_start_nt",
                "start_relative_to_splice_site_nt",
                "start_offset_nt",
                "offset_start_nt",
            ),
        )
    )
    rel_end = _coerce_relative_offset(
        _nested_dict_value(
            window,
            entry,
            keys=(
                "relative_end_nt",
                "end_relative_to_splice_site_nt",
                "end_offset_nt",
                "offset_end_nt",
            ),
        )
    )

    if rel_start is None or rel_end is None:
        upstream_nt = _coerce_positive_int(
        _nested_dict_value(window, motif_entry, entry, keys=("upstream_nt", "upstream_bases", "upstream_bp"))
        )
        downstream_nt = _coerce_positive_int(
            _nested_dict_value(window, motif_entry, entry, keys=("downstream_nt", "downstream_bases", "downstream_bp"))
        )
        if upstream_nt is not None or downstream_nt is not None:
            rel_start = -(upstream_nt or 0)
            rel_end = max(0, (downstream_nt or 0) - 1)

    if rel_start is None or rel_end is None:
        donor_downstream_range = _coerce_relative_range(
            _nested_dict_value(window, motif_entry, entry, keys=("intron_downstream_range_nt", "downstream_intron_range_nt"))
        )
        donor_downstream_nt = _coerce_positive_int(
            _nested_dict_value(window, motif_entry, entry, keys=("downstream_intron_nt", "intron_downstream_nt"))
        )
        donor_start = _coerce_relative_offset(
            _nested_dict_value(
                window,
                motif_entry,
                entry,
                keys=("downstream_intron_start_relative_to_donor", "donor_downstream_start_nt"),
            )
        )
        if donor_downstream_range is not None:
            site = site or "donor"
            rel_start, rel_end = donor_downstream_range
        elif donor_downstream_nt is not None and (site == "donor" or donor_start is not None):
            site = site or "donor"
            rel_start = donor_start if donor_start is not None else 1
            rel_end = rel_start + donor_downstream_nt - 1

    if rel_start is None or rel_end is None:
        acceptor_upstream_range = _coerce_relative_range(
            _nested_dict_value(window, motif_entry, entry, keys=("intron_upstream_range_nt", "upstream_intron_range_nt"))
        )
        acceptor_upstream_nt = _coerce_positive_int(
            _nested_dict_value(window, motif_entry, entry, keys=("upstream_intron_nt", "intron_upstream_nt"))
        )
        exon_downstream_nt = _coerce_positive_int(
            _nested_dict_value(
                window,
                motif_entry,
                entry,
                keys=("downstream_exon_nt", "exon_downstream_nt", "first_exon_nt", "exon_nt"),
            )
        )
        if acceptor_upstream_range is not None:
            site = site or "acceptor"
            upstream_min, upstream_max = acceptor_upstream_range
            rel_start = -max(abs(upstream_min), abs(upstream_max))
            rel_end = -min(abs(upstream_min), abs(upstream_max))
        elif acceptor_upstream_nt is not None and (site == "acceptor" or exon_downstream_nt is not None):
            site = site or "acceptor"
            rel_start = -acceptor_upstream_nt
            rel_end = max(0, (exon_downstream_nt or 1) - 1)

    if rel_start is None or rel_end is None:
        exon_upstream_nt = _coerce_positive_int(
            _nested_dict_value(
                window,
                motif_entry,
                entry,
                keys=("upstream_exon_nt", "exon_upstream_nt", "last_exon_nt", "exon_nt"),
            )
        )
        intron_downstream_nt = _coerce_positive_int(
            _nested_dict_value(window, motif_entry, entry, keys=("downstream_intron_nt", "intron_downstream_nt"))
        )
        if exon_upstream_nt is not None and (site == "donor" or intron_downstream_nt is not None):
            site = site or "donor"
            rel_start = -(exon_upstream_nt - 1)
            rel_end = intron_downstream_nt or 0

    if not site or (exon_label is None and exon_index is None) or rel_start is None or rel_end is None:
        return None
    if rel_start > rel_end:
        rel_start, rel_end = rel_end, rel_start

    normalized = {
        "anchor_site": site,
        "relative_start_nt": int(rel_start),
        "relative_end_nt": int(rel_end),
    }
    if exon_label is not None:
        normalized['exon_label'] = exon_label
    if exon_index is not None:
        normalized['exon_index'] = exon_index
    if transcript_id:
        normalized["reference_transcript_id"] = transcript_id
    if (
        window.get("feature_name")
        or entry.get("motif_name")
        or window.get("motif_name")
        or motif_entry.get("motif_name")
        or entry.get("name")
    ):
        motif_name = str(
            window.get("feature_name")
            or entry.get("motif_name")
            or window.get("motif_name")
            or motif_entry.get("motif_name")
            or entry.get("name")
            or ""
        ).strip()
        if motif_name:
            normalized["feature_name"] = motif_name
    return normalized


def _splice_relative_window_from_constraint_text(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(entry, dict):
        return None
    text = " ".join(
        str(entry.get(key) or "")
        for key in ("label", "name", "notes", "description", "objective")
    )
    if not text.strip():
        return None
    lowered = text.lower()
    exon_label = _coerce_standard_exon_constraint_label(entry.get("exon_label"))
    if exon_label is None:
        exon_match = re.search(r"\bexon\s*([0-9]+)\b", lowered, flags=re.IGNORECASE)
        if exon_match:
            exon_label = _coerce_standard_exon_constraint_label(exon_match.group(1))
    if exon_label is None:
        return None

    site = ""
    rel_start: Optional[int] = None
    rel_end: Optional[int] = None
    acceptor = re.search(
        r"(?P<up>\d+)\s*(?:nt|bp)?\s+upstream(?:\s+in\s+intron)?(?:.*?)first\s+(?P<down>\d+)\s*(?:nt|bp)?\s+(?:of\s+)?exon",
        lowered,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not acceptor:
        acceptor = re.search(
            r"\bacceptor\b[^.;]{0,180}?\bfrom\s+(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:start|acceptor)(?:[^.;]{0,120}?)\bthrough\s+"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+(?:into|within|inside)\s+(?:the\s+)?(?:exon\b|exon\s+[0-9]+)",
            lowered,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if not acceptor:
        acceptor = re.search(
            r"\bacceptor\b[^.;]{0,180}?(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:start|acceptor)(?:[^.;]{0,120}?)"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+(?:into|within|inside)\s+(?:the\s+)?(?:exon\b|exon\s+[0-9]+)",
            lowered,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if acceptor or "acceptor" in lowered:
        if acceptor:
            site = "acceptor"
            rel_start = -int(acceptor.group("up"))
            rel_end = int(acceptor.group("down")) - 1

    donor = re.search(
        r"last\s+(?P<up>\d+)\s*(?:nt|bp)?\s+(?:of\s+)?exon(?:.*?)"
        r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream(?:\s+into\s+intron|\s+in\s+intron)?",
        lowered,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not donor:
        donor = re.search(
            r"\bdonor\b[^.;]{0,180}?\bfrom\s+(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:end|donor)(?:[^.;]{0,120}?)\bthrough\s+"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream",
            lowered,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if not donor:
        donor = re.search(
            r"\bdonor\b[^.;]{0,180}?(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:end|donor)(?:[^.;]{0,120}?)"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream",
            lowered,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if donor:
        site = "donor"
        rel_start = -(int(donor.group("up")) - 1)
        rel_end = int(donor.group("down"))
    elif "donor" in lowered and rel_start is None:
        donor_plus = re.search(
            r"donor\s*\+?\s*(?P<start>\d+)\s*(?:\.{2,}|to|-)\s*\+?\s*(?P<end>\d+)",
            lowered,
            flags=re.IGNORECASE,
        )
        if not donor_plus:
            donor_plus = re.search(
                r"(?:iss[-\s]?n1|silencer|enhancer|motif)[^.;]{0,180}?(?:from\s+)?\+?(?P<start>\d+)\s*"
                r"(?:\.{2,}|to|-)\s*\+?(?P<end>\d+)\s*(?:nt|bp)?\s+downstream\s+of\s+(?:the\s+)?"
                r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?donor",
                lowered,
                flags=re.IGNORECASE | re.DOTALL,
            )
        if donor_plus:
            site = "donor"
            rel_start = int(donor_plus.group("start"))
            rel_end = int(donor_plus.group("end"))

    if not site:
        site = "acceptor" if "acceptor" in lowered else "donor" if "donor" in lowered else ""
    if not site or rel_start is None or rel_end is None:
        return None
    transcript_id = str(
        entry.get("reference_transcript_id")
        or entry.get("exon_numbering_transcript_id")
        or entry.get("transcript_id")
        or ""
    ).strip()
    normalized = {
        "exon_label": exon_label,
        "anchor_site": site,
        "relative_start_nt": int(rel_start),
        "relative_end_nt": int(rel_end),
    }
    if transcript_id:
        normalized["reference_transcript_id"] = transcript_id
    feature_candidates: List[str] = []
    for pattern in (
        r"\b([A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+)\b[^.;]{0,100}\b(?:motif|silencer|enhancer)\b",
        r"\b(?:motif|silencer|enhancer)\b[^.;]{0,100}\b([A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+)\b",
    ):
        for feature_match in re.finditer(pattern, text, flags=re.IGNORECASE):
            feature_candidates.append(str(feature_match.group(1) or "").strip())
    ignored_feature_names = {
        "splice-site",
        "donor-proximal",
        "acceptor-proximal",
        "full-length",
    }
    feature_candidates = [
        item
        for item in feature_candidates
        if item and item.lower() not in ignored_feature_names
    ]
    if feature_candidates:
        feature_candidates.sort(
            key=lambda item: (
                not bool(re.search(r"\d", item)),
                item.lower(),
            )
        )
        normalized["feature_name"] = feature_candidates[0]
    elif any(token in lowered for token in ("motif", "silencer", "enhancer", "regulatory")):
        normalized["feature_name"] = "named_regulatory_site"
    return normalized


def _normalize_region_constraints(
    value: Any, *, context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    from aso_agents.region_overlap import normalize_constraint_operator
    if not isinstance(value, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for idx, entry in enumerate(value, start=1):
        if not isinstance(entry, dict):
            continue
        window = entry.get("splice_relative_window")
        if (isinstance(window, dict) and isinstance(context, dict)
                and not any(obj.get(key) not in (None, "", [], {})
                            for obj in (window, entry)
                            for key in ("exon_label", "junction_exon_label", "target_exon", "exon", "exon_number"))):
            # A typed relative window can inherit its containing scope's one
            # explicit exon. Do not infer a window from an outcome, prose or
            # sibling program, and do not choose among multiple exon labels.
            labels = list(context.get("exon_labels") or []) if isinstance(context.get("exon_labels"), list) else []
            if context.get("exon_label") not in (None, "", [], {}):
                labels.append(context["exon_label"])
            resolved = [_coerce_standard_exon_constraint_label(label) for label in labels]
            if resolved and all(label is not None for label in resolved) and len(set(resolved)) == 1:
                entry = deepcopy(entry)
                entry["splice_relative_window"]["exon_label"] = resolved[0]
        norm: Dict[str, Any] = {}
        if type(entry.get('exon_index')) is int and entry['exon_index'] > 0:
            norm['exon_index'] = entry['exon_index']
        constraint_id = str(entry.get("constraint_id") or entry.get("id") or f"constraint_{idx:02d}").strip()
        norm["constraint_id"] = constraint_id
        label = str(entry.get("label") or entry.get("name") or entry.get("constraint_name") or constraint_id).strip()
        if label:
            norm["label"] = label
        operator = normalize_constraint_operator(entry.get("operator") or entry.get("region_operator"))
        if operator:
            norm["operator"] = operator
        overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            entry.get("aso_overlap_requirement")
            or entry.get("overlap_requirement")
            or entry.get("tile_overlap_requirement")
        )

        source_type = ""
        source_type_hint = str(
            entry.get("source_type")
            or entry.get("constraint_type")
            or entry.get("constraint_kind")
            or entry.get("source")
            or entry.get("type")
            or entry.get("kind")
            or ""
        ).strip().lower().replace("-", "_").replace(" ", "_")
        rows_payload: Any = None
        interval_rows_payload = None
        for interval_key in (
            "intervals_bed0_half_open",
            "bed_intervals",
            "bed0_intervals",
            "genomic_intervals",
            "intervals",
        ):
            if isinstance(entry.get(interval_key), list):
                interval_rows_payload = deepcopy(entry.get(interval_key))
                break
        coordinate_space = _normalize_region_coordinate_space(entry.get("coordinate_space"))
        splice_relative_window = _splice_relative_window_from_mapping(entry)
        if not splice_relative_window:
            splice_relative_window = _splice_relative_window_from_constraint_text(entry)
        rbp_binding = entry.get("rbp_binding")
        motif_tiling = entry.get("motif_tiling")
        mirna_binding = entry.get("mirna_binding") or entry.get("miRNA_binding")
        if source_type_hint in {"transcript_feature", "reference_feature"}:
            from aso_agents.transcript_features import normalize_feature_name
            if interval_rows_payload is not None or entry.get("rows") is not None:
                raise ValueError("transcript_feature_conflicting_explicit_intervals")
            source_type = "transcript_feature"
            coordinate_space = "cdna"
            norm["feature_name"] = normalize_feature_name(entry.get("feature_name"))
            for key in ("reference_transcript_id", "transcript_id", "isoform_label"):
                if entry.get(key):
                    norm[key] = deepcopy(entry[key])
        elif source_type_hint in {
            "user_provided_bed_intervals",
            "user_provided_intervals",
            "explicit_bed_intervals",
            "explicit_intervals",
            "bed_intervals",
            "bed",
            "user_bed",
            "genomic_interval_set",
            "interval_set",
            "genomic_intervals",
            "intervals",
        } or (interval_rows_payload is not None and not any(isinstance(entry.get(key), dict) for key in ("rbp_binding", "mirna_binding", "miRNA_binding", "motif_tiling"))):
            source_type = "explicit_rows"
            # BED describes the interval convention, not its reference space.
            # Preserve an explicit transcript coordinate contract across intake
            # normalization and late binding repairs.
            coordinate_space = coordinate_space or "genomic"
        elif (
            source_type_hint
            in {
                "splice_relative_window",
                "relative_splice_window",
                "splice_window",
                "junction_window",
                "relative_window",
                "donor_window",
                "acceptor_window",
            }
            and splice_relative_window
        ):
            source_type = "splice_relative_window"
            norm["splice_relative_window"] = splice_relative_window
            if splice_relative_window.get("exon_label") is not None:
                norm["exon_label"] = splice_relative_window.get("exon_label")
                if splice_relative_window.get("reference_transcript_id"):
                    norm["exon_numbering_transcript_id"] = splice_relative_window.get("reference_transcript_id")
                for key in ("reference_transcript_id", "transcript_id", "exon_numbering_transcript_id"):
                    if entry.get(key) not in (None, "", [], {}) and norm.get(key) is None:
                        norm[key] = deepcopy(entry.get(key))
                overlap_requirement = overlap_requirement or (
                    "any_overlap" if splice_relative_window.get("feature_name") else "full_containment"
                )
        elif source_type_hint in {"rbp_binding", "rbp", "encode_rbp", "eclip"} or isinstance(rbp_binding, dict) or isinstance(entry.get("rbp"), str):
            source_type = "rbp_binding"
            request = dict(rbp_binding) if isinstance(rbp_binding, dict) else {}
            if isinstance(entry.get("rbp"), str) and not request.get("rbp"):
                request["rbp"] = str(entry.get("rbp")).strip()
            if entry.get("assay") is not None and request.get("assay") is None:
                request["assay"] = entry.get("assay")
            if entry.get("biosample_hint") is not None and request.get("biosample_hint") is None:
                request["biosample_hint"] = entry.get("biosample_hint")
            nested_overlap = _canonicalize_overlap_keys(request)
            overlap_requirement = overlap_requirement or nested_overlap
            if request.get("rbp"):
                norm["rbp_binding"] = request
            else:
                source_type = ""
        elif (
            isinstance(mirna_binding, dict)
            or entry.get("mirnas") is not None
            or entry.get("miRNAs") is not None
            or entry.get("mirna_family_or_id") is not None
            or entry.get("miRNA_family_or_id") is not None
            or source_type_hint in {"mirna_binding", "targetscan_mirna", "mirna", "targetscan"}
        ):
            source_type = "mirna_binding"
            request = dict(mirna_binding) if isinstance(mirna_binding, dict) else {}
            for key in (
                "mirnas",
                "miRNAs",
                "mirna_family_or_id",
                "miRNA_family_or_id",
                "source",
                "database",
                "target_level",
                "operator",
                "max_sites",
                "transcript_id",
                "species_taxon_id",
                "release",
                "include_nonconserved",
                "min_pct",
                "site_types",
            ):
                if entry.get(key) is not None and request.get(key) is None:
                    request[key] = deepcopy(entry.get(key))
            nested_overlap = _canonicalize_overlap_keys(request)
            overlap_requirement = overlap_requirement or nested_overlap or "any_overlap"
            normalized_request = _normalize_mirna_binding_request(request, {})
            if isinstance(normalized_request, dict):
                _canonicalize_overlap_keys(normalized_request)
            if normalized_request:
                norm["mirna_binding"] = normalized_request
            else:
                source_type = ""
        elif isinstance(motif_tiling, dict) or entry.get("motifs") is not None:
            request = dict(motif_tiling) if isinstance(motif_tiling, dict) else {}
            motif_probe = {"motif_tiling": deepcopy(request)}
            if entry.get("motifs") is not None and request.get("motifs") is None:
                motif_probe["motif_tiling"]["motifs"] = deepcopy(entry.get("motifs"))
            motif_request = _extract_motif_tiling_request(motif_probe)
            if splice_relative_window and not motif_request:
                source_type = "splice_relative_window"
                norm["splice_relative_window"] = splice_relative_window
                if splice_relative_window.get("exon_label") is not None:
                    norm["exon_label"] = splice_relative_window.get("exon_label")
                if splice_relative_window.get("reference_transcript_id"):
                    norm["exon_numbering_transcript_id"] = splice_relative_window.get("reference_transcript_id")
                overlap_requirement = overlap_requirement or "any_overlap"
            else:
                source_type = "motif_tiling"
                request = dict(motif_tiling) if isinstance(motif_tiling, dict) else {}
                if entry.get("motifs") is not None and request.get("motifs") is None:
                    request["motifs"] = deepcopy(entry.get("motifs"))
                if entry.get("target_level") is not None and request.get("target_level") is None:
                    request["target_level"] = entry.get("target_level")
                if entry.get("operator") is not None and request.get("operator") is None:
                    request["operator"] = entry.get("operator")
                if entry.get("max_hits") is not None and request.get("max_hits") is None:
                    request["max_hits"] = entry.get("max_hits")
                if entry.get("strand_mode") is not None and request.get("strand_mode") is None:
                    request["strand_mode"] = entry.get("strand_mode")
                nested_overlap = _canonicalize_overlap_keys(request)
                overlap_requirement = overlap_requirement or nested_overlap
                norm["motif_tiling"] = request
        else:
            exon_label = _region_constraint_exon_label(entry)
            # A canonical nested splice-relative window is self-identifying: its
            # anchor, exon, and offsets provide the execution schema without a
            # redundant outer source_type or exon_label. Binding-source payloads
            # have already been handled above, so retaining it here cannot turn a
            # supported RBP/miRNA/motif request into a plain relative window.
            if splice_relative_window:
                source_type = "splice_relative_window"
                norm["splice_relative_window"] = splice_relative_window
                if splice_relative_window.get("exon_label") is not None:
                    norm["exon_label"] = splice_relative_window.get("exon_label")
                if splice_relative_window.get("reference_transcript_id"):
                    norm["exon_numbering_transcript_id"] = splice_relative_window.get("reference_transcript_id")
                overlap_requirement = overlap_requirement or (
                    "any_overlap" if splice_relative_window.get("feature_name") else "full_containment"
                )
            elif _is_exon_region_constraint_hint(source_type_hint) or exon_label is not None or norm.get('exon_index'):
                source_type = "exon"
                if exon_label is not None:
                    norm["exon_label"] = exon_label
                elif not norm.get('exon_index'):
                    source_type = ""
                for key in (
                    "transcript_id",
                    "exon_numbering_transcript_id",
                    "isoform_label",
                    "gene_symbol",
                ):
                    if entry.get(key) not in (None, "", [], {}):
                        norm[key] = deepcopy(entry.get(key))
                overlap_requirement = overlap_requirement or "full_containment"
            elif entry.get("genomic_rows") is not None:
                source_type = "explicit_rows"
                coordinate_space = "genomic"
                rows_payload = entry.get("genomic_rows")
            elif entry.get("cdna_rows") is not None:
                source_type = "explicit_rows"
                coordinate_space = "cdna"
                rows_payload = entry.get("cdna_rows")
            elif entry.get("rows") is not None:
                source_type = "explicit_rows"
                rows_payload = entry.get("rows")
            elif entry.get("bed_rows") is not None:
                source_type = "explicit_rows"
                rows_payload = entry.get("bed_rows")
        if not source_type:
            continue
        norm["source_type"] = source_type
        if overlap_requirement:
            norm["aso_overlap_requirement"] = overlap_requirement
            if source_type == "rbp_binding" and isinstance(norm.get("rbp_binding"), dict):
                norm["rbp_binding"] = dict(norm["rbp_binding"])
                norm["rbp_binding"]["aso_overlap_requirement"] = overlap_requirement
            if source_type == "motif_tiling" and isinstance(norm.get("motif_tiling"), dict):
                norm["motif_tiling"] = dict(norm["motif_tiling"])
                norm["motif_tiling"]["aso_overlap_requirement"] = overlap_requirement
            if source_type == "mirna_binding" and isinstance(norm.get("mirna_binding"), dict):
                norm["mirna_binding"] = dict(norm["mirna_binding"])
                norm["mirna_binding"]["aso_overlap_requirement"] = overlap_requirement
        if source_type == "explicit_rows":
            if not coordinate_space:
                coordinate_space = "genomic"
            rows_norm = _normalize_constraint_rows_payload(
                rows_payload, coordinate_space=coordinate_space,
                coordinate_convention=entry.get("coordinate_convention"),
            )
            if entry.get("coordinate_convention") == "one_based_inclusive":
                norm["coordinate_convention"] = "bed0_half_open"
            if not rows_norm and interval_rows_payload is None:
                continue
            norm["coordinate_space"] = coordinate_space
            if rows_norm:
                norm["rows"] = rows_norm
        elif coordinate_space:
            norm["coordinate_space"] = coordinate_space
        if interval_rows_payload is not None:
            norm["intervals_bed0_half_open"] = interval_rows_payload
        min_overlap = _coerce_positive_int(
            entry.get("min_overlap_bp")
            or entry.get("minimum_overlap_bp")
            or entry.get("min_overlap")
            or entry.get("minimum_overlap")
        )
        if min_overlap is not None:
            norm["minimum_overlap_bp"] = min_overlap
        for passthrough_key in (
            "allow_coordinate_conversion",
            "strand",
            "genome_build",
            "coordinate_convention",
            "score",
            "source",
        ):
            if passthrough_key not in norm and entry.get(passthrough_key) not in (None, "", [], {}):
                norm[passthrough_key] = deepcopy(entry.get(passthrough_key))
        if entry.get("notes") is not None:
            norm["notes"] = entry.get("notes")
        normalized.append(norm)
    return normalized


def _normalize_region_constraints_in_goal(structured_goal: Optional[Dict[str, Any]]) -> None:
    if not isinstance(structured_goal, dict):
        return
    binding_site_constraints = (
        structured_goal.get("binding_site_constraints")
        if isinstance(structured_goal.get("binding_site_constraints"), dict)
        else {}
    )
    default_overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
        structured_goal.get("aso_overlap_requirement")
        or structured_goal.get("overlap_requirement")
        or structured_goal.get("tile_overlap_requirement")
        or binding_site_constraints.get("aso_overlap_requirement")
        or binding_site_constraints.get("overlap_requirement")
        or binding_site_constraints.get("tile_overlap_requirement")
    )
    default_min_overlap_bp = _coerce_positive_int(
        structured_goal.get("minimum_overlap_bp")
        or structured_goal.get("min_overlap_bp")
        or binding_site_constraints.get("minimum_overlap_bp")
        or binding_site_constraints.get("min_overlap_bp")
        or binding_site_constraints.get("minimum_overlap")
    )
    if default_overlap_requirement:
        structured_goal["aso_overlap_requirement"] = default_overlap_requirement
    if default_min_overlap_bp is not None:
        structured_goal["minimum_overlap_bp"] = default_min_overlap_bp
    for alias in ("overlap_requirement", "tile_overlap_requirement", "min_overlap_bp", "min_overlap", "minimum_overlap"):
        structured_goal.pop(alias, None)
    if binding_site_constraints:
        structured_goal.pop("binding_site_constraints", None)
    def _empty_explicit_placeholder(entry: Dict[str, Any]) -> bool:
        return (
            entry.get("source_type") == "explicit_rows"
            and entry.get("intervals_bed0_half_open") == []
            and not entry.get("rows")
        )

    top_level = _normalize_region_constraints(structured_goal.get("region_constraints"), context=structured_goal)
    # The empty interval can be evidence for a typed-exon recovery when no
    # region was resolved. Once concrete region rows exist, it has no target
    # content and must not act as a second, empty filter over those rows.
    raw_programs = structured_goal.get("design_programs")
    programs_with_rows = (
        isinstance(raw_programs, list)
        and bool(raw_programs)
        and all(
            isinstance(program, dict) and bool(_normalize_region_rows(program.get("region_rows")))
            for program in raw_programs
        )
    )
    if _normalize_region_rows(structured_goal.get("region_rows")) or programs_with_rows:
        top_level = [entry for entry in top_level if not _empty_explicit_placeholder(entry)]
    if default_overlap_requirement:
        patched_top_level: List[Dict[str, Any]] = []
        for entry in top_level:
            if not isinstance(entry, dict):
                continue
            patched = dict(entry)
            if not overlap_rules._normalize_aso_overlap_requirement(patched.get("aso_overlap_requirement")):
                patched["aso_overlap_requirement"] = default_overlap_requirement
            entry_min_overlap = _coerce_positive_int(
                patched.get("minimum_overlap_bp")
                or patched.get("min_overlap_bp")
                or patched.get("min_overlap")
                or patched.get("minimum_overlap")
            )
            if entry_min_overlap is not None:
                patched["minimum_overlap_bp"] = entry_min_overlap
            if default_min_overlap_bp is not None and entry_min_overlap is None:
                patched["minimum_overlap_bp"] = default_min_overlap_bp
            for alias in ("min_overlap_bp", "min_overlap", "minimum_overlap", "overlap_requirement", "tile_overlap_requirement"):
                patched.pop(alias, None)
            if isinstance(patched.get("mirna_binding"), dict):
                patched["mirna_binding"] = dict(patched["mirna_binding"])
                _canonicalize_overlap_keys(patched["mirna_binding"])
                patched["mirna_binding"]["aso_overlap_requirement"] = patched["aso_overlap_requirement"]
            patched_top_level.append(patched)
        top_level = patched_top_level
    if top_level:
        structured_goal["region_constraints"] = top_level
    else:
        structured_goal.pop("region_constraints", None)

    if not isinstance(raw_programs, list):
        return
    for program in raw_programs:
        if not isinstance(program, dict):
            continue
        program_constraints = _normalize_region_constraints(program.get("region_constraints"), context=program)
        if _normalize_region_rows(program.get("region_rows")):
            program_constraints = [
                entry for entry in program_constraints if not _empty_explicit_placeholder(entry)
            ]
        program_overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            program.get("aso_overlap_requirement")
            or program.get("overlap_requirement")
            or program.get("tile_overlap_requirement")
        ) or default_overlap_requirement
        for alias in (
            "aso_overlap_requirement",
            "overlap_requirement",
            "tile_overlap_requirement",
            "min_overlap_bp",
            "min_overlap",
            "minimum_overlap",
            "minimum_overlap_bp",
        ):
            program.pop(alias, None)
        if program_overlap_requirement:
            patched_program_constraints: List[Dict[str, Any]] = []
            for entry in program_constraints:
                if not isinstance(entry, dict):
                    continue
                patched = dict(entry)
                if not overlap_rules._normalize_aso_overlap_requirement(patched.get("aso_overlap_requirement")):
                    patched["aso_overlap_requirement"] = program_overlap_requirement
                entry_min_overlap = _coerce_positive_int(
                    patched.get("minimum_overlap_bp")
                    or patched.get("min_overlap_bp")
                    or patched.get("min_overlap")
                    or patched.get("minimum_overlap")
                )
                if entry_min_overlap is not None:
                    patched["minimum_overlap_bp"] = entry_min_overlap
                if default_min_overlap_bp is not None and entry_min_overlap is None:
                    patched["minimum_overlap_bp"] = default_min_overlap_bp
                for alias in ("min_overlap_bp", "min_overlap", "minimum_overlap", "overlap_requirement", "tile_overlap_requirement"):
                    patched.pop(alias, None)
                if isinstance(patched.get("mirna_binding"), dict):
                    patched["mirna_binding"] = dict(patched["mirna_binding"])
                    _canonicalize_overlap_keys(patched["mirna_binding"])
                    patched["mirna_binding"]["aso_overlap_requirement"] = patched["aso_overlap_requirement"]
                patched_program_constraints.append(patched)
            program_constraints = patched_program_constraints
        if program_constraints:
            program["region_constraints"] = program_constraints
        else:
            program.pop("region_constraints", None)


def _derive_tile_length_from_goal(goal: Optional[Dict[str, Any]], chemistry: Any) -> Optional[int]:
    """Infer the desired tiling length from user constraints or chemistry guidance."""

    def _gather(obj: Optional[Dict[str, Any]], keys: Tuple[str, ...]) -> List[Any]:
        if not isinstance(obj, dict):
            return []
        return [obj.get(key) for key in keys if key in obj]

    candidates: List[Any] = []
    if isinstance(goal, dict):
        candidates.extend(_gather(goal, ("tile_len", "tile_length")))
        candidates.extend(_gather(goal.get("constraints"), ("tile_len", "tile_length", "length_nt", "length", "aso_length")))
        candidates.extend(_gather(goal.get("parameter_constraints"), ("tile_len", "tile_length", "length_nt", "length")))
    if isinstance(chemistry, dict):
        candidates.append(chemistry.get("length"))
        recommendation = chemistry.get("recommendation")
        if isinstance(recommendation, dict):
            candidates.extend(
                _gather(
                    recommendation,
                    ("tile_len", "tile_length", "length", "length_nt", "recommended_length"),
                )
            )
    for value in candidates:
        length = _coerce_positive_int(value)
        if length is not None:
            return length
    return None


def _extract_chemistry_label(value: Any) -> Optional[str]:
    from aso_chemistry import require_native_linkage_identity
    require_native_linkage_identity(value)
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        direct = value.get("CHEMISTRY") or value.get("chemistry") or value.get("profile") or value.get("name")
        if isinstance(direct, str) and direct.strip():
            return direct
        recommendation = value.get("recommendation")
        if isinstance(recommendation, dict):
            return _extract_chemistry_label(recommendation)
    return None


def _normalize_chemistry_label(label: Optional[str], tile_len: Optional[int] = None) -> Optional[str]:
    from aso_chemistry import chemistry_label
    return chemistry_label(label)


def _chemistry_platform_for_label(label: Optional[str]) -> Optional[str]:
    from aso_chemistry import gapmer_architecture, STERIC_SUGARS
    normalized = _normalize_chemistry_label(label)
    if gapmer_architecture(normalized):
        return "gapmer"
    if normalized in STERIC_SUGARS:
        return "steric_blocker"
    return None


def _chemistry_length_for_label(label: Optional[str]) -> Optional[int]:
    from aso_chemistry import gapmer_architecture, STERIC_SUGARS
    normalized = _normalize_chemistry_label(label)
    architecture = gapmer_architecture(normalized)
    if architecture:
        return architecture.length
    if normalized in {*STERIC_SUGARS, "unspecified"}:
        return 20
    return None


def _normalize_requested_chemistry(value: Any) -> Optional[Dict[str, Any]]:
    from aso_chemistry import canonical_chemistry_configuration
    recommendation = canonical_chemistry_configuration(value)
    if not recommendation:
        return None
    payload = {"recommendation": recommendation}
    if isinstance(value, dict) and isinstance(value.get("chemical_requirements"), list):
        payload["chemical_requirements"] = deepcopy(value["chemical_requirements"])
    return payload


def _resolve_gapmer_chemistry(structured_goal: Optional[Dict[str, Any]], tile_len: Optional[int] = None) -> str:
    from aso_chemistry import require_native_linkage_identity
    require_native_linkage_identity(structured_goal, tile_len)
    if not isinstance(structured_goal, dict):
        structured_goal = {}
    if structured_goal.get("chemistry_policy") == "leave_unspecified":
        from aso_agents.pipeline_tools import _unselected_chemistry_payload
        _unselected_chemistry_payload(structured_goal)
        return "unspecified"
    raw_chemistry = structured_goal.get("chemistry")
    chem_label = _extract_chemistry_label(raw_chemistry)
    chem_label = _normalize_chemistry_label(chem_label, tile_len=tile_len)
    if not chem_label:
        constraints = structured_goal.get("constraints")
        if isinstance(constraints, dict):
            raw_chemistry = raw_chemistry or constraints.get("chemistry")
            chem_label = _normalize_chemistry_label(_extract_chemistry_label(raw_chemistry), tile_len=tile_len)
    if chem_label:
        from aso_chemistry import gapmer_architecture, require_modality_chemistry, require_chemistry_length
        if tile_len is not None:
            require_chemistry_length(chem_label, tile_len)
        if gapmer_architecture(chem_label):
            require_modality_chemistry("gapmer", chem_label)
        return chem_label
    if raw_chemistry:
        raise ValueError("Explicit chemistry is unresolved; preserve the request and resolve its architecture before tiling.")
    if tile_len == 16:
        return "3-10-3"
    if tile_len == 20:
        return "5-10-5"
    return "steric-hindrance"


def _variant_in_chemistry_gap(chemistry: str, position_1based: int) -> bool:
    from aso_chemistry import gapmer_architecture
    architecture = gapmer_architecture(chemistry)
    return bool(architecture and architecture.in_gap(position_1based))


def _apply_idt_configuration(aso: str, chemistry: str) -> str:
    """Encode the supported fully phosphorothioate MOE/DNA architectures."""
    if not aso:
        return ""
    from aso_chemistry import encode_idt_oligo
    return encode_idt_oligo(aso, chemistry)


def _format_idt_and_synthesis(seq: str, chemistry: str) -> Tuple[str, str, Optional[str]]:
    if not seq:
        return "", "", None
    synthesis = str(Seq(seq).reverse_complement())
    try:
        idt = _apply_idt_configuration(synthesis, chemistry)
        return idt, synthesis, None
    except Exception as exc:
        return "", synthesis, f"chemistry_failed:{chemistry}:{exc}"


def _coerce_non_negative_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            num = int(round(float(value)))
        except Exception:
            return None
        return num if num >= 0 else None
    text = str(value).strip()
    if not text:
        return None
    word_values = {
        "zero": 0,
        "one": 1,
        "single": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    lowered = text.lower()
    if lowered in word_values:
        return word_values[lowered]
    digits: List[str] = []
    for ch in text.replace(",", ""):
        if ch.isdigit():
            digits.append(ch)
        elif digits:
            break
    if not digits:
        return None
    num = int("".join(digits))
    return num if num >= 0 else None


ALLOW_ALL_HOMOPOLYMER_MAX_RUN = 9_999_999


def _allows_homopolymer_runs(structured_goal: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(structured_goal, dict):
        return False

    def _check(block: Any) -> bool:
        if not isinstance(block, dict):
            return False
        for key in (
            "allow_homopolymer_runs",
            "allow_homopolymers",
            "allow_homopolymer",
            "allow_all_homopolymers",
        ):
            if _coerce_bool(block.get(key)) is True:
                return True
        return False

    if _check(structured_goal):
        return True
    constraints_block = structured_goal.get("constraints")
    if _check(constraints_block):
        return True
    return False


def _apply_allow_all_homopolymers(structured_goal: Optional[Dict[str, Any]], parameter_constraints: Optional[Dict[str, Any]] = None) -> None:
    if not isinstance(structured_goal, dict):
        return
    max_run = ALLOW_ALL_HOMOPOLYMER_MAX_RUN
    per_base_limits = {base: max_run for base in ("A", "C", "G", "T")}

    structured_goal["homopolymer_max_run"] = max_run
    structured_goal["homopolymer_limits"] = per_base_limits
    homo_block = structured_goal.setdefault("homopolymers", {})
    homo_block["per_base_max"] = per_base_limits
    homo_block["max_run"] = max_run
    homo_block["avoid_sequences"] = []

    param_block = structured_goal.get("parameter_constraints")
    if isinstance(param_block, dict):
        param_block["homopolymer_max_run"] = max_run
        param_homo = param_block.setdefault("homopolymers", {})
        param_homo["per_base_max"] = per_base_limits
        param_homo["max_run"] = max_run
        param_homo["avoid_sequences"] = []
        param_block["allow_homopolymer_runs"] = True

    constraints_block = structured_goal.get("constraints")
    if isinstance(constraints_block, dict):
        constraints_block["homopolymer_max_run"] = max_run
        constraints_block["allow_homopolymer_runs"] = True
        constraints_homo = constraints_block.setdefault("homopolymers", {})
        constraints_homo["per_base_max"] = per_base_limits
        constraints_homo["max_run"] = max_run
        constraints_homo["avoid_sequences"] = []

    if isinstance(parameter_constraints, dict):
        parameter_constraints["homopolymer_max_run"] = max_run
        param_homo = parameter_constraints.setdefault("homopolymers", {})
        param_homo["per_base_max"] = per_base_limits
        param_homo["max_run"] = max_run
        param_homo["avoid_sequences"] = []
        parameter_constraints["allow_homopolymer_runs"] = True


def _ensure_homopolymer_constraint(structured_goal: Optional[Dict[str, Any]], user_request: str) -> None:
    """Normalize homopolymer limits without prompting the user."""
    if not isinstance(structured_goal, dict):
        return
    if _allows_homopolymer_runs(structured_goal):
        _apply_allow_all_homopolymers(structured_goal)
        return

    _ = user_request  # reserved for future text-based inference
    bases = ("A", "C", "G", "T")
    inferred_limits: Dict[str, int] = {}
    uniform_limits: List[int] = []

    def _merge_limit(base: str, candidate: Any) -> None:
        limit_val = _coerce_non_negative_int(candidate)
        if limit_val is None:
            return
        current = inferred_limits.get(base)
        if current is None or limit_val < current:
            inferred_limits[base] = limit_val

    def _apply_uniform_limit(candidate: Any) -> None:
        limit_val = _coerce_positive_int(candidate)
        if limit_val is None:
            return
        uniform_limits.append(limit_val)

    def _apply_per_base_limits(per_base: Any) -> None:
        if not isinstance(per_base, dict):
            return
        for base, value in per_base.items():
            base_norm = str(base).strip().upper()
            if base_norm in bases:
                _merge_limit(base_norm, value)

    def _apply_avoid_sequences(seqs: Any) -> None:
        if not isinstance(seqs, list):
            return
        for seq in seqs:
            seq_norm = str(seq).strip().upper()
            if not seq_norm or len(set(seq_norm)) != 1:
                continue
            base = seq_norm[0]
            if base not in bases:
                continue
            run_len = len(seq_norm) - 1
            if run_len > 0:
                _merge_limit(base, run_len)

    # Existing normalized constraints should not override explicit intake constraints.
    # Only fall back to parameter_constraints when no raw constraints block is present.
    param_constraints = structured_goal.get("parameter_constraints")
    has_raw_constraints = isinstance(structured_goal.get("constraints"), dict)
    if not has_raw_constraints and isinstance(param_constraints, dict):
        homo_entry = param_constraints.get("homopolymers")
        if isinstance(homo_entry, dict):
            _apply_uniform_limit(homo_entry.get("max_run"))
            _apply_per_base_limits(homo_entry.get("per_base_max"))
            _apply_avoid_sequences(homo_entry.get("avoid_sequences"))
        _apply_uniform_limit(param_constraints.get("homopolymer_max_run"))

    # Top-level homopolymer hints on the structured goal
    _apply_uniform_limit(structured_goal.get("homopolymer_max_run"))
    homo_top = structured_goal.get("homopolymers")
    if isinstance(homo_top, dict):
        _apply_uniform_limit(homo_top.get("max_run"))
        _apply_per_base_limits(homo_top.get("per_base_max"))
        _apply_avoid_sequences(homo_top.get("avoid_sequences"))

    # Constraint block may also carry homopolymer hints
    constraints_block = structured_goal.get("constraints")
    if isinstance(constraints_block, dict):
        homo_obj = constraints_block.get("homopolymers")
        if isinstance(homo_obj, dict):
            _apply_uniform_limit(homo_obj.get("max_run"))
            _apply_per_base_limits(homo_obj.get("per_base_max"))
            _apply_avoid_sequences(homo_obj.get("avoid_sequences"))
        _apply_uniform_limit(constraints_block.get("homopolymer_max_run"))

    # Fill missing bases with defaults, then apply explicit global caps if present.
    final_limits: Dict[str, int] = {base: DEFAULT_HOMOPOLYMER_LIMIT for base in bases}
    for base, value in inferred_limits.items():
        if base in final_limits:
            final_limits[base] = value

    uniform_limit = min(uniform_limits) if uniform_limits else None
    # Per-base limits are authoritative; only apply a uniform cap when no per-base values were found.
    apply_uniform_cap = uniform_limit is not None and not inferred_limits
    if apply_uniform_cap:
        for base in bases:
            final_limits[base] = min(final_limits[base], uniform_limit)

    if apply_uniform_cap:
        structured_goal["homopolymer_max_run"] = uniform_limit
    else:
        structured_goal.pop("homopolymer_max_run", None)
    structured_goal["homopolymer_limits"] = final_limits

    homo_block = structured_goal.setdefault("homopolymers", {})
    homo_block["per_base_max"] = final_limits
    if apply_uniform_cap:
        homo_block["max_run"] = uniform_limit
    else:
        homo_block.pop("max_run", None)

    param_block = structured_goal.setdefault("parameter_constraints", {})
    homo_param = param_block.setdefault("homopolymers", {})
    homo_param["per_base_max"] = final_limits
    if apply_uniform_cap:
        homo_param["max_run"] = uniform_limit
    else:
        homo_param.pop("max_run", None)

    sources = homo_param.setdefault("sources", [])
    if "inferred_default" not in sources:
        sources.append("inferred_default")


def _ensembl_variant_json(url: str) -> Any:
    """Fetch typed variant evidence from Ensembl with the runtime retry policy."""
    attempts = max(1, _coerce_positive_int(os.environ.get("ENSEMBL_REST_MAX_RETRIES")) or 3)
    timeout = max(5, _coerce_positive_int(os.environ.get("ENSEMBL_REST_TIMEOUT_SECONDS")) or 30)
    last_response: Optional[requests.Response] = None
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            response = requests.get(
                url,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
                timeout=timeout,
                allow_redirects=True,
            )
            last_response = response
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(min(4.0, float(2**attempt)))
            continue
        if response.status_code == 429 or response.status_code >= 500:
            last_error = RuntimeError(f"HTTP {response.status_code}")
            if attempt + 1 < attempts:
                time.sleep(min(4.0, float(2**attempt)))
            continue
        if response.status_code == 404:
            return None
        try:
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            raise EnsemblServiceError(
                f"Ensembl variant lookup failed ({response.status_code}): {exc}",
                retryable=False,
                status_code=response.status_code,
            ) from exc
    status_code = last_response.status_code if last_response is not None else None
    detail = f"HTTP {status_code}" if status_code is not None else str(last_error or "connection failure")
    raise EnsemblServiceError(
        f"Ensembl variant lookup is unavailable after {attempts} attempts: {detail}",
        retryable=True,
        status_code=status_code,
    ) from last_error


def _variant_alleles_from_string(value: Any) -> Tuple[Optional[str], Optional[str]]:
    alleles = [str(item).strip().upper() for item in str(value or "").split("/") if str(item).strip()]
    if len(alleles) < 2:
        return None, None
    return alleles[0], alleles[-1]


def _hgvs_coordinate_kind(notation: Any) -> str:
    _accession, separator, expression = str(notation or "").strip().partition(":")
    if not separator:
        return ""
    coordinate = expression.strip().lower()
    if coordinate.startswith(("c.", "n.", "r.")):
        return "cdna"
    if coordinate.startswith(("g.", "m.")):
        return "genomic"
    if coordinate.startswith("p."):
        return "protein"
    return ""


def _hgvs_coordinate_expression(notation: Any) -> str:
    """Return a bare typed HGVS coordinate without pattern matching."""
    text = str(notation or "").strip()
    if not text:
        return ""
    candidates: List[str] = []
    _prefix, separator, suffix = text.rpartition(":")
    if separator:
        candidates.append(suffix)
    candidates.extend(reversed(text.split()))
    for candidate in candidates:
        coordinate = candidate.strip().strip("()[]{};,")
        if coordinate.lower().startswith(("c.", "n.", "r.", "p.", "g.", "m.")):
            return coordinate
    return ""


def _source_backed_hgvs_query(
    structured_goal: Dict[str, Any],
    patient_variant: Dict[str, Any],
    *,
    species_name: str,
) -> Tuple[str, Dict[str, Any]]:
    """Qualify a bare or gene-qualified HGVS coordinate from source evidence."""
    notation = str(patient_variant.get("notation") or "").strip()
    coordinate = _hgvs_coordinate_expression(notation)
    if not coordinate:
        return notation, {}

    prefix, separator, _suffix = notation.rpartition(":")
    gene_symbol = str(
        patient_variant.get("gene_symbol")
        or structured_goal.get("gene_symbol")
        or ""
    ).strip()
    prefix_is_gene = bool(
        separator
        and gene_symbol
        and prefix.strip().casefold() == gene_symbol.casefold()
    )
    if separator and prefix.strip() and not prefix_is_gene:
        from aso_agents.transcript_mentions import gene_labeled_coordinate
        labeled = gene_labeled_coordinate(structured_goal, patient_variant)
        if labeled is not None:
            return labeled
        return notation, {}

    coordinate_kind = _hgvs_coordinate_kind(f"reference:{coordinate}")
    if coordinate_kind not in {"cdna", "protein"}:
        return "", {
            "status": "unresolved",
            "reason": "patient_variant_hgvs_requires_reference_accession",
        }

    reference = str(
        patient_variant.get("reference_accession")
        or patient_variant.get("transcript_id")
        or ""
    ).strip()
    if not reference:
        lock = structured_goal.get("transcript_lock")
        if isinstance(lock, dict) and str(lock.get("kind") or "").strip() in {
            "explicit_id",
            "reference_accession",
        }:
            reference = str(lock.get("value") or "").strip()
    if reference:
        return f"{reference}:{coordinate}", {
            "status": "resolved",
            "method": "explicit_reference_accession",
            "reference": reference,
        }

    gene_id = str(structured_goal.get("gene_id") or "").strip()
    if gene_id:
        lookup_url = (
            f"https://rest.ensembl.org/lookup/id/{quote(gene_id, safe='_-')}"
            "?expand=1"
        )
    elif gene_symbol:
        lookup_url = (
            "https://rest.ensembl.org/lookup/symbol/"
            f"{quote(species_name, safe='_')}/{quote(gene_symbol, safe='_-')}"
            "?expand=1"
        )
    else:
        return "", {
            "status": "unresolved",
            "reason": "patient_variant_hgvs_gene_identity_missing",
        }
    lookup = _ensembl_variant_json(lookup_url)
    canonical_transcript = (
        str(lookup.get("canonical_transcript") or "").strip().split(".", 1)[0]
        if isinstance(lookup, dict)
        else ""
    )
    if not canonical_transcript:
        return "", {
            "status": "unresolved",
            "reason": "patient_variant_canonical_transcript_unresolved",
            "source_url": lookup_url,
        }
    return f"{canonical_transcript}:{coordinate}", {
        "status": "resolved",
        "method": "ensembl_canonical_transcript",
        "reference": canonical_transcript,
        "source_url": lookup_url,
    }


def _normalize_patient_variant_allele_orientation(patient_variant: Dict[str, Any]) -> str:
    notation_kind = _hgvs_coordinate_kind(patient_variant.get("notation"))
    declared_kind = str(patient_variant.get("kind") or "unknown").strip().lower()
    kind = notation_kind or declared_kind
    if notation_kind:
        patient_variant["kind"] = notation_kind
    if kind not in {"cdna", "genomic"}:
        return kind

    orientation = "genomic" if kind == "genomic" else "transcript"
    patient_variant["allele_orientation"] = orientation
    ref = str(patient_variant.get("ref") or "").strip().upper()
    alt = str(patient_variant.get("alt") or "").strip().upper()
    if kind == "genomic":
        patient_variant["genomic_ref"] = ref
        patient_variant["genomic_alt"] = alt
        return kind

    evidence_by_transcript = patient_variant.get("transcript_consequences")
    evidence_by_transcript = (
        evidence_by_transcript if isinstance(evidence_by_transcript, dict) else {}
    )
    resolved_transcript_id = str(
        patient_variant.get("resolved_transcript_id")
        or patient_variant.get("transcript_id")
        or ""
    ).strip().split(".", 1)[0]
    evidence = evidence_by_transcript.get(resolved_transcript_id)
    if not isinstance(evidence, dict) and len(evidence_by_transcript) == 1:
        evidence = next(iter(evidence_by_transcript.values()))
    strand_value = evidence.get("strand") if isinstance(evidence, dict) else None
    if str(strand_value).strip() in {"-", "-1"}:
        patient_variant["genomic_ref"] = str(Seq(ref).complement()) if ref else ""
        patient_variant["genomic_alt"] = str(Seq(alt).complement()) if alt else ""
    elif strand_value not in (None, ""):
        patient_variant["genomic_ref"] = ref
        patient_variant["genomic_alt"] = alt
    return kind


def _matching_refseq_transcript_from_vep(
    accession: str,
    transcript_ids: List[str],
) -> Optional[Dict[str, Any]]:
    accession_text = str(accession or "").strip()
    if not accession_text:
        return None
    from aso_agents.transcript_mentions import matches_refseq_record
    for transcript_id in transcript_ids:
        tx = str(transcript_id or "").strip().split(".", 1)[0]
        if not tx:
            continue
        url = (
            f"https://rest.ensembl.org/xrefs/id/{quote(tx, safe='_-')}"
            "?external_db=RefSeq_mRNA"
        )
        rows = _ensembl_variant_json(url)
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            if not matches_refseq_record(accession_text, row):
                continue
            return {
                "transcript_id": tx,
                "reference_accession": accession_text,
                "method": "ensembl_vep_refseq_xref",
                "confidence": "high",
                "source_url": url,
                "xref": deepcopy(row),
            }
    return None


def _resolve_patient_variant_context(
    structured_goal: Optional[Dict[str, Any]],
    final_payload: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Resolve one typed sequence-context variant to genomic/transcript evidence."""
    if not isinstance(structured_goal, dict):
        return {}
    patient_variant = structured_goal.get("patient_variant")
    if not isinstance(patient_variant, dict):
        return {}
    _normalize_patient_variant_allele_orientation(patient_variant)
    existing = patient_variant.get("resolution")
    if isinstance(existing, dict) and existing.get("status") == "resolved":
        if isinstance(final_payload, dict):
            final_payload["patient_variant"] = deepcopy(patient_variant)
        return deepcopy(existing)

    species_key = normalize_species(structured_goal.get("species") or "human")
    species_cfg = get_species_config(species_key)
    species_name = str(species_cfg.ensembl_species)
    notation = str(patient_variant.get("notation") or "").strip()
    kind = _normalize_patient_variant_allele_orientation(patient_variant)
    chrom = str(patient_variant.get("chr") or "").strip()
    position = _coerce_positive_int(patient_variant.get("pos"))
    ref = str(patient_variant.get("ref") or "").strip().upper()
    alt = str(patient_variant.get("alt") or patient_variant.get("target_allele") or "").strip().upper()

    hgvs_query_resolution: Dict[str, Any] = {}
    if kind == "genomic" and chrom and position is not None and alt:
        chrom_short, _chrom_pref = _normalize_chromosome_label(chrom)
        region_chrom = chrom_short or chrom
        region = f"{region_chrom}:{position}-{position}:1"
        url = (
            f"https://rest.ensembl.org/vep/{quote(species_name, safe='_')}/region/"
            f"{quote(region, safe=':-_')}/{quote(alt, safe='')}"
        )
    elif notation:
        hgvs_query, hgvs_query_resolution = _source_backed_hgvs_query(
            structured_goal,
            patient_variant,
            species_name=species_name,
        )
        if not hgvs_query:
            return {
                "status": "unresolved",
                "reason": str(
                    hgvs_query_resolution.get("reason")
                    or "patient_variant_hgvs_reference_unresolved"
                ),
                "hgvs_query_resolution": hgvs_query_resolution,
            }
        url = (
            f"https://rest.ensembl.org/vep/{quote(species_name, safe='_')}/hgvs/"
            f"{quote(hgvs_query, safe=':._-')}"
        )
    else:
        return {"status": "unresolved", "reason": "patient_variant_identity_incomplete"}

    try:
        response = _ensembl_variant_json(url)
    except EnsemblServiceError as exc:
        status_code = getattr(exc, "status_code", None)
        if (
            isinstance(status_code, int)
            and 400 <= status_code < 500
            and status_code != 429
        ):
            return {
                "status": "unresolved",
                "reason": "patient_variant_not_resolved_by_ensembl_vep",
                "source_url": url,
            }
        raise
    records = response if isinstance(response, list) else []
    record = records[0] if records and isinstance(records[0], dict) else None
    if not isinstance(record, dict):
        return {
            "status": "unresolved",
            "reason": "patient_variant_not_resolved_by_ensembl_vep",
            "source_url": url,
        }

    resolved_ref, resolved_alt = _variant_alleles_from_string(record.get("allele_string"))
    if ref and resolved_ref and ref != resolved_ref:
        return {
            "status": "conflict",
            "reason": "patient_variant_reference_allele_conflicts_with_ensembl",
            "expected_ref": ref,
            "resolved_ref": resolved_ref,
            "source_url": url,
        }
    if alt and resolved_alt and alt != resolved_alt:
        return {
            "status": "conflict",
            "reason": "patient_variant_target_allele_conflicts_with_ensembl",
            "expected_alt": alt,
            "resolved_alt": resolved_alt,
            "source_url": url,
        }
    ref = ref or str(resolved_ref or "").upper()
    alt = alt or str(resolved_alt or "").upper()

    consequences = [
        item
        for item in (record.get("transcript_consequences") or [])
        if isinstance(item, dict)
    ]
    requested_gene = str(
        patient_variant.get("gene_symbol") or structured_goal.get("gene_symbol") or ""
    ).strip()
    gene_consequences = [
        item
        for item in consequences
        if not requested_gene
        or str(item.get("gene_symbol") or "").strip().upper() == requested_gene.upper()
    ]
    protein_coding = [
        item
        for item in gene_consequences
        if str(item.get("biotype") or "").strip().lower() == "protein_coding"
    ]
    if protein_coding:
        gene_consequences = protein_coding

    gene_pairs = {
        (
            str(item.get("gene_id") or "").strip(),
            str(item.get("gene_symbol") or "").strip(),
        )
        for item in gene_consequences
        if str(item.get("gene_id") or "").strip()
        and str(item.get("gene_symbol") or "").strip()
    }
    if len(gene_pairs) != 1:
        return {
            "status": "unresolved",
            "reason": "patient_variant_gene_mapping_ambiguous",
            "candidate_genes": [
                {"gene_id": gene_id, "gene_symbol": gene_symbol}
                for gene_id, gene_symbol in sorted(gene_pairs)
            ],
            "source_url": url,
        }
    gene_id, gene_symbol = next(iter(gene_pairs))

    resolved_chrom = str(record.get("seq_region_name") or chrom).strip()
    resolved_position = _coerce_positive_int(record.get("start")) or position
    assembly = str(record.get("assembly_name") or patient_variant.get("genome_build") or "").strip()
    transcript_evidence: Dict[str, Dict[str, Any]] = {}
    transcript_ids: List[str] = []
    for item in gene_consequences:
        transcript_id = str(item.get("transcript_id") or "").strip().split(".", 1)[0]
        if not transcript_id:
            continue
        if transcript_id not in transcript_ids:
            transcript_ids.append(transcript_id)
        transcript_evidence[transcript_id] = {
            key: deepcopy(item.get(key))
            for key in (
                "amino_acids",
                "biotype",
                "cdna_end",
                "cdna_start",
                "cds_end",
                "cds_start",
                "codons",
                "consequence_terms",
                "gene_id",
                "gene_symbol",
                "protein_end",
                "protein_start",
                "strand",
                "transcript_id",
                "variant_allele",
            )
            if item.get(key) not in (None, "", [], {})
        }

    from aso_agents.transcript_mentions import annotation_reference, consequence_for_coordinate, unique_reference
    coordinate_reference = annotation_reference(notation)
    if hgvs_query_resolution.get("method") == "separate_gene_label":
        coordinate_reference = hgvs_query_resolution["reference"]
    reference_accession = str(patient_variant.get("reference_accession") or "").strip()
    if _looks_like_refseq_transcript_accession(coordinate_reference):
        reference_accession = unique_reference([coordinate_reference, reference_accession or coordinate_reference])
        if not reference_accession:
            return {"status": "unresolved", "reason": "patient_variant_transcript_mapping_unresolved",
                    "source_url": url}
    if not reference_accession and not coordinate_reference:
        lock = structured_goal.get("transcript_lock")
        if isinstance(lock, dict) and str(lock.get("kind") or "").strip() == "reference_accession":
            reference_accession = str(lock.get("value") or "").strip()
    accession_resolution = (
        _matching_refseq_transcript_from_vep(reference_accession, transcript_ids)
        if reference_accession
        else None
    )
    coordinate_resolution = {}
    if _looks_like_ensembl_transcript_accession(coordinate_reference):
        coordinate_resolution = consequence_for_coordinate(coordinate_reference, transcript_evidence)
        if not coordinate_resolution:
            return {"status": "unresolved", "reason": "patient_variant_transcript_mapping_unresolved",
                    "source_url": url}
    preferred_transcript_id = coordinate_resolution.get("transcript_id", "")
    if isinstance(accession_resolution, dict):
        resolved_transcript_id = str(accession_resolution.get("transcript_id") or "").strip()
        if resolved_transcript_id:
            if preferred_transcript_id and resolved_transcript_id.split(".", 1)[0] != preferred_transcript_id:
                return {"status": "unresolved", "reason": "patient_variant_transcript_mapping_unresolved",
                        "source_url": url}
            preferred_transcript_id = resolved_transcript_id.split(".", 1)[0]
            # Resolution supplies an alias for variant coordinates. Preserve
            # the requested reference/version used by programs and file bindings.
            # Its authoritative alias remains in patient_variant.resolution.
            patient_variant["reference_accession"] = reference_accession
            patient_variant["transcript_id"] = resolved_transcript_id

    # The requested design reference and the variant can concern different
    # transcripts. Never substitute a design or canonical ID for a failed mapping.
    if not preferred_transcript_id and not coordinate_reference:
        transcript_lock = structured_goal.get("transcript_lock")
        if isinstance(transcript_lock, dict):
            lock_kind = str(transcript_lock.get("kind") or "").strip().lower()
            lock_value = str(transcript_lock.get("value") or "").strip().split(".", 1)[0]
            if lock_kind == "explicit_id" and lock_value in transcript_evidence:
                preferred_transcript_id = lock_value

    canonical_resolution: Dict[str, Any] = {}
    if not preferred_transcript_id and not coordinate_reference:
        canonical_url = (
            f"https://rest.ensembl.org/lookup/id/{quote(gene_id, safe='_-')}"
        )
        canonical_payload = _ensembl_variant_json(canonical_url)
        if isinstance(canonical_payload, dict):
            canonical_id = str(
                canonical_payload.get("canonical_transcript") or ""
            ).strip().split(".", 1)[0]
            if canonical_id in transcript_evidence:
                preferred_transcript_id = canonical_id
                canonical_resolution = {
                    "transcript_id": canonical_id,
                    "method": "ensembl_canonical_transcript",
                    "confidence": "high",
                    "source_url": canonical_url,
                }

    if preferred_transcript_id and preferred_transcript_id in transcript_evidence:
        transcript_evidence = {
            preferred_transcript_id: transcript_evidence[preferred_transcript_id]
        }
        patient_variant["resolved_transcript_id"] = preferred_transcript_id
    else:
        return {
            "status": "unresolved",
            "reason": "patient_variant_transcript_mapping_unresolved",
            "source_url": url,
        }

    chrom_short, chrom_pref = _normalize_chromosome_label(resolved_chrom)
    patient_variant["chr"] = chrom_pref or chrom_short or resolved_chrom
    if resolved_position is not None:
        patient_variant["pos"] = int(resolved_position)
    patient_variant["ref"] = ref
    patient_variant["alt"] = alt
    patient_variant["target_allele"] = str(
        patient_variant.get("target_allele") or alt
    ).strip().upper()
    patient_variant["non_target_allele"] = str(
        patient_variant.get("non_target_allele") or ref
    ).strip().upper()
    patient_variant["gene_symbol"] = gene_symbol
    patient_variant["genome_build"] = assembly
    patient_variant["transcript_consequences"] = transcript_evidence
    _normalize_patient_variant_allele_orientation(patient_variant)
    resolution = {
        "status": "resolved",
        "source": "ensembl_vep",
        "source_url": url,
        "assembly_name": assembly,
        "gene_id": gene_id,
        "gene_symbol": gene_symbol,
        "chrom": patient_variant.get("chr"),
        "pos": patient_variant.get("pos"),
        "transcript_count": len(transcript_evidence),
        "resolved_transcript_id": preferred_transcript_id,
    }
    if hgvs_query_resolution:
        resolution["hgvs_query_resolution"] = deepcopy(hgvs_query_resolution)
    if isinstance(accession_resolution, dict):
        resolution["reference_accession_resolution"] = deepcopy(accession_resolution)
    if coordinate_resolution:
        resolution["transcript_resolution"] = coordinate_resolution
    elif canonical_resolution:
        resolution["transcript_resolution"] = deepcopy(canonical_resolution)
    patient_variant["resolution"] = resolution
    structured_goal["patient_variant"] = patient_variant
    structured_goal["gene_id"] = gene_id
    structured_goal["gene_symbol"] = gene_symbol
    if isinstance(final_payload, dict):
        final_payload["patient_variant"] = deepcopy(patient_variant)
        final_payload["gene_id"] = gene_id
        final_payload["gene_symbol"] = gene_symbol
        if isinstance(accession_resolution, dict) and structured_goal.get("transcript_lock"):
            final_payload["transcript_policy"] = structured_goal.get("transcript_policy")
            final_payload["transcript_lock"] = deepcopy(structured_goal.get("transcript_lock"))
    return deepcopy(resolution)


def _confidence_requires_confirmation(confidence: Optional[str]) -> bool:
    if confidence is None:
        return True
    normalized = str(confidence).strip().lower()
    if not normalized:
        return True
    return normalized in program_rules.LOW_CONFIDENCE_LEVELS


def _transcript_match_requires_confirmation(
    *,
    method: Optional[str],
    confidence: Optional[str],
    explicit_flag: Any = None,
) -> bool:
    if explicit_flag is not None:
        return bool(explicit_flag)
    normalized_method = str(method or "").strip().lower()
    if normalized_method in {"direct_id", "user_provided", "preseeded", "interactive"}:
        return False
    if normalized_method in {"web_search", "web_search_primary", "web_search_cited", "uncited_model_proposal",
                             "llm_web_search", "fallback", "override"}:
        return True
    return _confidence_requires_confirmation(confidence)


_ENSEMBL_GENE_RE = re.compile(r"^ENS[A-Z]*G\d+(?:\.\d+)?$", re.IGNORECASE)


def _looks_like_ensembl_gene_id(value: str) -> bool:
    return bool(_ENSEMBL_GENE_RE.match(value.strip()))


def _normalize_ensembl_gene_id(value: str) -> str:
    return value.strip().split(".", 1)[0]


def _strip_ensembl_version(value: Optional[str]) -> str:
    if not value:
        return ""
    return str(value).strip().split(".", 1)[0]


def _resolve_gene_id(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    *,
    allow_interactive: bool = True,
) -> Optional[str]:
    gene_symbol = structured_goal.get("gene_symbol")
    if not gene_symbol:
        return None
    species = normalize_species(structured_goal.get("species"))
    structured_goal["species"] = species

    def _first_cached_gene_id() -> Optional[str]:
        candidates: List[Any] = [
            structured_goal.get("gene_id"),
            final_payload.get("gene_id"),
        ]
        for resolution_payload in (
            structured_goal.get("gene_id_resolution"),
            final_payload.get("gene_id_resolution"),
        ):
            if isinstance(resolution_payload, dict):
                candidates.append(resolution_payload.get("gene_id"))
                candidates.append(resolution_payload.get("candidate_gene_id"))
        for value in candidates:
            if not isinstance(value, str) or not value.strip():
                continue
            normalized = _normalize_ensembl_gene_id(value)
            if _looks_like_ensembl_gene_id(normalized):
                return normalized
        return None

    def _cached_resolution_metadata() -> Dict[str, Any]:
        for resolution_payload in (
            structured_goal.get("gene_id_resolution"),
            final_payload.get("gene_id_resolution"),
        ):
            if isinstance(resolution_payload, dict):
                return deepcopy(resolution_payload)
        return {}

    existing_gene_id = _first_cached_gene_id()
    candidate_payload: Optional[Dict[str, Any]] = None
    candidate_gene_id: Optional[str] = None
    symbol_override = False
    resolution_method = None

    if isinstance(existing_gene_id, str) and existing_gene_id.strip():
        candidate_gene_id = _normalize_ensembl_gene_id(existing_gene_id)
        cached_resolution = _cached_resolution_metadata()
        candidate_payload = {
            "gene_id": candidate_gene_id,
            "display_name": cached_resolution.get("display_name")
            or cached_resolution.get("gene_symbol_resolved")
            or final_payload.get("gene_symbol")
            or structured_goal.get("gene_symbol"),
            "description": cached_resolution.get("description"),
        }
        resolution_method = "cached_gene_id"
    elif _looks_like_ensembl_gene_id(str(gene_symbol)):
        candidate_gene_id = _normalize_ensembl_gene_id(str(gene_symbol))
        candidate_payload = lookup_gene_by_id(candidate_gene_id)
        symbol_override = True
        resolution_method = "symbol_was_gene_id"
    else:
        candidate_payload = lookup_gene_id(str(gene_symbol), species=species)
        if not candidate_payload or candidate_payload.get("error") or not candidate_payload.get("gene_id"):
            from aso_agents.reference_decisions import resolve_gene_label
            candidate_payload = resolve_gene_label(str(gene_symbol), species, lookup_gene_id)
            symbol_override = bool(candidate_payload.get("gene_id"))
        candidate_gene_id = candidate_payload.get("gene_id") if isinstance(candidate_payload, dict) else None
        resolution_method = (
            candidate_payload.get("resolution_source")
            if isinstance(candidate_payload, dict) and candidate_payload.get("resolution_source")
            else "symbol_lookup"
        )

    if not candidate_payload or candidate_payload.get("error") or not candidate_gene_id:
        err = candidate_payload.get("error") if isinstance(candidate_payload, dict) else "unknown_error"
        print(f"[warn] Unable to resolve Ensembl gene ID for {gene_symbol!r}: {err}")
        return None

    def _display_gene(payload: Dict[str, Any]) -> None:
        display_name = payload.get("display_name") or payload.get("gene_symbol") or ""
        description = payload.get("description") or ""
        print(f"\nResolved gene '{gene_symbol}' -> Ensembl gene ID {candidate_gene_id}")
        if display_name:
            print(f"  Name: {display_name}")
        if description:
            print(f"  Description: {description}")

    selected_payload = candidate_payload
    selected_gene_id = candidate_gene_id
    user_override = False

    if allow_interactive:
        _display_gene(candidate_payload)
        while True:
            response = input("Use this gene ID? [Y/other/skip]: ").strip().lower()
            if not response or response in {"y", "yes"}:
                break
            if response in {"skip", "omit"}:
                print("[info] Skipping gene ID confirmation; continuing without a locked Ensembl gene ID.")
                return None
            if response in {"other", "list", "choose", "pick"}:
                response = input("Enter Ensembl gene ID (ENSG...): ").strip()
            if not response:
                continue
            candidate_id = _normalize_ensembl_gene_id(response)
            if not _looks_like_ensembl_gene_id(candidate_id):
                print("Please enter a valid Ensembl gene ID (e.g., ENSG...).")
                continue
            override_payload = lookup_gene_by_id(candidate_id)
            if override_payload.get("error"):
                print(f"Gene ID lookup failed: {override_payload.get('error')}")
                continue
            selected_gene_id = candidate_id
            selected_payload = override_payload
            symbol_override = True
            user_override = True
            break

    if symbol_override:
        resolved_symbol = selected_payload.get("display_name")
        if resolved_symbol and resolved_symbol != gene_symbol:
            structured_goal["gene_symbol"] = resolved_symbol

    structured_goal["gene_id"] = selected_gene_id
    final_payload["gene_id"] = selected_gene_id
    if user_override:
        resolution_method = "user_override"
    resolution_info = {
        "gene_symbol_input": gene_symbol,
        "gene_symbol_resolved": structured_goal.get("gene_symbol") or gene_symbol,
        "gene_id": selected_gene_id,
        "method": resolution_method,
        "symbol_override": symbol_override,
        "display_name": selected_payload.get("display_name") if isinstance(selected_payload, dict) else None,
        "description": selected_payload.get("description") if isinstance(selected_payload, dict) else None,
        "label_resolution": selected_payload.get("label_resolution"),
    }
    if candidate_gene_id and candidate_gene_id != selected_gene_id:
        resolution_info["candidate_gene_id"] = candidate_gene_id
    structured_goal["gene_id_resolution"] = resolution_info
    final_payload["gene_id_resolution"] = resolution_info
    return selected_gene_id


def _find_transcript_by_id(
    transcripts: List[Dict[str, Any]],
    candidate_id: str,
) -> Optional[Dict[str, Any]]:
    if not candidate_id:
        return None
    base = candidate_id.split(".", 1)[0]
    for tx in transcripts:
        tid = tx.get("id") or ""
        if not tid:
            continue
        tid_base = tid.split(".", 1)[0]
        if (tid == candidate_id or tid_base == base) and _source_identifier_matches(tx, candidate_id):
            return tx
    return None


def _prompt_transcript_choice(
    isoform_label: str,
    transcripts: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    ranked = sorted(transcripts, key=lambda t: html_report._match_score(isoform_label, t), reverse=True)
    top_candidates = ranked if ranked else []

    print("\n============================================================")
    print(f"Isoform: {isoform_label}")
    if top_candidates:
        print(f"Transcript options ({len(top_candidates)} total; ranked by heuristic):")
        for idx, t in enumerate(top_candidates, 1):
            display = t.get("display_name") or "(no display name)"
            desc = t.get("description") or ""
            print(
                f"  [{idx}] {t['id']} | exons={t.get('exon_count')} length={t.get('length')} | {display}"
            )
            if desc:
                print(f"       desc: {desc}")
    else:
        print("No transcripts available to display.")

    print("Type 'back' to return to the previous prompt.")

    while True:
        choice = input("Select transcript (number/id) [default 1]: ").strip()
        lowered = choice.lower()
        if lowered in {"back", "return", "prev", "previous"}:
            return None, "back"
        if not choice:
            if top_candidates:
                return top_candidates[0], None
            continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(top_candidates):
                return top_candidates[idx - 1], None
            print("Invalid number; try again.")
            continue
        candidate = _find_transcript_by_id(transcripts, choice)
        if candidate:
            return candidate, None
        if re.match(r"^enst\d+(?:\.\d+)?$", choice, re.IGNORECASE):
            print(
                "Transcript ID not in the gene's transcript list; type 'back' to return or choose from suggestions."
            )
        else:
            print("Unrecognized transcript ID; try again.")


def _fetch_transcript_structure(transcript_id: str) -> Dict[str, Any]:
    try:
        result = get_transcript_structure(transcript_id)
    except EnsemblServiceError:
        raise
    except Exception as exc:  # pragma: no cover - network
        raise RuntimeError(f"Failed to fetch transcript structure for {transcript_id}: {exc}")
    if isinstance(result, dict) and result.get("error"):
        raise RuntimeError(result.get("error"))
    return result


def _extract_splice_sites(structure: Dict[str, Any]) -> List[Dict[str, Any]]:
    exons = structure.get("exons_tx") or []
    strand = int(structure.get("strand", 1))
    chrom = structure.get("seq_region_name")
    strand_char = "+" if strand == 1 else "-"
    sites: List[Dict[str, Any]] = []
    for exon in exons:
        try:
            exon_index = int(exon.get("index"))
            start_bp = int(exon.get("start"))
            end_bp = int(exon.get("end"))
        except Exception:
            continue

        contains_coding = bool(exon.get("contains_coding"))
        force_splice_sites = bool(exon.get("force_splice_sites"))
        coding_start_gen = exon.get("coding_start_genomic")
        coding_end_gen = exon.get("coding_end_genomic")

        if not contains_coding and not force_splice_sites:
            continue

        if strand == 1:
            acceptor_pos = start_bp
            donor_pos = end_bp
        else:
            acceptor_pos = end_bp
            donor_pos = start_bp

        acceptor_plan_ok = True
        donor_plan_ok = True
        if contains_coding:
            # Genomic CDS bounds are ordered low to high on either strand.
            # Check each physical splice boundary against those bounds; the
            # acceptor is the high end of a negative-strand exon.
            def within_coding_bounds(position: int) -> bool:
                return (
                    (coding_start_gen is None or position >= coding_start_gen)
                    and (coding_end_gen is None or position <= coding_end_gen)
                )

            acceptor_plan_ok = within_coding_bounds(acceptor_pos)
            donor_plan_ok = within_coding_bounds(donor_pos)

        sites.append({
            "exon_index": exon_index,
            "chrom": chrom,
            "strand": strand_char,
            "acceptor": acceptor_pos,
            "donor": donor_pos,
            "acceptor_plan_ok": acceptor_plan_ok,
            "donor_plan_ok": donor_plan_ok,
            "coding": contains_coding,
            "force_splice_sites": force_splice_sites,
        })
    return sites


def _resolve_explicit_desired_delta(structured_goal: Dict[str, Any], target: Dict[str, Any]) -> Optional[str]:
    # Typed targets carry their own direction contract. Missing or inconsistent
    # values remain for validation on the original request, never a default.
    if str(target.get("objective_type") or "").strip():
        if evaluation_target_direction_issues(target):
            return None
        return str(target.get("desired_delta") or "").strip().lower() or None
    raw = target.get("desired_delta")
    if isinstance(raw, str):
        delta = raw.strip().lower()
        if delta in {"increase", "decrease"}:
            return delta
    desired_effect = (structured_goal.get("desired_effect") or "").strip().lower()
    if desired_effect == "skipping":
        return "decrease"
    if desired_effect == "inclusion":
        return "increase"
    return None


def _infer_explicit_target_delta_from_goal(structured_goal: Dict[str, Any], target: Dict[str, Any]) -> Optional[str]:
    delta = _resolve_explicit_desired_delta(structured_goal, target)
    if delta is not None or str(target.get("objective_type") or "").strip():
        return delta

    target_transcript = _normalize_transcript_id(target.get("transcript_id") or target.get("isoform_label"))
    target_label = str(target.get("isoform_label") or target.get("transcript_id") or "").strip().lower()
    objectives = structured_goal.get("splice_isoform_objectives")
    if not isinstance(objectives, list):
        objectives = []
    for objective in objectives:
        if not isinstance(objective, dict):
            continue
        objective_transcript = _normalize_transcript_id(
            objective.get("transcript_id") or objective.get("isoform_label")
        )
        objective_label = str(objective.get("isoform_label") or objective.get("transcript_id") or "").strip().lower()
        if target_transcript and objective_transcript and target_transcript != objective_transcript:
            continue
        if target_label and objective_label and target_label != objective_label and not (target_transcript and objective_transcript):
            continue
        raw_direction = str(objective.get("desired_abundance") or "").strip().lower()
        if raw_direction in {"increase", "decrease"}:
            return raw_direction
    return None


def _evaluation_targets_to_explicit_splice_targets(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not _evaluation_targets_are_splice_scoped(structured_goal):
        return []
    raw_targets = structured_goal.get("evaluation_targets")
    candidates = raw_targets if isinstance(raw_targets, list) else [raw_targets] if isinstance(raw_targets, dict) else []
    explicit_targets: List[Dict[str, Any]] = []
    seen: Set[Tuple[Any, ...]] = set()
    for item in candidates:
        if not isinstance(item, dict):
            continue
        # Only a complete exon can supply boundaries for a reconstructed exon
        # model. Typed sites/windows remain identity or region evidence. Keep
        # legacy untyped explicit spans compatible with the original contract.
        target_type = str(item.get("target_type") or "").strip().lower()
        if target_type and target_type != "exon":
            continue
        chrom = str(item.get("chrom") or "").strip()
        start = _coerce_positive_int(item.get("start"))
        end = _coerce_positive_int(item.get("end"))
        if not chrom or start is None or end is None or start == end:
            continue
        transcript_id = str(item.get("transcript_id") or "").strip()
        isoform_label = str(item.get("isoform_label") or transcript_id or "").strip()
        strand = _strand_char(item.get("strand") or structured_goal.get("strand") or "+", default="+")
        metadata = explicit_target_metadata(item)
        desired_delta = _infer_explicit_target_delta_from_goal(structured_goal, item)
        # One span may be requested for distinct reasons or in different references.
        key = (chrom, min(start, end), max(start, end), strand, isoform_label,
               tuple(metadata.items()), desired_delta)
        if key in seen:
            continue
        seen.add(key)
        target: Dict[str, Any] = {
            "chrom": chrom,
            "start": min(start, end),
            "end": max(start, end),
            "strand": strand,
            "source": "evaluation_targets",
            **metadata,
        }
        if isoform_label:
            target["isoform_label"] = isoform_label
        label = str(item.get("label") or item.get("name") or "").strip()
        if label:
            target["label"] = label
        requested_exon = item.get("exon_label")
        if requested_exon not in (None, "", [], {}):
            target["requested_exon_label"] = requested_exon
        if desired_delta in {"increase", "decrease"}:
            target["desired_delta"] = desired_delta
        explicit_targets.append(target)
    return explicit_targets


def _evaluation_targets_are_splice_scoped(structured_goal: Dict[str, Any]) -> bool:
    """Return whether evaluation targets define splice execution rather than binding."""

    if not isinstance(structured_goal, dict):
        return False
    if canonical_gapmer_programs_exclude_splicing(structured_goal):
        return False
    if str(structured_goal.get("intent") or "").strip().lower() == "splice_modulation":
        return True
    if structured_goal.get("run_splice_router") is True or structured_goal.get("run_splice_eval") is True:
        return True
    for field in ("splice_isoform_objectives", "site_direction_hints"):
        if isinstance(structured_goal.get(field), list) and structured_goal[field]:
            return True
    splice_objective = structured_goal.get("splice_objective")
    if isinstance(splice_objective, dict) and splice_objective:
        return True
    for program in structured_goal.get("design_programs") or []:
        if not isinstance(program, dict):
            continue
        if str(program.get("intent") or "").strip().lower() == "splice_modulation":
            return True
        if program.get("run_splice_router") is True or program.get("run_splice_eval") is True:
            return True
        if str(program.get("desired_effect") or "").strip().lower() in {
            "inclusion",
            "skipping",
        }:
            return True
    for target in structured_goal.get("evaluation_targets") or []:
        if not isinstance(target, dict):
            continue
        if str(target.get("desired_effect") or "").strip().lower() in {
            "inclusion",
            "skipping",
        }:
            return True
        if str(target.get("site_kind") or "").strip().lower() in {
            "acceptor",
            "donor",
            "both",
        }:
            return True
    return False


def _find_transcript_exon_by_index(
    iso_entry: Optional[Dict[str, Any]],
    exon_label: Optional[int],
) -> Optional[Dict[str, Any]]:
    if not isinstance(iso_entry, dict) or not isinstance(exon_label, int):
        return None
    exons = iso_entry.get("exons_tx")
    if not isinstance(exons, list):
        return None
    for exon in exons:
        if not isinstance(exon, dict):
            continue
        try:
            exon_idx = int(exon.get("index"))
        except Exception:
            continue
        if exon_idx == exon_label:
            return exon
    return None


def _match_explicit_target_to_exon(
    target: Dict[str, Any],
    iso_entry: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(target, dict) or not isinstance(iso_entry, dict):
        return None
    target_start = _coerce_positive_int(target.get("start"))
    target_end = _coerce_positive_int(target.get("end"))
    if target_start is None or target_end is None:
        return None
    span_start = min(target_start, target_end)
    span_end = max(target_start, target_end)
    target_chrom_raw = target.get("chrom") or iso_entry.get("chrom") or iso_entry.get("seq_region_name")
    target_chrom_short, target_chrom_norm = _normalize_chromosome_label(target_chrom_raw)
    target_chrom = target_chrom_norm or target_chrom_short or target_chrom_raw

    best_match: Optional[Dict[str, Any]] = None
    best_score: Optional[Tuple[int, int, int, int]] = None
    for exon in iso_entry.get("exons_tx") or []:
        if not isinstance(exon, dict):
            continue
        try:
            exon_idx = int(exon.get("index"))
            exon_start = int(exon.get("start"))
            exon_end = int(exon.get("end"))
        except Exception:
            continue
        exon_span_start = min(exon_start, exon_end)
        exon_span_end = max(exon_start, exon_end)
        exon_chrom_raw = exon.get("seq_region_name") or iso_entry.get("chrom") or iso_entry.get("seq_region_name")
        exon_chrom_short, exon_chrom_norm = _normalize_chromosome_label(exon_chrom_raw)
        exon_chrom = exon_chrom_norm or exon_chrom_short or exon_chrom_raw
        if target_chrom and exon_chrom and str(target_chrom) != str(exon_chrom):
            continue

        overlap_start = max(span_start, exon_span_start)
        overlap_end = min(span_end, exon_span_end)
        overlap_bp = overlap_end - overlap_start + 1
        if overlap_bp <= 0:
            continue

        exact_boundary_match = int(span_start == exon_span_start and span_end == exon_span_end)
        boundary_delta = abs(span_start - exon_span_start) + abs(span_end - exon_span_end)
        exon_span_len = exon_span_end - exon_span_start + 1
        score = (
            exact_boundary_match,
            overlap_bp,
            -boundary_delta,
            -abs(exon_span_len - (span_end - span_start + 1)),
        )
        if best_score is None or score > best_score:
            best_score = score
            best_match = {
                "exon_label": exon_idx,
                "mapped_start": exon_span_start,
                "mapped_end": exon_span_end,
                "chrom": exon_chrom,
                "mapping_mode": "transcript_exon_overlap",
            }
    return best_match


def _explicit_target_effective_span(target: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    mapped_start = _coerce_positive_int(target.get("mapped_start"))
    mapped_end = _coerce_positive_int(target.get("mapped_end"))
    if mapped_start is not None and mapped_end is not None:
        return min(mapped_start, mapped_end), max(mapped_start, mapped_end)
    start = _coerce_positive_int(target.get("start"))
    end = _coerce_positive_int(target.get("end"))
    if start is None or end is None:
        return None, None
    return min(start, end), max(start, end)


def _opposite_splice_direction(direction: Optional[str]) -> Optional[str]:
    normalized = str(direction or "").strip().lower()
    if normalized == "increase":
        return "decrease"
    if normalized == "decrease":
        return "increase"
    return None


def _explicit_target_base_isoform_label(
    target: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    default_isoform_label: Optional[str],
) -> Optional[str]:
    if not isinstance(target, dict) or not isinstance(isoform_transcripts, dict):
        return default_isoform_label
    if "reference_exon_index" in target:
        match = verified_reference_exon(target, isoform_transcripts)
        return match[0] if match else None
    for key in ("base_isoform_label", "original_isoform_label"):
        label = str(target.get(key) or "").strip()
        if label and label in isoform_transcripts:
            return label
    iso_label = str(target.get("isoform_label") or "").strip()
    if iso_label:
        entry = isoform_transcripts.get(iso_label)
        if isinstance(entry, dict):
            metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
            base_label = str(metadata.get("base_isoform_label") or "").strip()
            if base_label and base_label in isoform_transcripts:
                return base_label
            return iso_label
    return default_isoform_label


def _build_modified_explicit_target_transcript(
    *,
    base_label: str,
    base_entry: Dict[str, Any],
    modified_label: str,
    targets: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, Any]]]:
    from aso_agents.explicit_target_identity import bind_target_to_reference
    for target in targets:
        bind_target_to_reference(target, base_entry)
    base_exons = deepcopy(base_entry.get("exons_tx") or [])
    try:
        exons_sorted = sorted(base_exons, key=lambda exon: int(exon.get("index") or 0))
    except Exception:
        exons_sorted = base_exons
    strand_char = _strand_char(
        base_entry.get("strand")
        if base_entry.get("strand") is not None
        else (base_entry.get("metadata") or {}).get("strand"),
        default="+",
    )
    chrom_raw = base_entry.get("chrom") or (base_entry.get("metadata") or {}).get("seq_region_name")
    chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
    chrom_value = chrom_norm or chrom_short or chrom_raw

    target_descriptors: List[Dict[str, Any]] = []
    removed_positions: Set[int] = set()
    for order_idx, raw_target in enumerate(targets):
        if not isinstance(raw_target, dict):
            continue
        span_start = _coerce_positive_int(raw_target.get("start"))
        span_end = _coerce_positive_int(raw_target.get("end"))
        if span_start is None or span_end is None:
            continue
        span_left = min(span_start, span_end)
        span_right = max(span_start, span_end)
        overlap_positions: List[int] = []
        overlap_exon_indices: List[int] = []
        for pos, exon in enumerate(exons_sorted):
            if not isinstance(exon, dict):
                continue
            try:
                exon_start = int(exon.get("start"))
                exon_end = int(exon.get("end"))
            except Exception:
                continue
            exon_left = min(exon_start, exon_end)
            exon_right = max(exon_start, exon_end)
            if exon_right < span_left or exon_left > span_right:
                continue
            overlap_positions.append(pos)
            try:
                overlap_exon_indices.append(int(exon.get("index")))
            except Exception:
                continue
        if overlap_positions:
            insert_order = min(overlap_positions)
            removed_positions.update(overlap_positions)
        else:
            if strand_char == "+":
                insert_order = sum(
                    1
                    for exon in exons_sorted
                    if isinstance(exon, dict)
                    and _coerce_positive_int(exon.get("end")) is not None
                    and int(exon.get("end")) < span_left
                )
            else:
                insert_order = sum(
                    1
                    for exon in exons_sorted
                    if isinstance(exon, dict)
                    and _coerce_positive_int(exon.get("start")) is not None
                    and min(int(exon.get("start")), int(exon.get("end"))) > span_right
                )
        target_descriptors.append(
            {
                "raw_target": raw_target,
                "span_start": span_left,
                "span_end": span_right,
                "insert_order": insert_order,
                "overlap_exon_indices": sorted(set(overlap_exon_indices)),
                "order_idx": order_idx,
            }
        )

    gap_buckets: Dict[int, List[Dict[str, Any]]] = {}
    for desc in target_descriptors:
        gap_buckets.setdefault(int(desc["insert_order"]), []).append(desc)
    for bucket in gap_buckets.values():
        bucket.sort(
            key=lambda item: (
                item["span_start"] if strand_char == "+" else -item["span_end"],
                item["order_idx"],
            )
        )

    emitted_exons: List[Dict[str, Any]] = []
    per_target_updates: Dict[int, Dict[str, Any]] = {}
    for pos in range(len(exons_sorted) + 1):
        for synthetic_rank, desc in enumerate(gap_buckets.get(pos) or [], start=1):
            raw_target = desc["raw_target"]
            span_left = int(desc["span_start"])
            span_right = int(desc["span_end"])
            overlap_exon_indices = list(desc["overlap_exon_indices"])
            synthetic_exon = {
                "start": span_left,
                "end": span_right,
                "seq_region_name": chrom_value,
                "contains_coding": False,
                "coding_start": None,
                "coding_end": None,
                "coding_start_genomic": None,
                "coding_end_genomic": None,
                "force_splice_sites": True,
                "source": "explicit_splice_target",
                "base_isoform_label": base_label,
                "explicit_target_modified": True,
                "overlaps_exon_indices": overlap_exon_indices,
                "synthetic_target_rank": synthetic_rank,
            }
            emitted_exons.append(synthetic_exon)
            per_target_updates[id(raw_target)] = {
                "base_isoform_label": base_label,
                "overlapped_exon_labels": overlap_exon_indices,
                "synthetic_exon_created": True,
            }
        if pos < len(exons_sorted) and pos not in removed_positions:
            exon_copy = deepcopy(exons_sorted[pos])
            if isinstance(exon_copy, dict):
                exon_copy.pop("force_splice_sites", None)
                emitted_exons.append(exon_copy)

    if not emitted_exons:
        emitted_exons = exons_sorted

    for idx, exon in enumerate(emitted_exons, start=1):
        if not isinstance(exon, dict):
            continue
        exon["index"] = idx

    rebuilt_exons: List[Dict[str, Any]] = []
    cdna_cursor = 1
    for exon in emitted_exons:
        if not isinstance(exon, dict):
            continue
        exon_copy = dict(exon)
        try:
            exon_start = int(exon_copy.get("start"))
            exon_end = int(exon_copy.get("end"))
        except Exception:
            continue
        exon_left = min(exon_start, exon_end)
        exon_right = max(exon_start, exon_end)
        exon_len = exon_right - exon_left + 1
        cdna_start = cdna_cursor
        cdna_end = cdna_start + exon_len - 1
        exon_copy["cdna_start"] = cdna_start
        exon_copy["cdna_end"] = cdna_end
        if bool(exon_copy.get("contains_coding")):
            coding_start_gen = _coerce_positive_int(exon_copy.get("coding_start_genomic"))
            coding_end_gen = _coerce_positive_int(exon_copy.get("coding_end_genomic"))
            if coding_start_gen is not None and coding_end_gen is not None:
                coding_left = min(coding_start_gen, coding_end_gen)
                coding_right = max(coding_start_gen, coding_end_gen)
                if strand_char == "+":
                    coding_start_cdna = cdna_start + max(0, coding_left - exon_left)
                    coding_end_cdna = cdna_start + max(0, coding_right - exon_left)
                else:
                    coding_start_cdna = cdna_start + max(0, exon_right - coding_right)
                    coding_end_cdna = cdna_start + max(0, exon_right - coding_left)
                exon_copy["coding_start"] = coding_start_cdna
                exon_copy["coding_end"] = coding_end_cdna
            else:
                exon_copy["coding_start"] = None
                exon_copy["coding_end"] = None
        else:
            exon_copy["coding_start"] = None
            exon_copy["coding_end"] = None
            exon_copy["coding_start_genomic"] = None
            exon_copy["coding_end_genomic"] = None
        rebuilt_exons.append(exon_copy)
        cdna_cursor = cdna_end + 1
    emitted_exons = rebuilt_exons

    from aso_agents.evaluation_feature_identity import transcript_identifier
    modified_entry = {}
    base_metadata = base_entry.get("metadata") if isinstance(base_entry.get("metadata"), dict) else {}
    metadata = {
        "base_reference_snapshot": deepcopy(base_metadata),
        "base_reference_transcript_id": transcript_identifier(base_entry, base_label),
        "reference_source": "explicit_splice_target_model",
        "seq_region_name": chrom_value,
        "strand": -1 if strand_char == "-" else 1,
        "exon_count": len(emitted_exons),
        "cdna_length": cdna_cursor - 1,
        "is_mane_select": None,
        "is_mane_plus_clinical": None,
        "annotation_features_basis": "Constructed model; annotation flags and translation are not established. Base-reference annotation is retained only in base_reference_snapshot.",
        "structural_metadata_basis": "Reconstructed explicit-target exons_tx; distinct from the annotated base reference.",
    }
    if emitted_exons:
        metadata["start"] = min(int(e["start"]) for e in emitted_exons)
        metadata["end"] = max(int(e["end"]) for e in emitted_exons)
        metadata["length"] = metadata["end"] - metadata["start"] + 1
    base_transcript_id = str(base_entry.get("transcript_id") or base_metadata.get("id") or base_label).strip()
    modified_transcript_id = f"{base_transcript_id}::explicit_target_model"
    display_name = str(base_metadata.get("display_name") or base_label).strip() or base_label
    metadata.update(
        {
            "id": modified_transcript_id,
            "display_name": f"{display_name} explicit-target model",
            "description": "Transcript model modified to include explicit user-provided splice target coordinates.",
            "source": "explicit_splice_target_modified",
            "base_transcript_id": base_transcript_id,
            "base_isoform_label": base_label,
            "explicit_target_modified": True,
            "is_canonical": False,
        }
    )
    modified_entry["transcript_id"] = modified_transcript_id
    modified_entry["metadata"] = metadata
    modified_entry["exons_tx"] = emitted_exons
    modified_entry["chrom"] = chrom_value
    modified_entry["strand"] = strand_char
    modified_entry["sites"] = _extract_splice_sites(
        {
            "seq_region_name": chrom_value,
            "strand": -1 if strand_char == "-" else 1,
            "exons_tx": emitted_exons,
        }
    )
    modified_entry["explicit_target_original_partner"] = base_label
    modified_entry["explicit_target_modified"] = True
    modified_entry["explicit_target_replaced_exons"] = sorted(
        {
            idx
            for desc in target_descriptors
            for idx in desc.get("overlap_exon_indices") or []
            if isinstance(idx, int)
        }
    )

    for raw_target in targets:
        update = per_target_updates.get(id(raw_target))
        if update is None:
            continue
        synthetic_index = None
        span_left = _coerce_positive_int(raw_target.get("start"))
        span_right = _coerce_positive_int(raw_target.get("end"))
        if span_left is not None and span_right is not None:
            left = min(span_left, span_right)
            right = max(span_left, span_right)
            for exon in emitted_exons:
                if not isinstance(exon, dict) or exon.get("source") != "explicit_splice_target":
                    continue
                try:
                    exon_start = int(exon.get("start"))
                    exon_end = int(exon.get("end"))
                except Exception:
                    continue
                if min(exon_start, exon_end) == left and max(exon_start, exon_end) == right:
                    synthetic_index = _coerce_positive_int(exon.get("index"))
                    break
        if synthetic_index is not None:
            update["synthetic_exon_label"] = int(synthetic_index)

    return modified_entry, per_target_updates


def _normalize_explicit_splice_targets(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    raw = structured_goal.get("explicit_splice_targets")
    if not raw:
        return []
    targets = raw if isinstance(raw, list) else [raw]
    if not targets:
        return []

    isoform_labels = list(isoform_transcripts.keys()) if isinstance(isoform_transcripts, dict) else []
    default_iso = isoform_labels[0] if len(isoform_labels) == 1 else None
    default_strand = None
    if default_iso and isinstance(isoform_transcripts.get(default_iso), dict):
        default_strand = isoform_transcripts[default_iso].get("strand")

    normalized: List[Dict[str, Any]] = []
    for entry_index, entry in enumerate(targets):
        if not isinstance(entry, dict):
            continue
        chrom_raw = entry.get("chrom")
        if not chrom_raw:
            continue
        chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
        chrom = chrom_norm or chrom_short or chrom_raw
        if not chrom:
            continue
        start_val = _coerce_positive_int(entry.get("start"))
        end_val = _coerce_positive_int(entry.get("end"))
        if start_val is None or end_val is None or start_val == end_val:
            continue
        span_start = min(start_val, end_val)
        span_end = max(start_val, end_val)

        reference_only = "reference_exon_index" in entry
        if reference_only:
            match = verified_reference_exon(entry, isoform_transcripts)
            iso_label = match[0] if match else None
        else:
            iso_label = entry.get("isoform_label") or default_iso
        lookup_candidates = {
            _constraint_transcript_id_key(iso_label),
            _constraint_transcript_id_key(entry.get("base_isoform_label")),
            _constraint_transcript_id_key(entry.get("transcript_id")),
        }
        lookup_candidates.discard("")
        # A constructed model is a separate catalog entry. Prefer its exact
        # identity before considering the annotated base used to construct it.
        iso_entry = isoform_transcripts.get(iso_label) if isinstance(isoform_transcripts, dict) else None
        if not reference_only and not isinstance(iso_entry, dict) and isinstance(isoform_transcripts, dict):
            for candidate_label, candidate_entry in isoform_transcripts.items():
                if not isinstance(candidate_entry, dict):
                    continue
                candidate_keys = {
                    _constraint_transcript_id_key(candidate_label),
                    _constraint_transcript_id_key(candidate_entry.get("transcript_id")),
                    _constraint_transcript_id_key(candidate_entry.get("id")),
                }
                candidate_keys.discard("")
                if lookup_candidates.intersection(candidate_keys):
                    iso_entry = candidate_entry
                    break
        strand_raw = entry.get("strand")
        if isinstance(iso_entry, dict):
            from aso_agents.explicit_target_identity import bind_target_to_reference
            resolved_entry = bind_target_to_reference(deepcopy(entry), iso_entry)
            strand_raw = resolved_entry.get("strand")
        if strand_raw is None and isinstance(iso_entry, dict):
            strand_raw = iso_entry.get("strand")
        if strand_raw is None:
            strand_raw = default_strand or structured_goal.get("strand") or "+"
        strand = _strand_char(strand_raw, default="+")

        exon_label = entry.get("exon_label") if not reference_only or iso_label else None
        if not isinstance(exon_label, int):
            exon_label = None
        mapped_start: Optional[int] = None
        mapped_end: Optional[int] = None
        mapping_mode: Optional[str] = None
        matched_exon: Optional[Dict[str, Any]] = None
        if isinstance(iso_entry, dict):
            if isinstance(exon_label, int):
                matched_exon = _find_transcript_exon_by_index(iso_entry, exon_label)
                if isinstance(matched_exon, dict):
                    try:
                        indexed_start = min(int(matched_exon.get("start")), int(matched_exon.get("end")))
                        indexed_end = max(int(matched_exon.get("start")), int(matched_exon.get("end")))
                        if max(span_start, indexed_start) <= min(span_end, indexed_end):
                            mapped_start = indexed_start
                            mapped_end = indexed_end
                            mapping_mode = "transcript_exon_index"
                        else:
                            matched_exon = None
                    except Exception:
                        mapped_start = None
                        mapped_end = None
                        mapping_mode = None
            if matched_exon is None:
                matched = _match_explicit_target_to_exon(
                    {
                        "chrom": chrom,
                        "start": span_start,
                        "end": span_end,
                    },
                    iso_entry,
                )
                if isinstance(matched, dict):
                    if isinstance(matched.get("exon_label"), int):
                        exon_label = int(matched["exon_label"])
                    mapped_start = _coerce_positive_int(matched.get("mapped_start"))
                    mapped_end = _coerce_positive_int(matched.get("mapped_end"))
                    mapping_mode = str(matched.get("mapping_mode") or "transcript_exon_overlap")

        desired_delta = _resolve_explicit_desired_delta(structured_goal, entry)
        label = entry.get("label") or entry.get("name")

        normalized_entry = {
            "chrom": str(chrom),
            "start": span_start,
            "end": span_end,
            "strand": strand,
            "isoform_label": iso_label,
            "base_isoform_label": entry.get("base_isoform_label"),
            "exon_label": exon_label,
            "desired_delta": desired_delta,
            "label": label,
            "source_index": entry_index,
            **explicit_target_metadata(entry),
        }
        if entry.get("requested_exon_label") not in (None, "", [], {}):
            normalized_entry["requested_exon_label"] = deepcopy(
                entry.get("requested_exon_label")
            )
        overlaps = entry.get("overlapped_exon_labels")
        if isinstance(overlaps, list):
            normalized_entry["overlapped_exon_labels"] = [
                int(value) for value in overlaps if isinstance(value, int)
            ]
        if isinstance(mapped_start, int) and isinstance(mapped_end, int):
            normalized_entry["mapped_start"] = min(mapped_start, mapped_end)
            normalized_entry["mapped_end"] = max(mapped_start, mapped_end)
        if mapping_mode:
            normalized_entry["mapping_mode"] = mapping_mode
        normalized.append(normalized_entry)

    return normalized


def _apply_explicit_exon_overrides(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    targets = _normalize_explicit_splice_targets(structured_goal, isoform_transcripts)
    if not targets:
        return []

    overrides: List[Dict[str, Any]] = []
    for target in targets:
        if "reference_exon_index" in target:
            # A checked identity can cite annotation, never rewrite it.
            continue
        iso_label = target.get("isoform_label")
        exon_label = target.get("exon_label")
        start = target.get("start")
        end = target.get("end")
        effective_start, effective_end = _explicit_target_effective_span(target)
        if not iso_label or not isinstance(exon_label, int) or effective_start is None or effective_end is None:
            continue
        iso_entry = isoform_transcripts.get(iso_label)
        if not isinstance(iso_entry, dict):
            continue
        exons = iso_entry.get("exons_tx")
        if not isinstance(exons, list):
            exons = []
            iso_entry["exons_tx"] = exons
        span_start = min(int(effective_start), int(effective_end))
        span_end = max(int(effective_start), int(effective_end))

        chrom_raw = target.get("chrom") or iso_entry.get("chrom") or iso_entry.get("seq_region_name")
        chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
        seq_region_name = chrom_short or chrom_raw
        updated = False
        for exon in exons:
            if not isinstance(exon, dict):
                continue
            if exon.get("index") == exon_label:
                exon["start"] = span_start
                exon["end"] = span_end
                if seq_region_name:
                    exon["seq_region_name"] = seq_region_name
                if exon.get("contains_coding") is None:
                    exon["contains_coding"] = True
                if exon.get("coding_start_genomic") is None:
                    exon["coding_start_genomic"] = span_start
                if exon.get("coding_end_genomic") is None:
                    exon["coding_end_genomic"] = span_end
                updated = True
                break
        if not updated:
            exons.append({
                "index": exon_label,
                "start": span_start,
                "end": span_end,
                "seq_region_name": seq_region_name,
                "contains_coding": True,
                "coding_start_genomic": span_start,
                "coding_end_genomic": span_end,
            })
        overrides.append({
            "isoform_label": iso_label,
            "exon_label": exon_label,
            "start": span_start,
            "end": span_end,
            "chrom": chrom_norm or chrom_short or chrom_raw,
        })

    if overrides:
        structured_goal["explicit_exon_overrides"] = overrides
    return overrides


def _explicit_splice_plan_from_targets(
    targets: List[Dict[str, Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    *,
    existing_plan: Optional[List[Dict[str, Any]]] = None,
    primary_focus_exons: Optional[Set[int]] = None,
) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    isoform_labels = list(isoform_transcripts.keys()) if isinstance(isoform_transcripts, dict) else []
    primary_focus_exons = {int(val) for val in (primary_focus_exons or set()) if isinstance(val, int)}
    existing_keys: Set[Tuple[str, int, str]] = set()
    for entry in existing_plan or []:
        if not isinstance(entry, dict):
            continue
        chrom_val = entry.get("chrom")
        pos_val = entry.get("position")
        site_val = str(entry.get("site") or "").strip().lower()
        try:
            pos_int = int(pos_val)
        except Exception:
            continue
        if site_val not in {"acceptor", "donor"} or chrom_val is None:
            continue
        existing_keys.add((str(chrom_val), pos_int, site_val))
    for target in targets:
        chrom = target.get("chrom")
        start, end = _explicit_target_effective_span(target)
        strand = target.get("strand") or "+"
        if chrom is None or start is None or end is None:
            continue
        if strand == "-":
            acceptor_pos = end
            donor_pos = start
        else:
            acceptor_pos = start
            donor_pos = end

        iso_label = target.get("isoform_label")
        if iso_label:
            present_in = [iso_label]
        else:
            present_in = isoform_labels[:]
        absent_in = [lab for lab in isoform_labels if lab not in present_in]
        covers_all = not absent_in
        exon_label = target.get("exon_label")
        exon_indices = {iso_label: exon_label} if iso_label and isinstance(exon_label, int) else {}
        target_delta = str(target.get("desired_delta") or "").strip().lower()
        matches_focus = bool(isinstance(exon_label, int) and int(exon_label) in primary_focus_exons)
        target_keys = {
            (str(chrom), int(acceptor_pos), "acceptor"),
            (str(chrom), int(donor_pos), "donor"),
        }
        matches_existing = bool(target_keys & existing_keys)
        is_primary_target = not existing_keys or matches_focus or matches_existing
        delta_value = target_delta if is_primary_target and target_delta in {"increase", "decrease"} else "context"
        delta_per_isoform = {lab: delta_value for lab in present_in} if present_in else {}
        uniqueness = "unique" if len(present_in) == 1 else "shared"
        explicit_role = "primary" if is_primary_target else "supplemental"

        for site_kind, pos in (("acceptor", acceptor_pos), ("donor", donor_pos)):
            if not isinstance(pos, int):
                continue
            # A coordinate-specific intervention does not erase the same
            # anatomical boundary from other real reference transcripts.
            present_in, exon_indices = [], {}
            for label, transcript in isoform_transcripts.items():
                exons = transcript.get("exons_tx") or []
                tx_strand = _strand_char(transcript.get("strand"), "+")
                for ordinal, exon in enumerate(exons, 1):
                    tx_chrom = exon.get("seq_region_name") or transcript.get("chrom") or (transcript.get("metadata") or {}).get("seq_region_name")
                    boundary = exon.get("start") if (site_kind == "acceptor") == (tx_strand == "+") else exon.get("end")
                    internal = ordinal > 1 if site_kind == "acceptor" else ordinal < len(exons)
                    if internal and tx_strand == strand and boundary == pos and _normalize_overlap_chromosome(tx_chrom) == _normalize_overlap_chromosome(chrom):
                        present_in.append(label); exon_indices[label] = exon.get("index", ordinal)
                        break
            absent_in = [label for label in isoform_labels if label not in present_in]
            covers_all = not absent_in
            uniqueness = "unique" if len(present_in) == 1 else "shared"
            delta_per_isoform = {label:delta_value for label in present_in}
            if not present_in and isoform_transcripts:
                continue  # An explicit terminal end is not an internal junction.
            plan.append({
                "chrom": chrom,
                "explicit_start": start,
                "explicit_end": end,
                "requested_exon_label": target.get("requested_exon_label"),
                "position": pos,
                "site": site_kind,
                "strand": strand,
                "delta_direction": delta_value,
                "present_in": present_in,
                "absent_in": absent_in,
                "exon_indices": exon_indices,
                "uniqueness": uniqueness,
                "all_coding": None,
                "covers_all_isoforms": covers_all,
                "delta_per_isoform": delta_per_isoform,
                "explicit_target_role": explicit_role,
                "source": "explicit_splice_target",
                "anatomical_presence_status": "reference_geometry_checked" if isoform_transcripts else "unverified_request_defined_site",
            })

    plan.sort(key=lambda item: (item.get("chrom") or "", item.get("position") or 0, item.get("site") or ""))
    return plan


def _merge_explicit_splice_plan_entries(
    base_plan: List[Dict[str, Any]],
    base_comparisons: List[Dict[str, Any]],
    explicit_plan: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not explicit_plan:
        return base_plan, base_comparisons

    merged_plan = [dict(entry) for entry in base_plan if isinstance(entry, dict)]
    merged_comparisons = [dict(entry) for entry in base_comparisons if isinstance(entry, dict)]

    def _key(entry: Dict[str, Any]) -> Optional[Tuple[str, int, str]]:
        if not isinstance(entry, dict):
            return None
        chrom = entry.get("chrom")
        pos = entry.get("position")
        site = str(entry.get("site") or "").strip().lower()
        try:
            pos_int = int(pos)
        except Exception:
            return None
        if chrom is None or site not in {"acceptor", "donor"}:
            return None
        return str(chrom), pos_int, site

    plan_index = {_key(entry): idx for idx, entry in enumerate(merged_plan) if _key(entry) is not None}
    comparison_index = {
        _key(entry): idx for idx, entry in enumerate(merged_comparisons) if _key(entry) is not None
    }

    for explicit_entry in explicit_plan:
        if not isinstance(explicit_entry, dict):
            continue
        entry_key = _key(explicit_entry)
        if entry_key is None:
            continue
        existing_idx = plan_index.get(entry_key)
        if existing_idx is None:
            merged_plan.append(dict(explicit_entry))
            plan_index[entry_key] = len(merged_plan) - 1
        else:
            merged_entry = merged_plan[existing_idx]
            for field in ("explicit_start", "explicit_end", "explicit_target_role", "requested_exon_label"):
                if explicit_entry.get(field) is not None:
                    merged_entry[field] = explicit_entry.get(field)
            source_bits = [
                bit
                for bit in {
                    str(merged_entry.get("source") or "").strip(),
                    str(explicit_entry.get("source") or "").strip(),
                }
                if bit
            ]
            if source_bits:
                merged_entry["source"] = "+".join(sorted(source_bits))
            existing_delta = str(merged_entry.get("delta_direction") or "").strip().lower()
            explicit_delta = str(explicit_entry.get("delta_direction") or "").strip().lower()
            if existing_delta == "context" and explicit_delta in {"increase", "decrease"}:
                merged_entry["delta_direction"] = explicit_delta
                if isinstance(explicit_entry.get("delta_per_isoform"), dict):
                    merged_entry["delta_per_isoform"] = dict(explicit_entry["delta_per_isoform"])

        comparison_entry = {
            "chrom": explicit_entry.get("chrom"),
            "position": explicit_entry.get("position"),
            "site": explicit_entry.get("site"),
            "strand": explicit_entry.get("strand"),
            "present_in": explicit_entry.get("present_in"),
            "absent_in": explicit_entry.get("absent_in"),
            "exon_indices": explicit_entry.get("exon_indices"),
            "covers_all_isoforms": explicit_entry.get("covers_all_isoforms"),
            "explicit_start": explicit_entry.get("explicit_start"),
            "explicit_end": explicit_entry.get("explicit_end"),
            "explicit_target_role": explicit_entry.get("explicit_target_role"),
        }
        comp_idx = comparison_index.get(entry_key)
        if comp_idx is None:
            merged_comparisons.append(comparison_entry)
            comparison_index[entry_key] = len(merged_comparisons) - 1
        else:
            existing_comp = merged_comparisons[comp_idx]
            for field in ("explicit_start", "explicit_end", "explicit_target_role"):
                if comparison_entry.get(field) is not None:
                    existing_comp[field] = comparison_entry.get(field)

    merged_plan.sort(key=lambda item: (item.get("chrom") or "", item.get("position") or 0, item.get("site") or ""))
    merged_comparisons.sort(
        key=lambda item: (item.get("chrom") or "", item.get("position") or 0, item.get("site") or "")
    )
    return merged_plan, merged_comparisons


def _canonical_site_label(site_entry: Dict[str, Any]) -> Optional[str]:
    kind = str(site_entry.get("site") or "").strip().lower()
    if kind not in {"acceptor", "donor"}:
        return None
    position = site_entry.get("position")
    try:
        position_int = int(position)
    except Exception:
        return None
    return f"{kind}@{position_int}"


def _suggest_safeguard_direction(entry: Dict[str, Any]) -> Tuple[str, str]:
    if entry.get("objective_membership_complete") is False:
        return "neutral", "objective_reference_membership_unresolved"
    if entry.get("preserved_isoforms"):
        return "neutral", "preserve_requested_reference"
    if entry.get("conflict_between_objectives"):
        return "neutral", "conflict_between_objectives"
    if entry.get("shared_with_beneficial"):
        return "neutral", "shared_with_beneficial"

    decision = str(entry.get("decision_direction") or "").strip().lower()
    if decision in {"increase", "decrease"}:
        return ("no_decrease" if decision == "increase" else "no_increase"), f"decision_direction:{decision}"

    beneficial = entry.get("beneficial_isoforms") or []
    pathogenic = entry.get("pathogenic_isoforms") or []
    if beneficial and not pathogenic:
        return "no_decrease", "beneficial_only"
    if pathogenic and not beneficial:
        return "no_increase", "pathogenic_only"

    net_hint = entry.get("net_effect_hint") or "context_only"
    return "neutral", str(net_hint)


def _safeguard_entry_label(entry: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(entry, dict):
        return None
    for key in ("label", "canonical_label", "label_hint"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
    position = _safe_int(entry.get("position"))
    if site_kind in {"acceptor", "donor"} and position is not None:
        return f"{site_kind}@{position}"
    return None


def _safeguard_isoform_set(entry: Optional[Dict[str, Any]], key: str) -> Set[str]:
    if not isinstance(entry, dict):
        return set()
    values = entry.get(key) or []
    if not isinstance(values, (list, tuple, set)):
        return set()
    return {str(value).strip() for value in values if str(value).strip()}


def _safeguard_entry_direction(entry: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(entry, dict):
        return None
    for key in ("decision_direction", "delta_direction"):
        value = str(entry.get(key) or "").strip().lower()
        if value in {"increase", "decrease"}:
            return value
    recommended = entry.get("recommended_directions") or []
    if isinstance(recommended, list):
        directions = {
            str(item.get("direction") or "").strip().lower()
            for item in recommended
            if isinstance(item, dict) and str(item.get("direction") or "").strip().lower() in {"increase", "decrease"}
        }
        if len(directions) == 1:
            return next(iter(directions))
    return None


def _safeguard_candidate_has_objective_signal(entry: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(entry, dict):
        return False
    beneficial = _safeguard_isoform_set(entry, "beneficial_isoforms")
    pathogenic = _safeguard_isoform_set(entry, "pathogenic_isoforms")
    return bool(
        beneficial
        or pathogenic
        or entry.get("conflict_between_objectives")
        or entry.get("shared_with_beneficial")
        or entry.get("preserved_isoforms")
        or entry.get("explicit_exon_objective_ids")
        or entry.get("paired_exon_objective")
        or entry.get("objective_membership_complete") is False
        or entry.get("required")
        or entry.get("monitoring_purpose") == "splice_neighborhood"
        or any(entry.get(key) is not None for key in ("max_abs_delta", "max_increase", "max_decrease"))
    )


def _classify_safeguard_candidate_for_target(
    primary_entry: Optional[Dict[str, Any]],
    candidate_entry: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    primary_label = _safeguard_entry_label(primary_entry)
    candidate_label = _safeguard_entry_label(candidate_entry)
    if not primary_label or not candidate_label:
        return "drop", "invalid_label"
    if primary_label == candidate_label:
        if candidate_entry.get("required") or any(candidate_entry.get(key) is not None
                                                 for key in ("max_abs_delta", "max_increase", "max_decrease")):
            return "keep", "explicit_primary_bound"
        return "drop", "derived_self_guard"

    if not _safeguard_candidate_has_objective_signal(candidate_entry):
        return "drop", "no_objective_signal"
    if candidate_entry.get("required") or any(candidate_entry.get(key) is not None
                                             for key in ("max_abs_delta", "max_increase", "max_decrease")):
        return "keep", "explicit_guard_policy"
    if candidate_entry.get("paired_exon_objective"):
        return "keep", "target_exon_reciprocal_directional_guard"
    if candidate_entry.get("objective_membership_complete") is False:
        return "keep", "objective_reference_membership_unresolved"
    if candidate_entry.get("monitoring_purpose") == "splice_neighborhood":
        return "keep", "nearby_reference_junction"
    if (set(primary_entry.get("explicit_exon_objective_ids") or [])
            & set(candidate_entry.get("explicit_exon_objective_ids") or [])):
        return "keep", "explicit_exon_reciprocal_guard"

    primary_present = _safeguard_isoform_set(primary_entry, "present_in")
    candidate_present = _safeguard_isoform_set(candidate_entry, "present_in")
    primary_absent = _safeguard_isoform_set(primary_entry, "absent_in")
    candidate_absent = _safeguard_isoform_set(candidate_entry, "absent_in")
    primary_direction = _safeguard_entry_direction(primary_entry)
    candidate_direction = _safeguard_entry_direction(candidate_entry)
    same_bundle = bool(primary_present and candidate_present and primary_present == candidate_present and primary_absent == candidate_absent)
    if same_bundle:
        # Transcript membership does not make measurements at two distinct
        # junctions interchangeable. A compatible directional guard still
        # catches reciprocal effects opposing the requested route.
        guard = candidate_entry.get("suggested_guard") or _suggest_safeguard_direction(candidate_entry)[0]
        compatible_guard = {"decrease": "no_increase", "increase": "no_decrease"}.get(primary_direction)
        if compatible_guard and guard == compatible_guard and candidate_direction in {None, primary_direction}:
            return "keep", "reciprocal_directional_guard"
        return "ambiguous", "same_bundle_guard_requires_context"

    if candidate_entry.get("unique_to_beneficial") or candidate_entry.get("unique_to_pathogenic"):
        return "keep", "unique_objective_junction"

    candidate_beneficial = _safeguard_isoform_set(candidate_entry, "beneficial_isoforms")
    candidate_pathogenic = _safeguard_isoform_set(candidate_entry, "pathogenic_isoforms")
    if candidate_beneficial and not candidate_pathogenic:
        return "keep", "beneficial_only_junction"
    if candidate_pathogenic and not candidate_beneficial:
        return "keep", "pathogenic_only_junction"

    if candidate_entry.get("conflict_between_objectives") or candidate_entry.get("shared_with_beneficial"):
        return "ambiguous", "shared_or_conflicted_junction"

    primary_beneficial = _safeguard_isoform_set(primary_entry, "beneficial_isoforms")
    primary_pathogenic = _safeguard_isoform_set(primary_entry, "pathogenic_isoforms")
    primary_objective_isoforms = primary_beneficial | primary_pathogenic
    candidate_objective_isoforms = candidate_beneficial | candidate_pathogenic
    if candidate_objective_isoforms and primary_objective_isoforms and candidate_objective_isoforms.isdisjoint(primary_objective_isoforms):
        return "keep", "distinct_objective_bundle"
    if candidate_objective_isoforms:
        return "ambiguous", "mixed_objective_bundle"

    return "drop", "no_objective_signal"


def _build_ambiguous_safeguard_case(
    primary_entry: Dict[str, Any],
    candidate_entry: Dict[str, Any],
    classification_reason: str,
) -> Dict[str, Any]:
    primary_label = _safeguard_entry_label(primary_entry) or ""
    candidate_label = _safeguard_entry_label(candidate_entry) or ""
    primary_direction = _safeguard_entry_direction(primary_entry)
    candidate_direction = _safeguard_entry_direction(candidate_entry)
    primary_present = _safeguard_isoform_set(primary_entry, "present_in")
    candidate_present = _safeguard_isoform_set(candidate_entry, "present_in")
    primary_absent = _safeguard_isoform_set(primary_entry, "absent_in")
    candidate_absent = _safeguard_isoform_set(candidate_entry, "absent_in")
    primary_beneficial = sorted(_safeguard_isoform_set(primary_entry, "beneficial_isoforms"))
    primary_pathogenic = sorted(_safeguard_isoform_set(primary_entry, "pathogenic_isoforms"))
    candidate_beneficial = sorted(_safeguard_isoform_set(candidate_entry, "beneficial_isoforms"))
    candidate_pathogenic = sorted(_safeguard_isoform_set(candidate_entry, "pathogenic_isoforms"))
    return {
        "primary_label": primary_label,
        "candidate_label": candidate_label,
        "classification_reason": classification_reason,
        "primary": {
            "direction": primary_direction,
            "present_in": sorted(primary_present),
            "absent_in": sorted(primary_absent),
            "beneficial_isoforms": primary_beneficial,
            "pathogenic_isoforms": primary_pathogenic,
        },
        "candidate": {
            "direction": candidate_direction,
            "guard_kind": candidate_entry.get("suggested_guard") or _suggest_safeguard_direction(candidate_entry)[0],
            "guard_policy": "advisory",
            "present_in": sorted(candidate_present),
            "absent_in": sorted(candidate_absent),
            "beneficial_isoforms": candidate_beneficial,
            "pathogenic_isoforms": candidate_pathogenic,
            "conflict_between_objectives": bool(candidate_entry.get("conflict_between_objectives")),
            "shared_with_beneficial": bool(candidate_entry.get("shared_with_beneficial")),
            "unique_to_pathogenic": bool(candidate_entry.get("unique_to_pathogenic")),
            "unique_to_beneficial": bool(candidate_entry.get("unique_to_beneficial")),
            "same_bundle_as_primary": (
                bool(primary_present and candidate_present)
                and primary_present == candidate_present
                and primary_absent == candidate_absent
            ),
            "same_direction_as_primary": bool(
                primary_direction
                and candidate_direction
                and primary_direction == candidate_direction
            ),
        },
    }


def _resolve_safeguard_selection_context(
    structured_goal: Optional[Dict[str, Any]],
) -> Tuple[str, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    user_request = ""
    isoform_objectives: List[Dict[str, Any]] = []
    trace_log: Optional[List[Dict[str, Any]]] = None
    if not isinstance(structured_goal, dict):
        return user_request, isoform_objectives, trace_log

    raw_objectives = structured_goal.get("splice_isoform_objectives")
    if isinstance(raw_objectives, list):
        isoform_objectives = [obj for obj in raw_objectives if isinstance(obj, dict)]

    for key in ("user_request", "request_text", "request"):
        value = structured_goal.get(key)
        if isinstance(value, str) and value.strip():
            user_request = value.strip()
            break

    strategy_analysis = structured_goal.get("splice_strategy_analysis")
    if isinstance(strategy_analysis, dict):
        if not user_request:
            context_payload = strategy_analysis.get("context_payload")
            if isinstance(context_payload, dict):
                value = context_payload.get("user_request")
                if isinstance(value, str) and value.strip():
                    user_request = value.strip()
        trace_candidate = strategy_analysis.get("agent_trace")
        if isinstance(trace_candidate, list):
            trace_log = trace_candidate

    return user_request, isoform_objectives, trace_log


def _build_safeguard_candidates(candidate_entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for entry in candidate_entries:
        if not isinstance(entry, dict):
            continue
        label = entry.get("canonical_label") or entry.get("label_hint")
        if not label:
            continue
        label_text = str(label)
        if label_text in seen:
            continue
        seen.add(label_text)
        suggested_guard, guard_reason = _suggest_safeguard_direction(entry)
        candidates.append(
            {
                "label": label_text,
                "site_kind": entry.get("site_kind"),
                "position": entry.get("position"),
                "present_in": entry.get("present_in"),
                "absent_in": entry.get("absent_in"),
                "beneficial_isoforms": entry.get("beneficial_isoforms"),
                "pathogenic_isoforms": entry.get("pathogenic_isoforms"),
                "neutral_isoforms": entry.get("neutral_isoforms"),
                "net_effect_hint": entry.get("net_effect_hint"),
                "conflict_between_objectives": entry.get("conflict_between_objectives"),
                "shared_with_beneficial": entry.get("shared_with_beneficial"),
                "unique_to_pathogenic": entry.get("unique_to_pathogenic"),
                "unique_to_beneficial": entry.get("unique_to_beneficial"),
                "decision_direction": entry.get("decision_direction"),
                "recommended_directions": entry.get("recommended_directions"),
                "suggested_guard": suggested_guard,
                "suggested_guard_reason": guard_reason,
            }
        )
    return candidates


def _build_safeguard_candidates_by_target(
    splice_plan: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]] = None,
    measured_site_labels: Optional[Set[str]] = None,
    *,
    review_checkpoint_directory: Optional[str] = None,
    review_primary_labels: Optional[Set[str]] = None,
    measurement_coverage=None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Bind derived guards to reference objectives, not an optional cache.

    Reconstruct design-plan candidates within the supplied measured-site scope.
    Nearby reference junctions remain guards even if measurement is unavailable.
    Existing guards remain visible even when their measurements are missing.
    Explicit numeric policy is carried through separately from derived direction.
    Restrict only the primary actions. Every original site remains available as
    a safeguard on the surviving actions.
    """
    mapping: Dict[str, List[Dict[str, Any]]] = {}
    if not splice_plan:
        return mapping
    from aso_agents.splice_reference_scope import bind_safeguard_reference
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    full_plan = goal.get("splice_site_plan")
    full_plan = full_plan if isinstance(full_plan, list) else []
    from aso_agents.splice_safeguards import neighborhood_guard_sites, physical_site, target_exon_pairs, paired_exon_guard
    from aso_agents.splice_recommendations import resolve_routing_exon_objectives
    from aso_agents.preservation import protected_junctions
    exon_pairs = target_exon_pairs(goal, splice_plan)
    exon_pair_keys = set(exon_pairs) | {pair['partner_key'] for pair in exon_pairs.values()}
    protected_keys = {physical_site(ref) for refs in protected_junctions(goal).values() for ref in refs}
    explicit_objectives = [o for o in resolve_routing_exon_objectives(goal)
        if o.get("status") == "resolved" and (o.get("identity") or {}).get("status") == "verified_explicit_span"]
    context = neighborhood_guard_sites(goal, splice_plan)
    protected_labels = set()
    # Include every explicit preservation guard before model review. The final
    # executor independently reapplies these same mandatory bounds.
    if protected_keys:
        protected_refs, protected_labels = _routing_preservation_context(goal, splice_plan)
        for label in sorted(protected_labels):
            refs = protected_refs[label]
            ref = refs[0]
            context.append({**ref, 'label': label, 'canonical_label': label,
                'monitoring_purpose': 'preservation', 'delta_direction': 'context',
                'present_in': sorted({r['isoform_label'] for r in refs}),
                'exon_indices': {r['isoform_label']: r['exon_index'] for r in refs}})
    site_by_label = {_canonical_site_label(site): site for site in full_plan + context + splice_plan
                     if isinstance(site, dict) and _canonical_site_label(site)}
    reconciled: List[Dict[str, Any]] = []
    policy_changes: List[Dict[str, Any]] = []
    sources = {"cached": 0, "reconstructed": 0}

    def bind(candidate: Dict[str, Any]) -> Dict[str, Any]:
        candidate = dict(candidate)
        if candidate.pop("safeguard_review", None) is not None:
            for field in ("suggested_guard", "suggested_guard_reason", "target_guard_reason", "guard_policy_source"):
                candidate.pop(field, None)
        # This policy is scoped to one job and primary boundary. Recompute it
        # after cache reuse rather than borrowing another route's exemption.
        if candidate.pop("paired_exon_objective", None) is not None:
            for field in ("suggested_guard", "suggested_guard_reason", "target_guard_reason", "guard_policy_source"):
                candidate.pop(field, None)
        site = site_by_label.get(_safeguard_entry_label(candidate), {})
        result = bind_safeguard_reference({**site, **candidate}, site, goal)
        result.pop("explicit_exon_objective_ids", None)
        if result.get("objective_membership_scope") == "physically_inspected_transcript_catalog":
            suggestion, reason = _suggest_safeguard_direction(result)
            if suggestion != result.get("suggested_guard"):
                policy_changes.append({"label": _safeguard_entry_label(result),
                                       "previous": result.get("suggested_guard"), "reconciled": suggestion})
            result.update(suggested_guard=suggestion, suggested_guard_reason=reason,
                          guard_policy_source="reference_reconciled_objectives")
        key = physical_site(site)
        matching = [o for o in explicit_objectives if key and key[:2] ==
                    (str(o["chrom"]).removeprefix("chr"), o["strand"])
                    and key[3] == o[key[2] + "_position"]]
        if matching:
            result["explicit_exon_objective_ids"] = [o["objective_id"] for o in matching]
            directions = {o["direction"] for o in matching}
            if not any(result.get(k) for k in ("beneficial_isoforms", "pathogenic_isoforms", "preserved_isoforms")):
                suggestion = ({"increase": "no_decrease", "decrease": "no_increase"}[next(iter(directions))]
                              if len(directions) == 1 else "neutral")
                result.update(suggested_guard=suggestion,
                    suggested_guard_reason="checked_explicit_exon_objective",
                    guard_policy_source="physical_explicit_exon_objective")
        if result['label'] in protected_labels:
            from aso_agents.preservation import required_routing_safeguards
            enforced = required_routing_safeguards([result], {result['label']})[0]
            result.update(enforced)
        return result

    for candidate in candidates:
        if isinstance(candidate, dict) and _safeguard_entry_label(candidate):
            reconciled.append(bind({**candidate, "label": _safeguard_entry_label(candidate)}))
            sources["cached"] += 1
    cached_labels = {_safeguard_entry_label(candidate) for candidate in reconciled}
    for site in splice_plan + context:
        if not isinstance(site, dict):
            continue
        label = _canonical_site_label(site)
        is_context = site.get("monitoring_purpose") in {"splice_neighborhood", "target_exon_boundary", "preservation"}
        if not label or label in cached_labels:
            continue
        candidate = bind({**site, "label": label})
        if (not is_context and physical_site(site) not in exon_pair_keys and not candidate.get("explicit_exon_objective_ids")
                and measured_site_labels is not None and label not in measured_site_labels):
            continue
        # An unscoped or unrelated site must not become a guard by mere existence.
        if not is_context and physical_site(site) not in exon_pair_keys and not any(candidate.get(key) for key in ("beneficial_isoforms", "pathogenic_isoforms",
                                                  "preserved_isoforms", "conflict_between_objectives",
                                                  "shared_with_beneficial", "explicit_exon_objective_ids")):
            if candidate.get("objective_membership_complete") is not False:
                continue
        if not candidate.get("suggested_guard"):
            suggestion, reason = _suggest_safeguard_direction(candidate)
            candidate.update(suggested_guard=suggestion, suggested_guard_reason=reason,
                             guard_policy_source="resolved_site_objectives")
        reconciled.append(candidate)
        cached_labels.add(label)
        sources["reconstructed"] += 1
    candidates = reconciled
    user_request, _, trace_log = _resolve_safeguard_selection_context(structured_goal)
    candidate_by_label = {
        label: cand
        for cand in candidates
        for label in [_safeguard_entry_label(cand)]
        if label
    }
    from aso_agents.safeguard_review import review_case, review_plan, apply_decision
    review_cases = []
    reviewed_case_ids = set()
    entries = []
    for site in splice_plan:
        if not isinstance(site, dict):
            continue
        label = _canonical_site_label(site)
        if not label or (review_primary_labels is not None and label not in review_primary_labels):
            continue
        primary_entry = {**site, **(candidate_by_label.get(label) or {}), "label": label}
        mapping[label] = []
        for candidate in candidates:
            cand = paired_exon_guard(candidate, site, exon_pairs, protected_sites=protected_keys)
            if cand.get("monitoring_purpose") == "splice_neighborhood" and not (
                    cand.get("paired_exon_objective") or cand.get("required")
                    or any(cand.get(k) is not None for k in ("max_abs_delta", "max_increase", "max_decrease"))):
                primary_key, guard_key = physical_site(site), physical_site(cand)
                if (not primary_key or not guard_key or primary_key[:2] != guard_key[:2]
                        or abs(primary_key[3]-guard_key[3]) > cand["neighborhood_radius_bp"]):
                    continue
            action, reason = _classify_safeguard_candidate_for_target(primary_entry, cand)
            # Invalid identities and the route's own unconstrained score are
            # structural exclusions. Every other proposed check gets review.
            if reason in {"invalid_label", "derived_self_guard"}:
                continue
            locked = bool(cand.get("required") or physical_site(cand) in protected_keys
                or any(cand.get(k) is not None for k in ("max_abs_delta", "max_increase", "max_decrease")))
            pair = exon_pairs.get(physical_site(site))
            pair = pair if pair and pair['partner_key'] == physical_site(cand) else None
            case = review_case(primary_entry, cand, action, reason, locked=locked, paired_exon=pair)
            if case['case_id'] in reviewed_case_ids:
                continue
            review_cases.append(case)
            reviewed_case_ids.add(case['case_id'])
            entries.append((label, cand, action, reason, case))
    review = review_plan({**goal, 'user_request': user_request}, review_cases, traces=trace_log,
                         checkpoint_directory=review_checkpoint_directory, measurement_coverage=measurement_coverage)
    selections = []
    for label, cand, fallback_action, reason, case in entries:
        decision = review['decisions'].get(case['case_id'])
        # An unreviewed irrelevant-site proposal keeps its original exclusion.
        if fallback_action == 'drop' and decision is None and not case['locked']:
            action = 'drop'
        else:
            mapping[label].append(apply_decision(cand, decision, locked=case['locked']))
            action = 'observe' if decision and decision['policy'] == 'observe' else 'keep'
        selections.append({'primary_label': label, 'candidate_label': cand['label'],
            'action': action, 'source': 'model_review' if decision else 'default_fallback',
            'reason': decision['rationale'] if decision else reason,
            'case_id': case['case_id'], 'locked': case['locked'],
            **({'shared_review_id': decision['shared_review_id']} if decision and decision.get('shared_review_id') else {}),
            **({'paired_exon_objective': cand['paired_exon_objective']} if cand.get('paired_exon_objective') else {})})
    if isinstance(structured_goal, dict):
        structured_goal["safeguard_selection_audit"] = {
            "candidate_sources": sources, "reference_policy_changes": policy_changes,
            "measured_site_labels": sorted(measured_site_labels) if measured_site_labels is not None else None,
            "model_review": review, "selections": selections,
        }
    return mapping


def _measured_safeguard_site_labels(scored_path: str) -> Set[str]:
    """Use the same site parser as execution to scope cache reconstruction."""
    from aso_agents.splice_strategy_router_agent import _collect_available_labels
    return _collect_available_labels(scored_path)


def _routing_preservation_context(structured_goal: Dict[str, Any], splice_plan: List[Dict[str, Any]]):
    """Share the reference-resolved preservation scope across routing modes."""
    from aso_agents.preservation import protected_junctions
    protected = protected_junctions(structured_goal)
    monitoring_labels = {_canonical_site_label(site) for site in splice_plan if isinstance(site, dict)}
    preservation_sites = (_build_splice_sites_for_eval(structured_goal, None, window_bp=10) if protected else [])
    monitoring_labels.update(site['canonical_label'] for site in preservation_sites
                             if site.get('monitoring_purpose') == 'preservation')
    return protected, set(protected).intersection(monitoring_labels)


def _format_safeguard_reason(candidate: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(candidate, dict):
        return None
    if candidate.get("guard_policy_source") == "model_review":
        return candidate.get("target_guard_reason")
    if candidate.get("paired_exon_objective"):
        return candidate.get("target_guard_reason")
    if candidate.get("objective_membership_complete") is False:
        return "Objective transcript membership is unresolved in the inspected catalog; this guard does not establish isoform sparing."
    if candidate.get("reference_scope_note"):
        return str(candidate["reference_scope_note"])
    reason = str(candidate.get("target_guard_reason") or "").strip()
    if not reason:
        reason = str(candidate.get("suggested_guard_reason") or "").strip()
    if not reason:
        reason = str(candidate.get("net_effect_hint") or "").strip()
    if not reason:
        return None
    reason_map = {
        "conflict_between_objectives": "conflicts between objectives",
        "shared_with_beneficial": "shared with beneficial isoforms",
        "beneficial_only": "beneficial-only junction",
        "pathogenic_only": "pathogenic-only junction",
        "context_only": "context-only safeguard",
    }
    if reason in reason_map:
        return reason_map[reason]
    if reason.startswith("decision_direction:"):
        direction = reason.split(":", 1)[1].strip()
        if direction in {"increase", "decrease"}:
            return f"respect decision to {direction}"
    if " " not in reason and "_" in reason:
        return reason.replace("_", " ")
    return reason


def _default_safeguards_from_candidates(
    candidates: List[Dict[str, Any]],
    default_max_abs_delta: float = DEFAULT_GUARD_TOLERANCE,
) -> List[Dict[str, Any]]:
    safeguards: List[Dict[str, Any]] = []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        label = cand.get("label")
        if not label:
            continue
        beneficial = cand.get("beneficial_isoforms") or []
        pathogenic = cand.get("pathogenic_isoforms") or []
        include = bool(
            cand.get("conflict_between_objectives")
            or cand.get("shared_with_beneficial")
            or beneficial
            or pathogenic
            or cand.get("preserved_isoforms")
            or cand.get("explicit_exon_objective_ids")
            or cand.get("paired_exon_objective")
            or cand.get("safeguard_review")
            or cand.get("objective_membership_complete") is False
            or cand.get("required")
            or cand.get("monitoring_purpose") == "splice_neighborhood"
            or any(cand.get(key) is not None for key in ("max_abs_delta", "max_increase", "max_decrease"))
        )
        if not include:
            continue
        guard = cand.get("suggested_guard") or "neutral"
        entry: Dict[str, Any] = {"label": label}
        explicit_bounds = {key: cand[key] for key in ("max_abs_delta", "max_increase", "max_decrease")
                           if cand.get(key) is not None}
        if explicit_bounds:
            entry.update(explicit_bounds)
        elif guard == "observe" and (cand.get("safeguard_review") or {}).get("status") == "reviewed":
            entry["policy"] = "observe"
        elif guard == "no_increase":
            entry["max_increase"] = default_max_abs_delta
        elif guard == "no_decrease":
            entry["max_decrease"] = default_max_abs_delta
        else:
            entry["max_abs_delta"] = default_max_abs_delta
        note = _format_safeguard_reason(cand)
        if note:
            entry["note"] = note
        if cand.get("required") is True:
            entry["required"] = True
        if cand.get("safeguard_review"):
            entry["review"] = deepcopy(cand["safeguard_review"])
        safeguards.append(entry)
    return safeguards


def _cached_authoritative_exon_nomenclature_mapping(
    transcript_entry: Dict[str, Any],
    requested_exon_label: int,
) -> Dict[str, Any]:
    from aso_agents.curated_exon_nomenclature import ensure_entry_nomenclature, resolve_curated_label
    mappings = transcript_entry.get("exon_nomenclature_resolutions")
    if not isinstance(mappings, dict):
        metadata = transcript_entry.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            transcript_entry["metadata"] = metadata
        mappings = metadata.get("exon_nomenclature_resolutions")
        if not isinstance(mappings, dict):
            mappings = {}
            metadata["exon_nomenclature_resolutions"] = mappings
    cache_key = str(int(requested_exon_label))
    curated = ensure_entry_nomenclature(transcript_entry)
    if curated.get('status') != 'not_attempted':
        resolution = resolve_curated_label(curated, requested_exon_label)
        mappings[cache_key] = resolution
        return resolution
    cached = mappings.get(cache_key)
    if isinstance(cached, dict):
        return cached

    transcript_id = str(
        transcript_entry.get("transcript_id")
        or transcript_entry.get("id")
        or (transcript_entry.get("metadata") or {}).get("id")
        or ""
    ).strip()
    stable_transcript_id = transcript_id.split(".", 1)[0]
    # This resolver's authoritative relation begins at an Ensembl transcript.
    # Other namespaces require their own exact relation and retain ordinal
    # handling rather than being guessed here.
    if not stable_transcript_id.upper().startswith("ENS"):
        resolution = {
            "status": "not_attempted",
            "source": "transcript_exon_index",
            "requested_exon_label": int(requested_exon_label),
            "reason": "no Ensembl transcript identifier was available",
        }
        mappings[cache_key] = resolution
        return resolution

    exons_tx = [
        exon
        for exon in transcript_entry.get("exons_tx") or []
        if isinstance(exon, dict)
    ]
    try:
        source_metadata = transcript_entry.get("metadata") or {}
        versioned_id = source_metadata.get("versioned_id") or transcript_id
        if "." not in versioned_id and source_metadata.get("version") is not None:
            versioned_id = f"{stable_transcript_id}.{source_metadata['version']}"
        resolution = resolve_transcript_exon_nomenclature_sync(
            transcript_id=versioned_id,
            requested_exon_label=int(requested_exon_label),
            transcript_exons=exons_tx,
            reference_annotation=source_metadata.get("reference_annotation") or transcript_entry.get("reference_annotation"),
        )
    except Exception as exc:
        resolution = {
            "status": "unresolved",
            "source": "authoritative_exon_nomenclature_mapping",
            "requested_exon_label": int(requested_exon_label),
            "reason": "authoritative exon nomenclature resolution failed",
            "exception_type": type(exc).__name__,
        }
    if not isinstance(resolution, dict):
        resolution = {
            "status": "unresolved",
            "source": "authoritative_exon_nomenclature_mapping",
            "requested_exon_label": int(requested_exon_label),
            "reason": "authoritative resolver returned no structured result",
        }
    mappings[cache_key] = resolution
    return resolution


def _resolve_authoritative_transcript_exon_ordinal(
    transcript_entry: Dict[str, Any],
    requested_exon_label: int,
    structured_goal: Optional[Dict[str, Any]] = None,
) -> int:
    from aso_agents.curated_exon_nomenclature import VERIFIED_NOMENCLATURE_STATUSES, verified_mapping_for_entry
    from aso_agents.design_event_consistency import (
        ExonConversionConflict, record_event_binding, structural_exon_resolution,
    )
    from aso_agents.exon_identity_clarification import execution_exon_identity

    identity = execution_exon_identity(transcript_entry, requested_exon_label)
    event = structural_exon_resolution(transcript_entry, requested_exon_label, structured_goal)
    # The execution identity covers one reference. A conversion also depends on
    # the other transcripts and the current request, so recheck it on every plan.
    if event:
        if event["status"] == "verified_structural_event":
            resolved = event["resolved_transcript_ordinal"]
        else:
            resolution = _cached_authoritative_exon_nomenclature_mapping(transcript_entry, requested_exon_label)
            resolved = resolution.get("resolved_transcript_ordinal")
            if (event["status"] != "ambiguous_structural_events"
                    or not verified_mapping_for_entry(resolution, transcript_entry)
                    or type(resolved) is not int
                    or resolved not in {row["resolved_transcript_ordinal"] for row in event["candidates"]}):
                raise ExonConversionConflict(event["reference_transcript_id"], requested_exon_label,
                    event["candidates"], "more than one internal cassette event fits the transcript conversion")
            event = {**event, "status": "verified_nomenclature_disambiguated_event",
                     "resolved_transcript_ordinal": resolved}
        if identity and (type(identity.get("resolved_transcript_ordinal")) is not int
                         or identity["resolved_transcript_ordinal"] != resolved):
            raise ExonConversionConflict(event["reference_transcript_id"], requested_exon_label,
                event["candidates"], "cached exon identity disagrees with the requested structural conversion")
        if event["explicit_transcript_ordinals"] and event["explicit_transcript_ordinals"] != [resolved]:
            raise ExonConversionConflict(event["reference_transcript_id"], requested_exon_label,
                event["candidates"], "explicit transcript ordinal disagrees with the requested structural conversion")
        for source in (transcript_entry, transcript_entry.get("metadata") or {}):
            known = (source.get("exon_nomenclature_resolutions") or {}).get(str(requested_exon_label))
            if (verified_mapping_for_entry(known, transcript_entry)
                    and known.get("resolved_transcript_ordinal") != resolved):
                raise ExonConversionConflict(event["reference_transcript_id"], requested_exon_label,
                    event["candidates"], "verified exon naming disagrees with the requested structural conversion")
        record_event_binding(structured_goal, event)
        return resolved
    if identity:
        return identity['resolved_transcript_ordinal']
    resolution = _cached_authoritative_exon_nomenclature_mapping(
        transcript_entry,
        requested_exon_label,
    )
    if resolution.get("status") not in VERIFIED_NOMENCLATURE_STATUSES:
        return int(requested_exon_label)
    resolved = resolution.get("resolved_transcript_ordinal")
    if isinstance(resolved, int) and not isinstance(resolved, bool) and resolved > 0:
        return int(resolved)
    return int(requested_exon_label)


def _declared_reference_isoform_labels(
    isoform_transcripts: Dict[str, Dict[str, Any]], *references: Any,
) -> Set[str]:
    """Match declared reference aliases without guessing or stripping versions."""
    requested = {str(value).strip().casefold() for value in references if str(value or "").strip()}
    if not requested:
        return set()
    matches: Set[str] = set()
    for label, entry in isoform_transcripts.items():
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        aliases = {str(value).strip().casefold() for value in (
            label, entry.get("transcript_id"), entry.get("id"), entry.get("versioned_id"),
            metadata.get("id"), metadata.get("versioned_id"),
        ) if value}
        if requested.issubset(aliases):
            matches.add(label)
    return matches


def _compute_splice_site_plan(
    isoform_objectives: List[Dict[str, Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from aso_agents.design_event_consistency import validate_reference_sites
    validate_reference_sites(isoform_transcripts)
    planning_goal = structured_goal
    previous_bindings = []
    if isinstance(structured_goal, dict):
        previous_bindings = structured_goal.get("exon_conversion_bindings") or []
        structured_goal["exon_conversion_bindings"] = []
        # A later scope can conflict with an earlier one. Publish only bindings
        # from a complete plan, never a partially resolved or superseded set.
        planning_goal = {**structured_goal, "isoform_transcripts": isoform_transcripts,
                         "_prior_exon_conversion_bindings": previous_bindings, "exon_conversion_bindings": []}
    plan, comparisons = _compute_native_splice_site_plan(isoform_objectives, isoform_transcripts, planning_goal)
    # A subsequent plan may already contain explicit windows, so it need not
    # look up ordinals again. Revalidate any prior event against the current
    # objectives and structures before carrying its evidence into that plan.
    from aso_agents.design_event_consistency import structural_exon_resolution
    from aso_agents.gapmer_selectivity import resolve_catalog_label
    for binding in previous_bindings:
        label = resolve_catalog_label(binding.get("reference_transcript_id"), isoform_transcripts, isoform_transcripts)
        requested = binding.get("requested_exon_label")
        if label is not None and structural_exon_resolution(isoform_transcripts[label], requested, planning_goal):
            _resolve_authoritative_transcript_exon_ordinal(isoform_transcripts[label], requested, planning_goal)
    from aso_agents.intron_events import bind_intron_events
    result = bind_intron_events(plan, comparisons, structured_goal or {}, isoform_transcripts)
    if isinstance(structured_goal, dict):
        structured_goal["exon_conversion_bindings"] = planning_goal["exon_conversion_bindings"]
    return result


def _compute_native_splice_site_plan(
    isoform_objectives: List[Dict[str, Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if isinstance(structured_goal, dict):
        _supplement_splice_context_from_exon_targets(structured_goal)
        refreshed_objectives = structured_goal.get("splice_isoform_objectives")
        if isinstance(refreshed_objectives, list) and refreshed_objectives:
            isoform_objectives = [item for item in refreshed_objectives if isinstance(item, dict)]
        default_reference = structured_goal.get("default_exon_context_reference") or {}
        reference_label = default_reference.get("isoform_label") if isinstance(default_reference, dict) else None
        reference_entry = isoform_transcripts.get(reference_label) if reference_label else None
        if (
            isinstance(reference_entry, dict)
            and reference_entry.get("transcript_id") == default_reference.get("transcript_id")
        ):
            # Bind only the computation's copy. The declared default objective
            # remains a default context, alongside separately named isoforms.
            isoform_objectives = [
                {**objective, "isoform_label": reference_label}
                if _splice_objective_is_exon_only_placeholder(
                    objective, default_effect=_default_splice_effect_for_placeholder_check(structured_goal)
                ) and not _splice_objective_has_transcript_or_artifact_reference(objective)
                else objective
                for objective in isoform_objectives
            ]
    if isinstance(structured_goal, dict):
        from aso_agents.design_event_consistency import bind_requested_exon_events
        bind_requested_exon_events(structured_goal, _resolve_authoritative_transcript_exon_ordinal)
    # Objective labels may retain an exact reference version while the native
    # catalog is keyed by stable ID. Resolve only aliases supplied by the
    # reference metadata; never equate two different versions by stripping them.
    alias_labels: Dict[str, Set[str]] = {}
    for label, entry in isoform_transcripts.items():
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        for alias in (label, entry.get("transcript_id"), metadata.get("id"),
                      entry.get("versioned_id"), metadata.get("versioned_id")):
            if alias:
                alias_labels.setdefault(str(alias).casefold(), set()).add(label)

    def resolved_label(value: Any) -> Any:
        matches = alias_labels.get(str(value or "").casefold(), set())
        return next(iter(matches)) if len(matches) == 1 else value

    # Resolve the user's exon name on its stated reference even when route
    # discovery primarily uses a pair of isoform-abundance objectives.
    for target in (structured_goal or {}).get("evaluation_targets") or []:
        label = resolved_label(target.get("transcript_id") or target.get("isoform_label"))
        exon = target.get("requested_exon_label", target.get("exon_label"))
        if label in isoform_transcripts and isinstance(exon, int):
            _resolve_authoritative_transcript_exon_ordinal(isoform_transcripts[label], exon, structured_goal)

    def objective_label(objective: Dict[str, Any]) -> Optional[str]:
        # An explicit reference can be the only supplied identity. Leaving it
        # under None silently detaches the intended direction from its sites.
        # Keep the user's original record and only bind a unique catalog alias.
        label = objective.get("isoform_label")
        if str(label or "").strip():
            return resolved_label(label)
        identifiers = [objective.get("transcript_id")]
        if (objective.get("objective_scope") == "default_exon_context"
                and not _splice_objective_has_transcript_or_artifact_reference(objective)
                and isinstance(structured_goal, dict)
                and not structured_goal.get("default_exon_context_reference")):
            # A resolved task lock may carry the entire identity of an unnamed
            # exon objective. Require the lock and materialized reference to
            # identify the same unique entry, including any requested version.
            lock = structured_goal.get("transcript_lock")
            selected = structured_goal.get("transcript_id")
            if (isinstance(lock, dict) and lock.get("kind") == "explicit_id"
                    and lock.get("value") and selected):
                identifiers = [lock["value"], selected]
        matches = _declared_reference_isoform_labels(isoform_transcripts, *identifiers)
        return next(iter(matches)) if len(matches) == 1 else None

    isoform_objectives = [{**obj, "isoform_label": objective_label(obj)}
                         for obj in isoform_objectives if isinstance(obj, dict)]
    if isinstance(structured_goal, dict):
        structured_goal = {**structured_goal, "site_direction_hints": [
            {**hint, "isoform_label": resolved_label(hint.get("isoform_label"))}
            for hint in structured_goal.get("site_direction_hints") or [] if isinstance(hint, dict)
        ]}
    targeted_exons: Dict[str, Set[int]] = {}
    desired_effect: str = ""
    focus_exon_idx: Optional[int] = None
    single_isoform_run = len(isoform_transcripts) == 1
    explicit_focus_requested = False
    primary_focus_exons: Set[int] = set()
    explicit_targets: List[Dict[str, Any]] = []

    def _register_target(iso_label: Optional[str], exon_idx: Optional[int]) -> None:
        if not iso_label or not isinstance(exon_idx, int):
            return
        # Collect request-facing labels here. The effective-target pass below
        # resolves them once; applying a label map to an already resolved index
        # would shift targets a second time in non-ordinal nomenclature.
        targeted_exons.setdefault(str(iso_label), set()).add(int(exon_idx))

    def _objective_direction(objective: Dict[str, Any]) -> str:
        if (objective.get("objective_scope") == "aggregate_class"
                or objective.get("aggregate_class")):
            return ""
        direction = str(objective.get("desired_abundance") or "").strip().lower()
        return direction if direction in {"increase", "decrease"} else ""

    if structured_goal:
        explicit_targets = _normalize_explicit_splice_targets(structured_goal, isoform_transcripts)
        desired_effect = (structured_goal.get("desired_effect") or "").lower()
        goal_exons = _normalize_exon_label_collection(structured_goal.get("exon_labels"))
        goal_exons.extend(
            exon_label
            for exon_label in _normalize_exon_label_collection(structured_goal.get("exon_label"))
            if exon_label not in goal_exons
        )
        explicit_focus_requested = bool(_coerce_bool(structured_goal.get("focus_exons_only")))
        if goal_exons:
            explicit_focus_requested = True
            focus_exon_idx = int(goal_exons[0])
            primary_focus_exons.update(int(exon_label) for exon_label in goal_exons)
            lock = structured_goal.get("transcript_lock") or {}
            reference_labels = _declared_reference_isoform_labels(
                isoform_transcripts,
                lock.get("value") if lock.get("kind") == "explicit_id" else None,
            )
            if len(reference_labels) == 1:
                for goal_exon in goal_exons:
                    _register_target(next(iter(reference_labels)), goal_exon)
            elif len(isoform_objectives) <= 1 or len(isoform_transcripts) <= 1:
                for objective in isoform_objectives:
                    for goal_exon in goal_exons:
                        _register_target(objective.get("isoform_label"), goal_exon)

        for target in structured_goal.get("evaluation_targets") or []:
            if not isinstance(target, dict) or target.get("objective_type") not in {"primary_outcome", "route_target"}:
                continue
            if target.get("target_type") not in {"exon", "splice_junction", "splice_acceptor", "splice_donor", "splice_site", "splice_site_window"}:
                continue
            reference_labels = _declared_reference_isoform_labels(
                isoform_transcripts, target.get("transcript_id"), target.get("isoform_label"))
            requested_exon = target.get("requested_exon_label", target.get("exon_label"))
            if len(reference_labels) == 1 and isinstance(requested_exon, int) and not isinstance(requested_exon, bool):
                explicit_focus_requested = True
                _register_target(next(iter(reference_labels)), requested_exon)

        for hint in structured_goal.get("site_direction_hints") or []:
            if not isinstance(hint, dict):
                continue
            iso_hint = hint.get("isoform_label")
            hint_exon = hint.get("exon_label")
            if isinstance(hint_exon, int):
                explicit_focus_requested = True
                primary_focus_exons.add(int(hint_exon))
                _register_target(iso_hint, hint_exon)

    for objective in isoform_objectives:
        if not isinstance(objective, dict):
            continue
        iso_label = objective.get("isoform_label")
        for source in (objective.get("exon_labels"), objective.get("exon_label")):
            for objective_exon in _normalize_exon_label_collection(source):
                explicit_focus_requested = True
                primary_focus_exons.add(int(objective_exon))
                _register_target(iso_label, int(objective_exon))

    # The same conversion can be expressed globally, on a program, or on an
    # objective. Bind its physical reference before ordinal focus or default
    # coding filters can discard one of the requested cassette boundaries.
    event_ordinals = {}
    for binding in (structured_goal or {}).get("exon_conversion_bindings") or []:
        if not binding.get("request_scopes"):
            continue
        label = binding["catalog_label"]
        requested = binding["requested_exon_label"]
        event_ordinals[(label, requested)] = binding["resolved_transcript_ordinal"]
        _register_target(label, requested)
        explicit_focus_requested = True

    if not desired_effect:
        objective_effects = {
            str(objective.get("desired_effect") or "").strip().lower()
            for objective in isoform_objectives
            if isinstance(objective, dict)
            and str(objective.get("desired_effect") or "").strip().lower()
            in {"inclusion", "skipping"}
        }
        objective_effects.discard("")
        if len(objective_effects) == 1:
            desired_effect = next(iter(objective_effects))

    site_map: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}
    isoform_exon_counts: Dict[str, Optional[int]] = {}
    isoform_available_exon_indices: Dict[str, Set[int]] = {}
    isoform_coding_start_coords: Dict[str, Optional[int]] = {}
    isoform_coding_end_coords: Dict[str, Optional[int]] = {}
    for iso_label, payload in isoform_transcripts.items():
        exons_tx = payload.get("exons_tx") or []
        max_index: Optional[int] = None
        coding_start_candidates: List[int] = []
        coding_end_candidates: List[int] = []
        available_indices: Set[int] = set()
        for exon in exons_tx:
            idx = exon.get("index")
            if isinstance(idx, int):
                max_index = idx if max_index is None else max(max_index, idx)
                available_indices.add(idx)
            if not isinstance(exon, dict) or not exon.get("contains_coding"):
                continue
            coding_start_gen = exon.get("coding_start_genomic")
            coding_end_gen = exon.get("coding_end_genomic")
            if isinstance(coding_start_gen, int):
                coding_start_candidates.append(coding_start_gen)
            if isinstance(coding_end_gen, int):
                coding_end_candidates.append(coding_end_gen)
        if max_index is None and exons_tx:
            max_index = len(exons_tx)
        isoform_exon_counts[iso_label] = max_index
        if available_indices:
            isoform_available_exon_indices[iso_label] = available_indices

        strand_raw = payload.get("strand")
        if isinstance(strand_raw, str):
            strand_char = "-" if strand_raw.strip() == "-" else "+"
        elif isinstance(strand_raw, int):
            strand_char = "-" if strand_raw < 0 else "+"
        else:
            strand_char = "+"
        if strand_char == "-":
            start_coord = max(coding_end_candidates) if coding_end_candidates else None
            end_coord = min(coding_start_candidates) if coding_start_candidates else None
        else:
            start_coord = min(coding_start_candidates) if coding_start_candidates else None
            end_coord = max(coding_end_candidates) if coding_end_candidates else None
        start_coord = int(start_coord) if start_coord is not None else None
        end_coord = int(end_coord) if end_coord is not None else None
        isoform_coding_start_coords[iso_label] = start_coord
        isoform_coding_end_coords[iso_label] = end_coord

    effective_targeted_exons: Dict[str, Set[int]] = {}
    effective_primary_focus_exons: Set[int] = set(primary_focus_exons)
    effective_focus_exon_idx = focus_exon_idx
    requested_labels_by_isoform: Dict[str, Set[int]] = {
        str(iso_label): set(indices)
        for iso_label, indices in targeted_exons.items()
    }
    if single_isoform_run and isoform_transcripts:
        sole_isoform = next(iter(isoform_transcripts))
        requested_labels_by_isoform.setdefault(str(sole_isoform), set()).update(
            primary_focus_exons
        )

    resolved_focus_candidates: Set[int] = set()
    for iso_label, requested_labels in requested_labels_by_isoform.items():
        transcript_entry = isoform_transcripts.get(str(iso_label))
        if not isinstance(transcript_entry, dict):
            continue
        available = isoform_available_exon_indices.get(str(iso_label)) or set()
        resolved_labels: Set[int] = set()
        for requested_label in requested_labels:
            resolved_label = event_ordinals.get((iso_label, requested_label))
            if resolved_label is None:
                resolved_label = _resolve_authoritative_transcript_exon_ordinal(
                    transcript_entry,
                    requested_label,
                    structured_goal,
                )
            if resolved_label in available:
                resolved_labels.add(int(resolved_label))
                resolved_focus_candidates.add(int(resolved_label))
            elif requested_label in available:
                resolved_labels.add(int(requested_label))
                resolved_focus_candidates.add(int(requested_label))
        if resolved_labels:
            effective_targeted_exons[str(iso_label)] = resolved_labels

    if effective_targeted_exons:
        targeted_exons = effective_targeted_exons
    if resolved_focus_candidates:
        effective_primary_focus_exons = resolved_focus_candidates
        if len(resolved_focus_candidates) == 1:
            effective_focus_exon_idx = next(iter(resolved_focus_candidates))

    start_values = {val for val in isoform_coding_start_coords.values() if val is not None}
    divergent_start_isoforms: Set[str] = set()
    if len(start_values) > 1:
        divergent_start_isoforms.update(
            iso for iso, coord in isoform_coding_start_coords.items() if coord is not None
        )
    if any(coord is None for coord in isoform_coding_start_coords.values()):
        divergent_start_isoforms.update(
            iso for iso, coord in isoform_coding_start_coords.items() if coord is None
        )

    end_values = {val for val in isoform_coding_end_coords.values() if val is not None}
    divergent_end_isoforms: Set[str] = set()
    if len(end_values) > 1:
        divergent_end_isoforms.update(
            iso for iso, coord in isoform_coding_end_coords.items() if coord is not None
        )
    if any(coord is None for coord in isoform_coding_end_coords.values()):
        divergent_end_isoforms.update(
            iso for iso, coord in isoform_coding_end_coords.items() if coord is None
        )

    if isoform_available_exon_indices:
        cleaned_targets: Dict[str, Set[int]] = {}
        for iso_label, indices in targeted_exons.items():
            available = isoform_available_exon_indices.get(str(iso_label)) or set()
            keepers = {idx for idx in indices if idx in available}
            if keepers:
                cleaned_targets[str(iso_label)] = keepers
        targeted_exons = cleaned_targets

    for isoform_label, payload in isoform_transcripts.items():
        sites = deepcopy(payload.get("sites") or [])
        requested_indices = targeted_exons.get(isoform_label, set())
        if explicit_focus_requested and single_isoform_run:
            requested_indices = requested_indices | effective_primary_focus_exons
        # A requested internal exon still has splice junctions when its start
        # or end lies in UTR sequence. Coding-only default filters must not
        # discard an explicitly requested annotated boundary.
        for exon in payload.get("exons_tx") or []:
            if (exon.get("index") not in requested_indices
                    or not isinstance(exon.get("start"), int)
                    or not isinstance(exon.get("end"), int)):
                continue
            strand = _strand_char(payload.get("strand"), default="+")
            site = next((s for s in sites if s.get("exon_index") == exon["index"]), None)
            if site is None:
                site = {"exon_index": exon["index"], "chrom": payload.get("chrom"),
                        "strand": strand, "coding": bool(exon.get("contains_coding")),
                        "acceptor": exon["start"] if strand == "+" else exon["end"],
                        "donor": exon["end"] if strand == "+" else exon["start"]}
                sites.append(site)
            site.update(acceptor_plan_ok=True, donor_plan_ok=True)
        for site in sites:
            chrom_raw = site.get("chrom")
            chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
            chrom = chrom_norm or chrom_short or chrom_raw
            strand = site.get("strand")
            exon_index = site.get("exon_index")
            acceptor_pos = site.get("acceptor")
            donor_pos = site.get("donor")
            acceptor_ok = bool(site.get("acceptor_plan_ok", True))
            donor_ok = bool(site.get("donor_plan_ok", True))
            for kind, pos in (("acceptor", acceptor_pos), ("donor", donor_pos)):
                if pos is None:
                    continue
                exon_count = isoform_exon_counts.get(isoform_label) or 0
                is_first_exon = bool(isinstance(exon_index, int) and exon_index == 1)
                is_last_exon = bool(
                    isinstance(exon_index, int) and exon_count and exon_index == exon_count
                )
                override_for_divergent = (
                    (kind == "acceptor" and is_first_exon and isoform_label in divergent_start_isoforms)
                    or (kind == "donor" and is_last_exon and isoform_label in divergent_end_isoforms)
                )
                if isinstance(exon_index, int) and exon_count:
                    if kind == "acceptor" and is_first_exon:
                        continue
                    if kind == "donor" and is_last_exon:
                        continue
                if kind == "acceptor" and not acceptor_ok and not override_for_divergent:
                    continue
                if kind == "donor" and not donor_ok and not override_for_divergent:
                    continue
                key = (str(chrom), int(pos), kind, _strand_char(strand, default="+"))
                record = site_map.setdefault(
                    key,
                    {
                        "chrom": chrom,
                        "position": int(pos),
                        "site": kind,
                        "strand": strand,
                        "present_in": set(),
                        "exon_indices": {},
                        "coding_flags": {},
                    },
                )
                record["present_in"].add(isoform_label)
                record["exon_indices"][isoform_label] = exon_index
                record["coding_flags"][isoform_label] = bool(site.get("coding"))

    # Eligibility filters above select candidate junctions; they do not define
    # whether a junction exists in another transcript. Include UTR and partially
    # coding exons when establishing the anatomical identity of selected sites.
    for isoform_label, payload in isoform_transcripts.items():
        exons = payload.get("exons_tx") or []
        strand = _strand_char(payload.get("strand"), default="+")
        metadata = payload.get("metadata") or {}
        chrom_raw = payload.get("chrom") or payload.get("seq_region_name") or metadata.get("seq_region_name")
        chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
        chrom = chrom_norm or chrom_short or chrom_raw
        count = isoform_exon_counts.get(isoform_label) or len(exons)
        for exon in exons:
            index = exon.get("index")
            start, end = exon.get("start"), exon.get("end")
            if not all(isinstance(value, int) for value in (index, start, end)):
                continue
            boundaries = (("acceptor", start if strand == "+" else end, index > 1),
                          ("donor", end if strand == "+" else start, index < count))
            for kind, position, internal in boundaries:
                record = site_map.get((str(chrom), position, kind, strand))
                if internal and record is not None:
                    record["present_in"].add(isoform_label)
                    record["exon_indices"][isoform_label] = index
                    record["coding_flags"][isoform_label] = bool(exon.get("contains_coding"))

    increase_set = {obj.get("isoform_label") for obj in isoform_objectives if _objective_direction(obj) == "increase"}
    decrease_set = {obj.get("isoform_label") for obj in isoform_objectives if _objective_direction(obj) == "decrease"}
    abundance_objective_labels = increase_set | decrease_set

    if structured_goal and structured_goal.get("site_direction_hints"):
        for hint in structured_goal.get("site_direction_hints") or []:
            if not isinstance(hint, dict):
                continue
            iso_label = hint.get("isoform_label")
            delta = (hint.get("desired_delta") or "").lower()
            if iso_label in isoform_transcripts and iso_label not in abundance_objective_labels:
                if delta == "increase":
                    increase_set.add(iso_label)
                elif delta == "decrease":
                    decrease_set.add(iso_label)

    if not increase_set and not decrease_set and structured_goal:
        if len(isoform_transcripts) == 1:
            sole_isoform = next(iter(isoform_transcripts.keys()))
            if desired_effect == "inclusion":
                increase_set.add(sole_isoform)
            elif desired_effect == "skipping":
                decrease_set.add(sole_isoform)

    all_isoforms = {obj.get("isoform_label") for obj in isoform_objectives}
    if not all_isoforms:
        all_isoforms = set(isoform_transcripts.keys())

    plan: List[Dict[str, Any]] = []
    comparisons: List[Dict[str, Any]] = []
    for key, info in site_map.items():
        present = {lab for lab in info["present_in"] if lab}
        has_increase = bool(present & increase_set)
        has_decrease = bool(present & decrease_set)
        if has_increase and not has_decrease:
            delta = "increase"
        elif has_decrease and not has_increase:
            delta = "decrease"
        elif has_increase and has_decrease:
            # Shared anatomy with opposing abundance objectives does not
            # establish a selective directional mechanism at this boundary.
            # A separately requested exon inclusion/skipping goal still defines
            # a valid optimization direction at that explicit physical feature.
            is_requested_feature = explicit_focus_requested and any(
                index in targeted_exons.get(label, set())
                or (not targeted_exons and index in effective_primary_focus_exons)
                for label, index in info["exon_indices"].items()
            )
            delta = "context"
            if is_requested_feature and desired_effect in {"inclusion", "skipping"}:
                delta = "increase" if desired_effect == "inclusion" else "decrease"
        elif len(present) == 1:
            single = next(iter(present))
            delta = "increase" if single in increase_set else "decrease" if single in decrease_set else "context"
        else:
            delta = "context"
        absent = sorted(str(x) for x in (all_isoforms - present) if x)
        present_sorted = sorted(str(x) for x in present)
        covers_all_isoforms = not absent
        coding_flags = info.get("coding_flags") or {}
        coding_consensus = bool(all(coding_flags.get(lab) for lab in present))
        delta_per_isoform: Dict[str, str] = {}
        for iso_label in present_sorted:
            if iso_label in increase_set and iso_label not in decrease_set:
                iso_delta = "increase"
            elif iso_label in decrease_set and iso_label not in increase_set:
                iso_delta = "decrease"
            elif iso_label in increase_set and iso_label in decrease_set:
                if desired_effect == "inclusion":
                    iso_delta = "increase"
                elif desired_effect == "skipping":
                    iso_delta = "decrease"
                else:
                    iso_delta = "context"
            else:
                iso_delta = "context"
            delta_per_isoform[iso_label] = iso_delta
        comparison_entry = {
            "chrom": info["chrom"],
            "position": info["position"],
            "site": info["site"],
            "strand": info["strand"],
            "present_in": present_sorted,
            "transcript_ids": present_sorted,
            "absent_in": absent,
            "exon_indices": {k: int(v) for k, v in info["exon_indices"].items()},
            "covers_all_isoforms": covers_all_isoforms,
        }
        plan_entry = {
            "chrom": info["chrom"],
            "position": info["position"],
            "site": info["site"],
            "strand": info["strand"],
            "delta_direction": delta,
            "present_in": present_sorted,
            "transcript_ids": present_sorted,
            "absent_in": absent,
            "exon_indices": {k: int(v) for k, v in info["exon_indices"].items()},
            "uniqueness": "unique" if len(present) == 1 else "shared",
            "all_coding": coding_consensus,
            "covers_all_isoforms": covers_all_isoforms,
            "delta_per_isoform": delta_per_isoform,
        }
        if has_increase and has_decrease:
            plan_entry["isoform_abundance_objectives"] = dict(delta_per_isoform)
            plan_entry["delta_per_isoform_scope"] = "desired_objectives_not_predicted_effects"
            plan_entry["directional_evidence_status"] = "shared_site_opposing_isoform_objectives"
            plan_entry["directional_evidence_note"] = (
                "This boundary is present in isoforms with opposing abundance objectives. "
                "Those desired outcomes are not predicted site-specific effects. An indirect "
                "selective mechanism requires separate evidence; shared-site anatomy alone does not establish it."
            )
        canonical_exon_labels = sorted(
            {
                int(value)
                for value in info["exon_indices"].values()
                if isinstance(value, int)
            }
        )
        if len(canonical_exon_labels) == 1:
            comparison_entry["exon_label"] = canonical_exon_labels[0]
            plan_entry["exon_label"] = canonical_exon_labels[0]
        plan.append(plan_entry)
        comparisons.append(comparison_entry)

    plan.sort(key=lambda item: (item["chrom"], item["position"], item["site"]))
    comparisons.sort(key=lambda item: (item["chrom"], item["position"], item["site"]))

    # Prune shared context sites only when the user explicitly focuses on exons.
    if explicit_focus_requested:
        focus_exons: Set[int] = {
            int(val)
            for val in effective_primary_focus_exons
            if isinstance(val, int)
        }
        for iso_targets in targeted_exons.values():
            for exon_idx in iso_targets:
                try:
                    focus_exons.add(int(exon_idx))
                except Exception:
                    continue

        for entry in plan:
            uniqueness_flag = (entry.get("uniqueness") or "").strip().lower()
            delta_flag = (entry.get("delta_direction") or "").strip().lower()
            if uniqueness_flag == "unique" or delta_flag != "context":
                for val in (entry.get("exon_indices") or {}).values():
                    try:
                        focus_exons.add(int(val))
                    except Exception:
                        continue

        if focus_exons:
            refined_plan: List[Dict[str, Any]] = []
            refined_comparisons: List[Dict[str, Any]] = []
            for entry, comp in zip(plan, comparisons):
                if (
                    (entry.get("delta_direction") or "").strip().lower() == "context"
                    and bool(entry.get("covers_all_isoforms"))
                ):
                    intersects_focus = False
                    for val in (entry.get("exon_indices") or {}).values():
                        try:
                            if int(val) in focus_exons:
                                intersects_focus = True
                                break
                        except Exception:
                            continue
                    if not intersects_focus:
                        continue
                refined_plan.append(entry)
                refined_comparisons.append(comp)
            plan = refined_plan
            comparisons = refined_comparisons
        else:
            refined_plan = []
            refined_comparisons = []
            for entry, comp in zip(plan, comparisons):
                if (
                    (entry.get("delta_direction") or "").strip().lower() == "context"
                    and bool(entry.get("covers_all_isoforms"))
                ):
                    continue
                refined_plan.append(entry)
                refined_comparisons.append(comp)
            plan = refined_plan
            comparisons = refined_comparisons

    def _entry_hits_focus(entry: Dict[str, Any]) -> bool:
        exon_idx_map = entry.get("exon_indices") or {}
        if targeted_exons:
            for iso_label, targets in targeted_exons.items():
                if not targets:
                    continue
                entry_idx = exon_idx_map.get(str(iso_label))
                if entry_idx is None:
                    continue
                try:
                    if int(entry_idx) in targets:
                        return True
                except Exception:
                    continue
            if not exon_idx_map:
                present_labels = {str(lbl) for lbl in entry.get("present_in") or [] if lbl}
                for iso_label, targets in targeted_exons.items():
                    if targets and iso_label in present_labels:
                        return True
            # Ordinal numbers on unrelated transcripts do not identify the
            # requested exon when a reference-specific target is available.
            if not (structured_goal or {}).get("default_exon_context_reference"):
                return False
            # A declared default exon context retains the existing global-focus
            # behavior for separate named objectives. Program-level selection
            # still binds each named route to its own reference.
        if isinstance(effective_focus_exon_idx, int):
            for idx_val in exon_idx_map.values():
                try:
                    if int(idx_val) == effective_focus_exon_idx:
                        return True
                except Exception:
                    continue
        if effective_primary_focus_exons:
            for idx_val in exon_idx_map.values():
                try:
                    if int(idx_val) in effective_primary_focus_exons:
                        return True
                except Exception:
                    continue
        return False

    def _preserve_discriminatory_unique_site(entry: Dict[str, Any]) -> bool:
        if single_isoform_run:
            return False
        uniqueness_flag = (entry.get("uniqueness") or "").strip().lower()
        if uniqueness_flag != "unique":
            return False
        delta_flag = (entry.get("delta_direction") or "").strip().lower()
        return delta_flag != "context"

    apply_focus_filter = explicit_focus_requested and (
        bool(targeted_exons)
        or bool(effective_primary_focus_exons)
        or isinstance(effective_focus_exon_idx, int)
    )
    if apply_focus_filter:
        filtered_plan: List[Dict[str, Any]] = []
        filtered_comparisons: List[Dict[str, Any]] = []
        for entry, comp in zip(plan, comparisons):
            # User-facing exon labels may not match transcript-local exon indices across
            # isoforms. Preserve isoform-discriminating unique junctions alongside the
            # exact focus hits so exon-skipping plans keep the relevant donor/acceptor pair.
            if _entry_hits_focus(entry) or _preserve_discriminatory_unique_site(entry):
                filtered_plan.append(entry)
                filtered_comparisons.append(comp)
        # Safety fallback: if strict focus leaves no sites, preserve prior unique-site behavior.
        if not filtered_plan:
            for entry, comp in zip(plan, comparisons):
                if _preserve_discriminatory_unique_site(entry):
                    filtered_plan.append(entry)
                    filtered_comparisons.append(comp)
                    continue
                if _entry_hits_focus(entry):
                    filtered_plan.append(entry)
                    filtered_comparisons.append(comp)
        plan = filtered_plan
        comparisons = filtered_comparisons

    def _co_skipping_exon_blocks() -> List[Tuple[int, int, Set[int]]]:
        if not isinstance(structured_goal, dict):
            return []
        raw_sources: List[Dict[str, Any]] = [
            objective
            for objective in isoform_objectives
            if isinstance(objective, dict)
        ]
        raw_sources.extend(
            program
            for program in structured_goal.get("design_programs") or []
            if isinstance(program, dict)
        )
        blocks: List[Tuple[int, int, Set[int]]] = []
        seen_blocks: Set[Tuple[int, ...]] = set()
        for source in raw_sources:
            exon_values = _normalize_exon_label_collection(source.get("exon_labels"))
            if len(exon_values) < 2:
                continue
            if str(source.get("desired_effect") or "").strip().lower() != "skipping":
                continue
            ordered = tuple(sorted({int(value) for value in exon_values}))
            if len(ordered) < 2 or ordered in seen_blocks:
                continue
            seen_blocks.add(ordered)
            blocks.append((ordered[0], ordered[-1], set(ordered)))
        return blocks

    def _entry_exon_index_values(entry: Dict[str, Any]) -> Set[int]:
        values: Set[int] = set()
        exon_idx_map = entry.get("exon_indices") or {}
        if isinstance(exon_idx_map, dict):
            for idx_val in exon_idx_map.values():
                try:
                    values.add(int(idx_val))
                except Exception:
                    continue
        try:
            if entry.get("exon_index") is not None:
                values.add(int(entry.get("exon_index")))
        except Exception:
            pass
        return values

    co_skip_blocks = _co_skipping_exon_blocks()
    if co_skip_blocks:
        outer_plan: List[Dict[str, Any]] = []
        outer_comparisons: List[Dict[str, Any]] = []
        for entry, comp in zip(plan, comparisons):
            site_kind = str(entry.get("site") or "").strip().lower()
            entry_indices = _entry_exon_index_values(entry)
            keep = False
            for first_exon, last_exon, _block in co_skip_blocks:
                if site_kind == "acceptor" and first_exon in entry_indices:
                    keep = True
                    break
                if site_kind == "donor" and last_exon in entry_indices:
                    keep = True
                    break
            if not keep:
                continue
            annotated = dict(entry)
            annotated["co_skipping_outer_site"] = True
            annotated["co_skipping_blocks"] = [
                sorted(block)
                for first_exon, last_exon, block in co_skip_blocks
                if (
                    (site_kind == "acceptor" and first_exon in entry_indices)
                    or (site_kind == "donor" and last_exon in entry_indices)
                )
            ]
            outer_plan.append(annotated)
            outer_comparisons.append(comp)
        if outer_plan:
            plan = outer_plan
            comparisons = outer_comparisons

    requested_focus_labels = []
    for owner in [structured_goal or {}, *isoform_objectives]:
        labels = owner.get("exon_labels")
        requested_focus_labels.extend(labels if isinstance(labels, list) else [labels])
        requested_focus_labels.append(owner.get("exon_label"))
    named_focus = any(isinstance(label, str) and label.strip()
                      and not _normalize_exon_label_collection(label)
                      for label in requested_focus_labels)
    if named_focus and explicit_focus_requested and not explicit_targets and not targeted_exons:
        # A named, unlocalized exon is not the ordinary exon sharing its digits,
        # nor permission to substitute the reference's other splice sites.
        return [], []

    if explicit_targets:
        explicit_plan_overrides_base = (
            _coerce_bool(structured_goal.get("focus_exons_only")) is True
            or named_focus
            or str(structured_goal.get("explicit_splice_targets_source") or "").strip().lower()
            in {"evaluation_targets", "clarification_answers", "clarification_answer"}
        )
        explicit_base_plan = [] if explicit_plan_overrides_base else plan
        explicit_plan = _explicit_splice_plan_from_targets(
            explicit_targets,
            isoform_transcripts,
            existing_plan=explicit_base_plan,
            primary_focus_exons=primary_focus_exons,
        )
        if explicit_plan_overrides_base:
            plan, comparisons = _merge_explicit_splice_plan_entries([], [], explicit_plan)
        else:
            plan, comparisons = _merge_explicit_splice_plan_entries(plan, comparisons, explicit_plan)

    return plan, comparisons


def _compute_gene_wide_exon_rankings(structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Rank gene-wide exons by transcript coverage and GTEx-weighted abundance for knockdown."""
    gene = structured_goal.get("gene_symbol")
    if not gene:
        return None
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")

    try:
        tx_listing = list_transcripts(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception as exc:  # pragma: no cover - network
        print(f"[warn] Failed to list transcripts for gene-wide knockdown: {exc}")
        return None
    if isinstance(tx_listing, dict) and tx_listing.get("error"):
        status = tx_listing.get("status") or "error"
        print(f"[warn] Transcript listing error ({status}): {tx_listing.get('error')}")
        return None

    transcripts = tx_listing.get("transcripts") or []
    if not transcripts:
        print("[warn] No transcripts found for gene-wide knockdown ranking.")
        return None

    weights: Dict[str, float] = {}
    selected_tissues: List[Dict[str, Any]] = []
    if species != "human":
        expr_payload = {"error": "gtex_unsupported_species", "species": species}
    else:
        try:
            expr_payload = gtex_transcript_expression(json.dumps(structured_goal, ensure_ascii=False))
        except Exception as exc:  # pragma: no cover - network
            expr_payload = {"error": str(exc)}
    if isinstance(expr_payload, dict) and not expr_payload.get("error"):
        for entry in expr_payload.get("expressions") or []:
            tid = (entry.get("transcript_id") or "").split(".", 1)[0]
            med = entry.get("median")
            try:
                med_val = float(med)
            except Exception:
                continue
            if med_val > 0:
                weights[tid] = med_val
        for tissue in expr_payload.get("tissues") or []:
            if isinstance(tissue, dict):
                selected_tissues.append({"id": tissue.get("id"), "label": tissue.get("label")})

    span_map: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    total_transcripts = 0
    total_weight = 0.0
    chrom_counts: Dict[str, int] = {}
    strand_counts: Dict[str, int] = {}
    exon_order_hint: Dict[Tuple[str, str, int, int], int] = {}
    terminal_coding_spans: Set[Tuple[str, str, int, int]] = set()

    for tx in transcripts:
        tx_id = tx.get("id")
        if not tx_id:
            continue
        total_transcripts += 1
        base_tid = tx_id.split(".", 1)[0]
        weight = weights.get(base_tid, 1.0 if weights else 1.0)
        total_weight += weight
        try:
            structure = _fetch_transcript_structure(tx_id)
        except (EnsemblServiceError, FrozenDependencyUnavailableError):
            raise
        except Exception as exc:  # pragma: no cover - network
            print(f"[warn] Skipping transcript {tx_id}: {exc}")
            continue
        chrom = structure.get("seq_region_name")
        strand_val = structure.get("strand")
        strand_char = "+" if int(strand_val or 1) == 1 else "-"
        if chrom:
            chrom_counts[str(chrom)] = chrom_counts.get(str(chrom), 0) + 1
        strand_counts[strand_char] = strand_counts.get(strand_char, 0) + 1
        exons_tx = structure.get("exons_tx") or []
        last_coding_idx = None
        coding_indices: List[int] = []
        for idx, exon in enumerate(exons_tx, 1):
            if exon.get("contains_coding"):
                last_coding_idx = idx
                coding_indices.append(idx)
        for idx, exon in enumerate(exons_tx, 1):
            try:
                start_bp = int(exon.get("start"))
                end_bp = int(exon.get("end"))
            except Exception:
                continue
            key = (str(chrom), strand_char, start_bp, end_bp)
            entry = span_map.setdefault(
                key,
                {
                    "chrom": str(chrom),
                    "strand": strand_char,
                    "start": start_bp,
                    "end": end_bp,
                    "count": 0,
                    "weight": 0.0,
                    "transcripts": set(),
                    "coding_count": 0,
                    "length": abs(end_bp - start_bp) + 1,
                    "phase": exon.get("phase"),
                    "end_phase": exon.get("end_phase"),
                },
            )
            entry["count"] += 1
            entry["weight"] += weight
            entry["transcripts"].add(tx_id)
            if exon.get("contains_coding"):
                entry["coding_count"] += 1
                # Treat first and last coding exons as terminal for PTC heuristic
                if coding_indices:
                    first_coding_idx = coding_indices[0]
                else:
                    first_coding_idx = None
                if (
                    (last_coding_idx is not None and idx == last_coding_idx)
                    or (first_coding_idx is not None and idx == first_coding_idx)
                ):
                    terminal_coding_spans.add(key)
            exon_order_hint.setdefault(key, idx)

    if not span_map:
        return None

    most_common_chrom = max(chrom_counts.items(), key=lambda kv: kv[1])[0] if chrom_counts else None
    most_common_strand = max(strand_counts.items(), key=lambda kv: kv[1])[0] if strand_counts else "+"
    if total_weight <= 0:
        total_weight = float(total_transcripts or 1)

    exons_ranked: List[Dict[str, Any]] = []
    for entry in span_map.values():
        count = entry["count"]
        weight_sum = entry["weight"]
        fraction = float(count) / float(total_transcripts) if total_transcripts else 0.0
        expr_fraction = float(weight_sum) / float(total_weight) if total_weight else None
        length = entry.get("length")
        coding_count = entry.get("coding_count", 0)
        is_terminal_coding = (entry["chrom"], entry["strand"], entry["start"], entry["end"]) in terminal_coding_spans
        length_mod3 = None
        try:
            length_mod3 = length % 3 if length is not None else None
        except Exception:
            length_mod3 = None
        ptc_likely = bool(
            coding_count > 0
            and not is_terminal_coding
            and length is not None
            and length_mod3 is not None
            and length_mod3 != 0
        )
        exons_ranked.append(
            {
                "chrom": entry["chrom"],
                "strand": entry["strand"],
                "start": entry["start"],
                "end": entry["end"],
                "frequency": count,
                "fraction": fraction,
                "expression_weight": weight_sum,
                "expression_fraction": expr_fraction,
                "transcripts": sorted(entry["transcripts"]),
                "coding_count": coding_count,
                "length": length,
                "length_mod3": length_mod3,
                "ptc_likely": ptc_likely,
                "terminal_coding": is_terminal_coding,
                "order_hint": exon_order_hint.get((entry["chrom"], entry["strand"], entry["start"], entry["end"])),
            }
        )

    exons_ranked.sort(
        key=lambda x: (
            -(x["expression_fraction"] if isinstance(x.get("expression_fraction"), (int, float)) else -1),
            -x["frequency"],
            x.get("order_hint") if x.get("order_hint") is not None else x["start"],
            x["end"],
        )
    )

    bed_rows: List[List[Any]] = []
    ptc_candidates: List[Dict[str, Any]] = []
    ptc_bed_rows: List[List[Any]] = []
    for idx, exon in enumerate(exons_ranked, 1):
        chrom = exon["chrom"] or most_common_chrom or "chr?"
        strand = exon["strand"] or most_common_strand or "+"
        start0 = max(0, int(exon["start"]) - 1)
        end_bp = int(exon["end"])
        label = f"exon_rank{idx}"
        bed_rows.append([chrom, start0, end_bp, label, 0, strand])
        if exon.get("ptc_likely"):
            ptc_entry = dict(exon)
            ptc_entry["label"] = label
            ptc_candidates.append(ptc_entry)
            ptc_bed_rows.append([chrom, start0, end_bp, f"ptc_{label}", 0, strand])

    return {
        "exons": exons_ranked,
        "ptc_candidates": ptc_candidates,
        "tissues": selected_tissues,
        "weights_available": bool(weights),
        "bed_rows": bed_rows,
        "ptc_bed_rows": ptc_bed_rows,
        "chrom_hint": most_common_chrom,
        "strand_hint": most_common_strand,
        "transcript_count": total_transcripts,
    }


def _build_canonical_ptc_candidates(
    structured_goal: Dict[str, Any], gene_wide: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Return canonical PTC candidates and BED rows for knockdown/NMD targeting."""

    def _span_key_variants(chrom: Any, strand: str, start: int, end: int) -> Set[Tuple[str, str, int, int]]:
        chrom_short, chrom_norm = _normalize_chromosome_label(chrom)
        variants = []
        for cand in (chrom_norm, chrom_short, chrom):
            if cand:
                variants.append(str(cand))
        if chrom_short and not str(chrom_short).startswith("chr"):
            variants.append(f"chr{chrom_short}")
        return {(c, strand, int(start), int(end)) for c in variants}

    def _exon_strand(val: Any, default: str = "+") -> str:
        try:
            if int(val) == -1:
                return "-"
        except Exception:
            pass
        if str(val).strip() == "-":
            return "-"
        return default

    gene = structured_goal.get("gene_symbol")
    if not gene or not gene_wide:
        return None
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")

    try:
        tx_listing = list_transcripts(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception as exc:  # pragma: no cover - network
        print(f"[warn] Failed to list transcripts for canonical PTC selection: {exc}")
        return None
    if isinstance(tx_listing, dict) and tx_listing.get("error"):
        print(f"[warn] Transcript listing error: {tx_listing.get('error')}")
        return None

    transcripts = tx_listing.get("transcripts") or []
    if not transcripts:
        return None

    canonical_entry = next((t for t in transcripts if t.get("is_canonical")), None)
    canonical_struct: Optional[Dict[str, Any]] = None

    def _tx_length(struct: Dict[str, Any]) -> int:
        total = 0
        for ex in struct.get("exons_tx") or []:
            try:
                total += abs(int(ex.get("end")) - int(ex.get("start"))) + 1
            except Exception:
                continue
        return total

    if canonical_entry and canonical_entry.get("id"):
        try:
            canonical_struct = _fetch_transcript_structure(canonical_entry["id"])
        except EnsemblServiceError:
            raise
        except Exception as exc:  # pragma: no cover - network
            print(f"[warn] Failed to fetch canonical transcript {canonical_entry['id']}: {exc}")
            canonical_struct = None

    if canonical_struct is None:
        longest: Optional[Tuple[int, Dict[str, Any], Dict[str, Any]]] = None
        for tx in transcripts:
            tid = tx.get("id")
            if not tid:
                continue
            try:
                struct = _fetch_transcript_structure(tid)
            except EnsemblServiceError:
                raise
            except Exception:
                continue
            tx_len = _tx_length(struct)
            if longest is None or tx_len > longest[0]:
                longest = (tx_len, tx, struct)
        if longest:
            canonical_entry = longest[1]
            canonical_struct = longest[2]

    if canonical_struct is None or canonical_entry is None:
        return None

    genome = _load_genome_fasta(species)
    if not genome:
        return None

    strand_val = canonical_struct.get("strand")
    strand_char = "+" if int(strand_val or 1) == 1 else "-"
    chrom_hint = canonical_struct.get("seq_region_name") or gene_wide.get("chrom_hint")

    gene_wide_map: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    for exon in gene_wide.get("exons") or []:
        try:
            start = int(exon.get("start"))
            end = int(exon.get("end"))
        except Exception:
            continue
        exon_strand_char = _exon_strand(exon.get("strand") or gene_wide.get("strand_hint"), strand_char)
        span_keys = _span_key_variants(exon.get("chrom") or chrom_hint, exon_strand_char, start, end)
        for key in span_keys:
            gene_wide_map[key] = exon

    coding_indices = [idx for idx, ex in enumerate(canonical_struct.get("exons_tx") or [], 1) if ex.get("contains_coding")]
    if not coding_indices:
        return None
    first_coding_idx = min(coding_indices)
    last_coding_idx = max(coding_indices)

    candidates: List[Dict[str, Any]] = []
    exons_tx = canonical_struct.get("exons_tx") or []
    for idx, exon in enumerate(exons_tx, 1):
        if not exon.get("contains_coding"):
            continue
        # Skip first and terminal coding exons for NMD targeting
        if idx == first_coding_idx or idx == last_coding_idx:
            continue
        try:
            start_bp = int(exon.get("start"))
            end_bp = int(exon.get("end"))
        except Exception:
            continue
        length = abs(end_bp - start_bp) + 1
        if length % 3 == 0:
            continue
        exon_strand_char = _exon_strand(exon.get("strand"), strand_char)
        chrom_val = exon.get("seq_region_name") or canonical_struct.get("seq_region_name") or chrom_hint
        span_keys = _span_key_variants(chrom_val, exon_strand_char, start_bp, end_bp)
        if not span_keys:
            continue
        chrom_label = None
        metadata = None
        for key in sorted(span_keys):
            if key in gene_wide_map:
                metadata = gene_wide_map[key]
                chrom_label = key[0]
                break
        if chrom_label is None and span_keys:
            chrom_label = sorted(span_keys)[0][0]
        canonical_id = canonical_entry.get("id")
        candidate = {
            "chrom": chrom_label,
            "strand": exon_strand_char,
            "start": start_bp,
            "end": end_bp,
            "canonical_index": idx,
            "length": length,
            "length_mod3": length % 3,
            "ptc_likely": True,
            "transcripts": [canonical_id] if canonical_id else [],
            "coding_count": 1,
        }
        if metadata:
            for field in (
                "frequency",
                "fraction",
                "expression_weight",
                "expression_fraction",
                "transcripts",
                "coding_count",
                "length",
                "length_mod3",
                "ptc_likely",
                "terminal_coding",
                "order_hint",
            ):
                if field in metadata and metadata.get(field) is not None:
                    candidate[field] = metadata[field]
            meta_txs = metadata.get("transcripts")
            if isinstance(meta_txs, list):
                merged = {tx for tx in (candidate.get("transcripts") or []) if tx}
                merged.update(str(tx) for tx in meta_txs if tx)
                if merged:
                    candidate["transcripts"] = sorted(merged)
        candidates.append(candidate)

    if not candidates:
        if os.environ.get("PTC_DEBUG"):
            print(f"[ptc] No canonical PTC-length exons found for {gene}")
        return None

    sim_map = _simulate_ptc_after_skipping(canonical_struct, genome)
    kept: List[Dict[str, Any]] = []
    for cand in candidates:
        span_keys = _span_key_variants(cand.get("chrom"), cand.get("strand"), cand.get("start"), cand.get("end"))
        sim_result = None
        matched_chrom = None
        for key in span_keys:
            sim_result = sim_map.get(key)
            if sim_result:
                matched_chrom = key[0]
                break
        if not sim_result:
            continue
        if sim_result.get("nmd_predicted") or sim_result.get("premature_stop"):
            cand.update(sim_result)
            if matched_chrom:
                cand["chrom"] = matched_chrom
            kept.append(cand)

    if not kept:
        if os.environ.get("PTC_DEBUG"):
            print(f"[ptc] No simulated stops after skipping canonical exons for {gene}")
        return None

    ptc_bed_rows: List[List[Any]] = []
    seen_idx: Set[int] = set()
    for ex in sorted(kept, key=lambda e: int(e.get("canonical_index", 0))):
        idx_val = int(ex.get("canonical_index", 0))
        if idx_val in seen_idx:
            continue
        seen_idx.add(idx_val)
        chrom = ex.get("chrom") or chrom_hint or gene_wide.get("chrom_hint")
        strand = ex.get("strand") or strand_char
        start0 = max(0, int(ex.get("start")) - 1)
        end_bp = int(ex.get("end"))
        ptc_bed_rows.append([chrom, start0, end_bp, f"exon{idx_val}", 0, strand])

    return {
        "ptc_candidates": kept,
        "ptc_bed_rows": ptc_bed_rows,
        "chrom_hint": chrom_hint,
        "strand_hint": strand_char,
        "canonical_transcript_id": canonical_entry.get("id"),
    }


def _ensure_ptc_splice_plan(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    *,
    user_request: Optional[str] = None,
) -> bool:
    if not isinstance(structured_goal, dict):
        return False

    if not _coerce_bool(structured_goal.get("run_splice_router")):
        return False

    existing_plan = structured_goal.get("splice_site_plan")
    if isinstance(existing_plan, list) and existing_plan:
        return False

    ptc_isoforms = structured_goal.get("ptc_isoform_transcripts")
    ptc_candidates = structured_goal.get("ptc_candidates") or []
    gene_wide = structured_goal.get("gene_wide_exons") or {}

    if not ptc_isoforms and not ptc_candidates:
        return False

    ptc_hints: List[Dict[str, Any]] = []

    if not ptc_isoforms:
        iso_label = None
        for cand in ptc_candidates:
            txs = cand.get("transcripts")
            if isinstance(txs, list) and txs:
                iso_label = str(txs[0])
                break
        if not iso_label:
            gene_symbol = structured_goal.get("gene_symbol") or "GENE"
            iso_label = f"{gene_symbol}-canonical"

        strand_hint = gene_wide.get("strand_hint")
        if not strand_hint:
            for cand in ptc_candidates:
                if cand.get("strand") is not None:
                    strand_hint = cand.get("strand")
                    break
        strand_hint = "-" if str(strand_hint).strip() in {"-", "-1"} else "+"

        chrom_hint = gene_wide.get("chrom_hint")
        if not chrom_hint:
            for cand in ptc_candidates:
                chrom_hint = cand.get("chrom")
                if chrom_hint:
                    break

        exons_tx: List[Dict[str, Any]] = []
        sites: List[Dict[str, Any]] = []
        fallback_index = 1
        for cand in ptc_candidates:
            idx_val = None
            for key in ("canonical_index", "index", "exon_index", "order_hint"):
                raw_val = cand.get(key)
                if raw_val is None:
                    continue
                try:
                    idx_val = int(raw_val)
                    break
                except Exception:
                    idx_val = None
            if idx_val is None:
                idx_val = fallback_index
                fallback_index += 1
            try:
                start_bp = int(cand.get("start"))
                end_bp = int(cand.get("end"))
            except Exception:
                continue
            chrom_val = cand.get("chrom") or chrom_hint
            strand_val = cand.get("strand") or strand_hint
            strand_norm = "-" if str(strand_val).strip() in {"-", "-1"} else "+"
            exons_tx.append(
                {
                    "index": idx_val,
                    "start": start_bp,
                    "end": end_bp,
                    "seq_region_name": chrom_val,
                    "contains_coding": True,
                }
            )
            acceptor = end_bp if strand_norm == "-" else start_bp
            donor = start_bp if strand_norm == "-" else end_bp
            sites.append(
                {
                    "exon_index": idx_val,
                    "chrom": chrom_val,
                    "strand": strand_norm,
                    "acceptor": acceptor,
                    "donor": donor,
                    "coding": True,
                    "acceptor_plan_ok": True,
                    "donor_plan_ok": True,
                }
            )
            ptc_hints.append(
                {
                    "isoform_label": iso_label,
                    "site_hint": f"Exon {idx_val} splice junction (PTC/NMD heuristic)",
                    "desired_delta": "decrease",
                    "exon_label": idx_val,
                    "notes": "Frameshift on skipping -> likely PTC before final junction.",
                }
            )
        if not exons_tx:
            return False
        ptc_isoforms = {
            iso_label: {
                "transcript_id": iso_label,
                "chrom": chrom_hint,
                "strand": strand_hint,
                "exons_tx": exons_tx,
                "sites": sites,
            }
        }
        structured_goal["ptc_isoform_transcripts"] = ptc_isoforms
        final_payload["ptc_isoform_transcripts"] = ptc_isoforms

    if not isinstance(ptc_isoforms, dict) or not ptc_isoforms:
        return False

    iso_labels = list(ptc_isoforms.keys())
    if not ptc_hints and ptc_candidates:
        iso_label_primary = iso_labels[0]
        fallback_index = 1
        for cand in ptc_candidates:
            idx_val = None
            for key in ("canonical_index", "index", "exon_index", "order_hint"):
                raw_val = cand.get(key)
                if raw_val is None:
                    continue
                try:
                    idx_val = int(raw_val)
                    break
                except Exception:
                    idx_val = None
            if idx_val is None:
                idx_val = fallback_index
                fallback_index += 1
            ptc_hints.append(
                {
                    "isoform_label": iso_label_primary,
                    "site_hint": f"Exon {idx_val} splice junction (PTC/NMD heuristic)",
                    "desired_delta": "decrease",
                    "exon_label": idx_val,
                    "notes": "Frameshift on skipping -> likely PTC before final junction.",
                }
            )

    structured_goal.setdefault("splice_isoform_objectives", [])
    isoform_objectives = structured_goal.get("splice_isoform_objectives") or []
    for iso_label in iso_labels:
        if any(obj.get("isoform_label") == iso_label for obj in isoform_objectives):
            continue
        isoform_objectives.append(
            {
                "isoform_label": iso_label,
                "desired_abundance": "decrease",
                "role": "context",
                "rationale": "Reduce gene expression via splice redirection to induce PTC/NMD.",
            }
        )
    structured_goal["splice_isoform_objectives"] = isoform_objectives
    final_payload["splice_isoform_objectives"] = isoform_objectives

    if ptc_hints:
        structured_goal.setdefault("site_direction_hints", [])
        existing_hints = structured_goal.get("site_direction_hints") or []
        existing_keys = {
            (hint.get("isoform_label"), hint.get("exon_label"), hint.get("desired_delta"))
            for hint in existing_hints
            if isinstance(hint, dict)
        }
        for hint in ptc_hints:
            key = (hint.get("isoform_label"), hint.get("exon_label"), hint.get("desired_delta"))
            if key not in existing_keys:
                existing_hints.append(hint)
                existing_keys.add(key)
        structured_goal["site_direction_hints"] = existing_hints
        final_payload["site_direction_hints"] = existing_hints

    splice_plan, splice_comparisons = _compute_splice_site_plan(
        isoform_objectives,
        ptc_isoforms,
        structured_goal,
    )
    structured_goal["splice_site_plan"] = splice_plan
    final_payload["splice_site_plan"] = splice_plan
    if splice_comparisons:
        structured_goal["splice_site_comparisons"] = splice_comparisons
        final_payload["splice_site_comparisons"] = splice_comparisons

    if splice_plan:
        steric_regions = _compute_steric_regions(splice_plan, ptc_isoforms, structured_goal)
        if steric_regions:
            structured_goal["steric_regions"] = steric_regions
            final_payload["steric_regions"] = steric_regions
        strategy_analysis = _generate_splice_strategy_analysis(
            structured_goal,
            ptc_isoforms,
            splice_plan,
            isoform_objectives,
            user_request=user_request,
        )
        if isinstance(strategy_analysis, dict):
            if strategy_analysis.get("error"):
                structured_goal["splice_strategy_analysis_error"] = strategy_analysis
                final_payload["splice_strategy_analysis_error"] = strategy_analysis
            else:
                structured_goal["splice_strategy_analysis"] = strategy_analysis
                final_payload["splice_strategy_analysis"] = strategy_analysis

    return bool(splice_plan)


def _ensure_knockdown_splice_strategy(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    *,
    user_request: Optional[str] = None,
) -> Dict[str, Any]:
    """Ensure splice-routing metadata exists for steric splice-switching knockdown requests."""
    if not isinstance(structured_goal, dict) or not isinstance(final_payload, dict):
        return {}
    if (structured_goal.get("intent") or "").strip().lower() != "knockdown":
        return {}
    if not _coerce_bool(structured_goal.get("run_splice_router")):
        return {}

    result: Dict[str, Any] = {}

    gene_wide = structured_goal.get("gene_wide_exons")
    if not isinstance(gene_wide, dict) or not isinstance(gene_wide.get("exons"), list) or not gene_wide.get("exons"):
        try:
            gene_wide = _compute_gene_wide_exon_rankings(structured_goal)
        except EnsemblServiceError:
            raise
        except Exception as exc:
            print(f"[warn] Failed to compute gene-wide exon rankings for knockdown splice strategy: {exc}")
            gene_wide = None
        if isinstance(gene_wide, dict) and gene_wide.get("exons"):
            structured_goal["gene_wide_exons"] = gene_wide
            final_payload["gene_wide_exons"] = gene_wide
            result["gene_wide_exons"] = gene_wide

    ptc_candidates = structured_goal.get("ptc_candidates")
    ptc_bed_rows = structured_goal.get("ptc_bed_rows")
    if not isinstance(ptc_candidates, list) or not ptc_candidates:
        canonical_ptc = None
        if isinstance(gene_wide, dict) and gene_wide.get("exons"):
            try:
                canonical_ptc = _build_canonical_ptc_candidates(structured_goal, gene_wide)
            except EnsemblServiceError:
                raise
            except Exception as exc:
                print(f"[warn] Failed to build canonical PTC candidates: {exc}")
                canonical_ptc = None

        selected_ptc = None
        if isinstance(canonical_ptc, dict) and canonical_ptc.get("ptc_candidates"):
            selected_ptc = canonical_ptc
            structured_goal["ptc_candidate_source"] = "canonical"
            final_payload["ptc_candidate_source"] = "canonical"
            result["ptc_candidate_source"] = "canonical"
        elif isinstance(gene_wide, dict) and gene_wide.get("ptc_candidates"):
            selected_ptc = {
                "ptc_candidates": deepcopy(gene_wide.get("ptc_candidates") or []),
                "ptc_bed_rows": deepcopy(gene_wide.get("ptc_bed_rows") or []),
            }
            structured_goal["ptc_candidate_source"] = "gene_wide"
            final_payload["ptc_candidate_source"] = "gene_wide"
            result["ptc_candidate_source"] = "gene_wide"

        if isinstance(selected_ptc, dict):
            ptc_candidates = selected_ptc.get("ptc_candidates") or []
            ptc_bed_rows = selected_ptc.get("ptc_bed_rows") or []
            if ptc_candidates:
                structured_goal["ptc_candidates"] = deepcopy(ptc_candidates)
                final_payload["ptc_candidates"] = deepcopy(ptc_candidates)
                result["ptc_candidates"] = deepcopy(ptc_candidates)
            if ptc_bed_rows:
                structured_goal["ptc_bed_rows"] = deepcopy(ptc_bed_rows)
                final_payload["ptc_bed_rows"] = deepcopy(ptc_bed_rows)
                result["ptc_bed_rows"] = deepcopy(ptc_bed_rows)
            if canonical_ptc and selected_ptc is canonical_ptc:
                for key in ("chrom_hint", "strand_hint", "canonical_transcript_id"):
                    value = canonical_ptc.get(key)
                    if value is not None:
                        structured_goal[key] = value
                        final_payload[key] = value
                        result[key] = value

    ensured = _ensure_ptc_splice_plan(structured_goal, final_payload, user_request=user_request)
    if not ensured:
        return result

    for key in (
        "splice_isoform_objectives",
        "site_direction_hints",
        "ptc_isoform_transcripts",
        "splice_site_plan",
        "splice_site_comparisons",
        "steric_regions",
        "splice_strategy_analysis",
        "splice_strategy_analysis_error",
    ):
        value = structured_goal.get(key)
        if value is not None:
            result[key] = deepcopy(value)
    return result


def _load_genome_fasta(species: str) -> Optional[Fasta]:
    try:
        fasta_path = get_species_config(species).genome_fasta
        return Fasta(fasta_path, rebuild=False, one_based_attributes=True)
    except Exception as exc:
        print(f"[warn] Failed to load genome FASTA: {exc}")
        return None


def _simulate_ptc_after_skipping(
    transcript: Dict[str, Any],
    genome: Optional[Fasta],
    *,
    exon_keys: Optional[Set[Tuple[str, str, int, int]]] = None,
) -> Dict[Tuple[str, str, int, int], Dict[str, Any]]:
    """Compute conditional sequence consequences with explicit reference coordinates."""
    from aso_agents.exon_skip_consequences import simulate_exon_skips
    return simulate_exon_skips(transcript, genome, exon_keys)


def _typed_splice_effect(value: Any) -> str:
    """Read the canonical outcome enum; biological prose is interpreted at intake."""
    return value if isinstance(value, str) and value in {"skipping", "inclusion"} else ""


def _splice_effect_from_objective(objective: Dict[str, Any]) -> str:
    if not isinstance(objective, dict):
        return ""
    return _typed_splice_effect(objective.get("desired_effect")) or _typed_splice_effect(objective.get("desired_splice_effect"))


def _splice_objective_has_concrete_isoform_scope(objective: Dict[str, Any]) -> bool:
    if not isinstance(objective, dict):
        return False
    scope = _normalize_splice_objective_scope(objective.get("objective_scope"))
    if scope in {"aggregate_class", "default_exon_context"}:
        return False
    for field in (
        "isoform_label",
        "transcript_label",
        "transcript_id",
        "target_transcript_id",
        "ensembl_transcript_id",
        "transcript",
        "reference_accession",
        "snapgene_path",
    ):
        if str(objective.get(field) or "").strip():
            return True
    return _objective_uses_snapgene(objective, {})


def _default_splice_effect_for_placeholder_check(structured_goal: Dict[str, Any]) -> str:
    if not isinstance(structured_goal, dict):
        return ""
    goal_effect = _typed_splice_effect(structured_goal.get("desired_effect"))
    if goal_effect:
        return goal_effect
    raw_programs = structured_goal.get("design_programs")
    if isinstance(raw_programs, list):
        for program in raw_programs:
            if not isinstance(program, dict):
                continue
            effect = _typed_splice_effect(program.get("desired_effect"))
            if effect:
                return effect
    return ""


def _splice_objective_is_exon_only_placeholder(
    objective: Dict[str, Any],
    *,
    default_effect: str = "",
) -> bool:
    if not isinstance(objective, dict):
        return False
    scope = _normalize_splice_objective_scope(objective.get("objective_scope"))
    if scope == "aggregate_class":
        return False
    if _splice_objective_has_concrete_isoform_scope(objective):
        return False
    exon_labels: List[int] = []
    for field in ("exon_labels", "exon_label"):
        exon_labels.extend(
            exon_label
            for exon_label in _normalize_exon_label_collection(objective.get(field))
            if exon_label not in exon_labels
        )
    if not exon_labels:
        return False
    if scope == "default_exon_context":
        return True
    return bool(_splice_effect_from_objective(objective) or default_effect)


def _splice_objectives_are_exon_only_placeholders(structured_goal: Dict[str, Any]) -> bool:
    objectives = structured_goal.get("splice_isoform_objectives") if isinstance(structured_goal, dict) else None
    if not isinstance(objectives, list) or not objectives:
        return False
    objective_dicts = [item for item in objectives if isinstance(item, dict)]
    if len(objective_dicts) != len(objectives):
        return False
    default_effect = _default_splice_effect_for_placeholder_check(structured_goal)
    return all(
        _splice_objective_is_exon_only_placeholder(item, default_effect=default_effect)
        for item in objective_dicts
    )


def _site_hints_have_concrete_isoform_scope(structured_goal: Dict[str, Any]) -> bool:
    hints = structured_goal.get("site_direction_hints") if isinstance(structured_goal, dict) else None
    if not isinstance(hints, list):
        return False
    for hint in hints:
        if not isinstance(hint, dict):
            continue
        if str(hint.get("isoform_label") or hint.get("transcript_id") or "").strip():
            return True
    return False


def _collect_splice_target_exon_effects(structured_goal: Dict[str, Any]) -> List[Tuple[int, str]]:
    if not isinstance(structured_goal, dict):
        return []

    ordered_exons: List[int] = []
    effect_by_exon: Dict[int, str] = {}
    goal_effect = _typed_splice_effect(structured_goal.get("desired_effect"))

    def _add_exon_target(exon_label: Optional[int], desired_effect: Optional[str]) -> None:
        if not isinstance(exon_label, int) or exon_label <= 0:
            return
        effect_norm = _typed_splice_effect(desired_effect)
        if effect_norm not in {"skipping", "inclusion"}:
            effect_norm = goal_effect if goal_effect in {"skipping", "inclusion"} else ""
        if exon_label not in effect_by_exon:
            ordered_exons.append(exon_label)
            effect_by_exon[exon_label] = effect_norm
        elif not effect_by_exon[exon_label] and effect_norm:
            effect_by_exon[exon_label] = effect_norm

    raw_programs = structured_goal.get("design_programs")
    intron_kinds = {"intron_retention", "intron_excision"}
    has_intron_program = isinstance(raw_programs, list) and any(
        isinstance(program, dict) and (program.get("splice_event") or {}).get("event_type") in intron_kinds
        for program in raw_programs
    )
    # When intron programs are present, aggregate exon ordinals can name their
    # flanking boundaries. They do not request exon-included/skipped isoforms.
    # Independent exon programs and explicitly supplied objectives below keep
    # their own context; ordinary legacy exon-only goals retain the fallback.
    if not has_intron_program:
        for exon_label in _normalize_exon_label_collection(structured_goal.get("exon_labels")):
            _add_exon_target(exon_label, structured_goal.get("desired_effect"))
        for exon_label in _normalize_exon_label_collection(structured_goal.get("exon_label")):
            _add_exon_target(exon_label, structured_goal.get("desired_effect"))

    if isinstance(raw_programs, list):
        for program in raw_programs:
            if not isinstance(program, dict):
                continue
            if (program.get("splice_event") or {}).get("event_type") in intron_kinds:
                continue
            intent = str(program.get("intent") or structured_goal.get("intent") or "").strip().lower()
            if intent != "splice_modulation" and not any(
                _coerce_bool(program.get(flag)) is True for flag in ("run_splice_eval", "run_splice_router")
            ):
                continue
            program_effect = program.get("desired_effect")
            for exon_label in _normalize_exon_label_collection(program.get("exon_labels")):
                _add_exon_target(exon_label, program_effect)
            for exon_label in _normalize_exon_label_collection(program.get("exon_label")):
                _add_exon_target(exon_label, program_effect)

    raw_objectives = structured_goal.get("splice_isoform_objectives")
    if isinstance(raw_objectives, list):
        for objective in raw_objectives:
            if not isinstance(objective, dict):
                continue
            objective_effect = _splice_effect_from_objective(objective)
            for exon_label in _normalize_exon_label_collection(objective.get("exon_labels")):
                _add_exon_target(exon_label, objective_effect)
            for exon_label in _normalize_exon_label_collection(objective.get("exon_label")):
                _add_exon_target(exon_label, objective_effect)

    return [(exon_label, effect_by_exon.get(exon_label, "")) for exon_label in ordered_exons]


def _default_splice_objective_pair(
    gene: str,
    exon_label: int,
    desired_effect: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    inclusion_label = f"{gene} full-length (exon {exon_label} included)"
    skipped_label = f"{gene} Δ{exon_label} (exon {exon_label} skipped)"

    if desired_effect == "skipping":
        inclusion_abundance = "decrease"
        skipped_abundance = "increase"
        inclusion_role = "context"
        skipped_role = "context"
        inclusion_rationale = f"Reduce exon {exon_label} inclusion to enable skipping."
        skipped_rationale = f"Promote the exon {exon_label}-skipped isoform."
    elif desired_effect == "inclusion":
        inclusion_abundance = "increase"
        skipped_abundance = "decrease"
        inclusion_role = "context"
        skipped_role = "context"
        inclusion_rationale = f"Increase exon {exon_label} inclusion."
        skipped_rationale = f"Suppress the exon {exon_label}-skipped isoform."
    else:
        inclusion_abundance = "increase"
        skipped_abundance = "decrease"
        inclusion_role = "context"
        skipped_role = "context"
        inclusion_rationale = f"Modulate exon {exon_label} inclusion."
        skipped_rationale = f"Limit the exon {exon_label}-skipped isoform."

    return (
        {
            "isoform_label": inclusion_label,
            "desired_abundance": inclusion_abundance,
            "role": inclusion_role,
            "rationale": inclusion_rationale,
        },
        {
            "isoform_label": skipped_label,
            "desired_abundance": skipped_abundance,
            "role": skipped_role,
            "rationale": skipped_rationale,
        },
    )


def _supplement_splice_context_from_exon_targets(structured_goal: Dict[str, Any]) -> None:
    if not isinstance(structured_goal, dict):
        return
    if (structured_goal.get("intent") or "").strip().lower() != "splice_modulation":
        return

    gene = str(structured_goal.get("gene_symbol") or "").strip()
    if not gene:
        return

    exon_targets = _collect_splice_target_exon_effects(structured_goal)
    if not exon_targets:
        return

    objectives = (
        [deepcopy(item) for item in structured_goal.get("splice_isoform_objectives") if isinstance(item, dict)]
        if isinstance(structured_goal.get("splice_isoform_objectives"), list)
        else []
    )
    existing_objective_labels = {
        str(item.get("isoform_label") or "").strip()
        for item in objectives
        if str(item.get("isoform_label") or "").strip()
    }
    default_objective_pairs = [
        _default_splice_objective_pair(gene, exon_label, desired_effect)
        for exon_label, desired_effect in exon_targets
    ]
    default_objective_labels = {
        str(obj.get("isoform_label") or "").strip()
        for pair in default_objective_pairs
        for obj in pair
        if str(obj.get("isoform_label") or "").strip()
    }
    placeholder_only_objectives = _splice_objectives_are_exon_only_placeholders(structured_goal)
    if objectives and placeholder_only_objectives:
        structured_goal.setdefault("isoform_scope_source", "default_exon_splice_context")
        structured_goal.setdefault("focus_exons_only", True)
        return
    if objectives and not placeholder_only_objectives and not (existing_objective_labels & default_objective_labels):
        return

    hints = (
        [deepcopy(item) for item in structured_goal.get("site_direction_hints") if isinstance(item, dict)]
        if isinstance(structured_goal.get("site_direction_hints"), list)
        else []
    )
    existing_hint_keys: Set[Tuple[str, int, str]] = set()
    for hint in hints:
        isoform_label = str(hint.get("isoform_label") or "").strip()
        exon_label = hint.get("exon_label")
        desired_delta = str(hint.get("desired_delta") or "").strip().lower()
        if isoform_label and isinstance(exon_label, int) and desired_delta in {"increase", "decrease"}:
            existing_hint_keys.add((isoform_label, int(exon_label), desired_delta))

    added_objective = False
    added_hint = False
    for (exon_label, desired_effect), (inclusion_objective, skipped_objective) in zip(exon_targets, default_objective_pairs):
        inclusion_label = str(inclusion_objective["isoform_label"])

        for objective in (inclusion_objective, skipped_objective):
            objective_label = str(objective.get("isoform_label") or "").strip()
            if not objective_label or objective_label in existing_objective_labels:
                continue
            objectives.append(objective)
            existing_objective_labels.add(objective_label)
            added_objective = True

        desired_delta = ""
        if desired_effect == "skipping":
            desired_delta = "decrease"
        elif desired_effect == "inclusion":
            desired_delta = "increase"
        if desired_delta:
            hint_key = (inclusion_label, int(exon_label), desired_delta)
            if hint_key not in existing_hint_keys:
                hints.append(
                    {
                        "isoform_label": inclusion_label,
                        "site_hint": f"Exon {int(exon_label)} splice junctions ({gene} canonical transcript)",
                        "desired_delta": desired_delta,
                        "exon_label": int(exon_label),
                        "notes": "Synthesized from exon-targeted splice-modulation design context.",
                    }
                )
                existing_hint_keys.add(hint_key)
                added_hint = True

    if added_objective:
        structured_goal["splice_isoform_objectives"] = objectives
    if added_hint:
        structured_goal["site_direction_hints"] = hints
    if (added_objective or added_hint) and not str(structured_goal.get("isoform_scope_source") or "").strip():
        structured_goal["isoform_scope_source"] = "resolver_inferred"


def _seed_default_isoform_objectives(structured_goal: Dict[str, Any]) -> None:
    """Populate splice_isoform_objectives when none were provided."""
    if not isinstance(structured_goal, dict):
        return
    if structured_goal.get("splice_isoform_objectives"):
        if (
            (structured_goal.get("intent") or "").strip().lower() == "splice_modulation"
            and _splice_objectives_are_exon_only_placeholders(structured_goal)
        ):
            structured_goal.setdefault("isoform_scope_source", "default_exon_splice_context")
        return
    if (
        (structured_goal.get("intent") or "").strip().lower() == "splice_modulation"
        and _coerce_bool(structured_goal.get("focus_exons_only")) is True
        and _collect_splice_target_exon_effects(structured_goal)
        and not structured_goal.get("requested_isoform_labels")
        and not structured_goal.get("explicit_splice_targets")
    ):
        structured_goal.setdefault("isoform_scope_source", "default_exon_splice_context")
        return
    _supplement_splice_context_from_exon_targets(structured_goal)


def _should_seed_default_splice_context(structured_goal: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    # The biological objective may be knockdown while the mechanism is exon
    # skipping. An exon-only splice objective still needs transcript context;
    # the downstream scope and splice-evaluation guards remain authoritative.
    if ((structured_goal.get("intent") or "").strip().lower() != "splice_modulation"
            and not _splice_objectives_are_exon_only_placeholders(structured_goal)):
        return False
    if structured_goal.get("splice_isoform_objectives") and not _splice_objectives_are_exon_only_placeholders(structured_goal):
        return False
    if structured_goal.get("site_direction_hints") and _site_hints_have_concrete_isoform_scope(structured_goal):
        return False
    if structured_goal.get("splice_site_plan"):
        return False
    explicit_targets = structured_goal.get("explicit_splice_targets")
    if isinstance(explicit_targets, list) and explicit_targets:
        return False
    # Transcript geometry is required to locate splice targets even when the
    # user excludes model-based effect prediction. The objective/scope guards
    # here select reference context; prediction has its own execution gate.
    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start"}:
        return False
    # A broad coding-region classification may coexist with a concrete
    # numbered-exon splice objective after clarification. The exon still
    # needs transcript geometry; do not let that broad label suppress it.
    if target_region == "cds" and not (
        _splice_objectives_are_exon_only_placeholders(structured_goal)
        and _collect_splice_target_exon_effects(structured_goal)
    ):
        return False
    if not str(structured_goal.get("gene_symbol") or "").strip():
        return False
    return True


def _summarize_isoform_transcripts(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    match_records: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}
    for label, data in isoform_transcripts.items():
        if not isinstance(data, dict):
            continue
        entry: Dict[str, Any] = {
            "transcript_id": data.get("transcript_id"),
            "metadata": data.get("metadata"),
            "chrom": data.get("chrom"),
            "strand": data.get("strand"),
            "exon_count": len(data.get("exons_tx") or []),
        }
        if data.get("versioned_id"):
            entry["versioned_id"] = data["versioned_id"]
        if data.get("exons_tx"):
            entry["exons_tx"] = data.get("exons_tx")
        if data.get("sites"):
            entry["sites"] = data.get("sites")
        if "snapgene_terminal_info" in data:
            entry["snapgene_terminal_info"] = data.get("snapgene_terminal_info")
        if isinstance(match_records, dict) and isinstance(match_records.get(label), dict):
            entry["match_info"] = match_records[label]
        summary[str(label)] = entry
    return summary


def _is_default_splice_context_transcript_candidate(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    tx_id = str(entry.get("id") or entry.get("transcript_id") or "").strip()
    if not tx_id:
        return False
    object_type = str(entry.get("object_type") or entry.get("biotype_object_type") or "").strip().lower()
    if object_type and object_type not in {"transcript", "mrna", "lncrna"}:
        return False
    if re.fullmatch(r"ENS[A-Z]*G\d+(?:\.\d+)?", tx_id, flags=re.IGNORECASE):
        return False
    return True


def _select_default_splice_context_transcript(
    transcripts: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(transcripts, list) or not transcripts:
        return None
    eligible = [entry for entry in transcripts if _is_default_splice_context_transcript_candidate(entry)]
    for priority in ("mane_select", "canonical"):
        for entry in eligible:
            if default_basis(entry) == priority:
                return entry
    return max(eligible, key=genomic_span, default=None)


def _default_splice_context_candidate_order(
    transcripts: List[Dict[str, Any]],
    selected_tx: Optional[Dict[str, Any]],
    *,
    max_candidates: int = 8,
) -> List[Dict[str, Any]]:
    if not isinstance(transcripts, list):
        return []
    ordered: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    def _add(entry: Optional[Dict[str, Any]]) -> None:
        if not _is_default_splice_context_transcript_candidate(entry):
            return
        tx_id = str(entry.get("id") or "").strip()
        if not tx_id or tx_id in seen_ids:
            return
        seen_ids.add(tx_id)
        ordered.append(entry)

    _add(selected_tx)
    _add(_select_default_splice_context_transcript(transcripts))

    remaining = [
        entry
        for entry in transcripts
        if _is_default_splice_context_transcript_candidate(entry)
        and str(entry.get("id") or "").strip()
        and str(entry.get("id") or "").strip() not in seen_ids
    ]

    def _int_value(entry: Dict[str, Any], *keys: str) -> int:
        for key in keys:
            try:
                value = int(entry.get(key) or 0)
            except Exception:
                value = 0
            if value:
                return value
        return 0

    remaining.sort(
        key=lambda entry: (
            int(reference_annotation_flags(entry)["is_mane_select"] is True),
            int(reference_annotation_flags(entry)["is_canonical"] is True),
            int(reference_annotation_flags(entry)["is_mane_plus_clinical"] is True),
            _int_value(entry, "protein_length_aa"),
            _int_value(entry, "cdna_length", "length"),
            _int_value(entry, "exon_count"),
            str(entry.get("id") or ""),
        ),
        reverse=True,
    )
    for entry in remaining:
        _add(entry)
        if len(ordered) >= max_candidates:
            break
    return ordered[:max_candidates]


def _default_splice_context_transcript_listing(
    gene: str,
    *,
    species: str,
    gene_id: Any = None,
) -> Dict[str, Any]:
    use_expanded_listing = (
        getattr(list_transcripts, "__module__", "") == "aso_agents.transcript_chooser_agent"
        and callable(get_gene_transcript_structures)
    )
    errors: List[str] = []

    if use_expanded_listing:
        try:
            listing = get_gene_transcript_structures(symbol=gene, species=species, gene_id=gene_id)
            if isinstance(listing, dict) and not listing.get("error") and isinstance(listing.get("transcripts"), list):
                return listing
            if isinstance(listing, dict) and listing.get("error"):
                errors.append(str(listing.get("error")))
        except EnsemblServiceError as exc:
            errors.append(str(exc))
            if gene_id:
                try:
                    listing = get_gene_transcript_structures(symbol=gene, species=species, gene_id=None)
                    if isinstance(listing, dict) and not listing.get("error") and isinstance(listing.get("transcripts"), list):
                        print(
                            "[warn] Gene-ID transcript-structure listing failed for default splice context; "
                            "retried by gene symbol."
                        )
                        return listing
                    if isinstance(listing, dict) and listing.get("error"):
                        errors.append(str(listing.get("error")))
                except EnsemblServiceError as retry_exc:
                    errors.append(str(retry_exc))
        except Exception as exc:
            errors.append(str(exc))

    try:
        return list_transcripts(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError as exc:
        if gene_id:
            try:
                listing = list_transcripts(symbol=gene, species=species, gene_id=None)
                print(
                    "[warn] Gene-ID transcript listing failed for default splice context; "
                    "retried by gene symbol."
                )
                return listing
            except EnsemblServiceError:
                raise
        raise
    except Exception:
        if errors:
            raise RuntimeError("; ".join(errors[:3]))
        raise


def _looks_like_ensembl_transcript_accession(value: Any) -> bool:
    return bool(re.fullmatch(r"ENS[A-Z]*T\d+(?:\.\d+)?", str(value or "").strip(), flags=re.IGNORECASE))


def _looks_like_refseq_transcript_accession(value: Any) -> bool:
    return bool(re.fullmatch(r"(?:N[MR]|X[MR])_\d+(?:\.\d+)?", str(value or "").strip(), flags=re.IGNORECASE))


def _select_locked_default_splice_context_transcript(
    structured_goal: Dict[str, Any],
    transcripts: List[Dict[str, Any]],
    *,
    species: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    lock_value = locked_accession(structured_goal)
    if not lock_value:
        return None, None

    if _looks_like_ensembl_transcript_accession(lock_value):
        selected = _find_transcript_by_id(transcripts, lock_value)
        if selected is None:
            selected = provisional_listing_match(transcripts, lock_value)
        if selected:
            if automatic_reference(structured_goal):
                return selected, automatic_choice_record(structured_goal)
            return selected, rule_choice(structured_goal, selected.get("versioned_id") or lock_value) or {
                "method": "transcript_lock",
                "confidence": "user_locked",
                "selection_basis": "supplied_id",
                "requested_accession": lock_value,
                "rationale": f"The request specified transcript {lock_value}.",
            }

    if _looks_like_refseq_transcript_accession(lock_value):
        external_match = resolve_external_transcript_accession(
            lock_value,
            species=species,
            candidate_transcripts=transcripts,
        )
        if not cross_reference_matches(external_match, lock_value):
            return None, None
        match_tid = external_match.get("transcript_id") or external_match.get("ensembl_transcript_id")
        selected = _find_transcript_by_id(transcripts, str(match_tid or ""))
        if selected:
            method = str(external_match.get("method") or "external_accession_xref")
            confidence = str(external_match.get("confidence") or "high")
            rationale = str(external_match.get("rationale") or "").strip()
            automatic = automatic_reference(structured_goal)
            if automatic:
                rationale = choice_text(selected.get("id"), {
                    "selection_basis": "automatic_cross_reference",
                    "requested_accession": automatic,
                })
            elif not rationale:
                rationale = (
                    f"Resolved the user-locked reference accession {lock_value} "
                    f"to Ensembl transcript {selected.get('id')}."
                )
            return selected, {
                "method": method,
                "confidence": confidence,
                "rationale": rationale,
                "reference_accession": lock_value,
                "selection_basis": "automatic_cross_reference" if automatic else "supplied_cross_reference",
                "requested_accession": lock_value,
                "exact_accession_verified": (
                    external_match.get("exact_accession_verified") is True
                    or method == "local_gencode_refseq_xref" and external_match.get("requested_accession") == lock_value
                    or str(external_match.get("matched_accession") or "").upper() == lock_value
                ),
            }

    return None, None


def _seed_default_splice_context_direction(
    structured_goal: Dict[str, Any],
    isoform_label: str,
) -> None:
    if not isinstance(structured_goal, dict) or not isoform_label:
        return

    exon_targets = _collect_splice_target_exon_effects(structured_goal)
    if not exon_targets:
        return

    objectives = (
        [deepcopy(item) for item in structured_goal.get("splice_isoform_objectives") if isinstance(item, dict)]
        if isinstance(structured_goal.get("splice_isoform_objectives"), list)
        else []
    )
    objective_keys = {
        (
            str(item.get("isoform_label") or "").strip(),
            item.get("exon_label"),
            str(item.get("desired_abundance") or "").strip().lower(),
        )
        for item in objectives
        if str(item.get("isoform_label") or "").strip()
    }
    hints = (
        [deepcopy(item) for item in structured_goal.get("site_direction_hints") if isinstance(item, dict)]
        if isinstance(structured_goal.get("site_direction_hints"), list)
        else []
    )
    hint_keys: Set[Tuple[str, int, str]] = set()
    for hint in hints:
        label = str(hint.get("isoform_label") or "").strip()
        exon_label = hint.get("exon_label")
        delta = str(hint.get("desired_delta") or "").strip().lower()
        if label and isinstance(exon_label, int) and delta in {"increase", "decrease"}:
            hint_keys.add((label, int(exon_label), delta))

    added_objective = False
    added_hint = False
    observed_effects: Set[str] = set()
    gene = str(structured_goal.get("gene_symbol") or "").strip() or "gene"
    for exon_label, desired_effect in exon_targets:
        if desired_effect in {"inclusion", "skipping"}:
            observed_effects.add(desired_effect)
        desired_delta = (
            "increase"
            if desired_effect == "inclusion"
            else "decrease"
            if desired_effect == "skipping"
            else ""
        )
        if not desired_delta:
            continue
        role = "context"  # A requested splice direction does not establish disease status.
        objective_key = (isoform_label, int(exon_label), desired_delta)
        if objective_key not in objective_keys:
            objectives.append(
                {
                    "isoform_label": isoform_label,
                    "objective_scope": "specific_transcript",
                    "transcript_id": isoform_label,
                    "desired_abundance": desired_delta,
                    "role": role,
                    "exon_label": int(exon_label),
                    "objective_kind": "default_exon_splice_context",
                    "rationale": (
                        f"Default transcript context for {gene} exon {int(exon_label)} "
                        f"{'inclusion' if desired_effect == 'inclusion' else 'skipping'}."
                    ),
                }
            )
            objective_keys.add(objective_key)
            added_objective = True

        hint_key = (isoform_label, int(exon_label), desired_delta)
        if hint_key not in hint_keys:
            hints.append(
                {
                    "isoform_label": isoform_label,
                    "site_hint": f"Exon {int(exon_label)} splice junctions ({gene} default transcript)",
                    "desired_delta": desired_delta,
                    "exon_label": int(exon_label),
                    "notes": "Synthesized from exon-only splice-modulation context with default transcript resolution.",
                }
            )
            hint_keys.add(hint_key)
            added_hint = True

    if len(observed_effects) == 1 and not _typed_splice_effect(structured_goal.get("desired_effect")):
        structured_goal["desired_effect"] = next(iter(observed_effects))
    if added_objective:
        structured_goal["splice_isoform_objectives"] = objectives
    if added_hint:
        structured_goal["site_direction_hints"] = hints
    if added_objective or added_hint:
        structured_goal["isoform_scope_source"] = "default_exon_splice_context"


def _ensure_default_splice_context(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    *,
    user_request: Optional[str] = None,
) -> Dict[str, Any]:
    if not _should_seed_default_splice_context(structured_goal):
        return {}

    existing_isoforms = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    isoform_transcripts: Dict[str, Dict[str, Any]] = deepcopy(existing_isoforms) if existing_isoforms else {}
    match_records: Dict[str, Dict[str, Any]] = {}
    requested_id = locked_accession(structured_goal)
    locked_default = bool(requested_id)

    if not isoform_transcripts:
        species = normalize_species(structured_goal.get("species"))
        gene = str(structured_goal.get("gene_symbol") or "").strip()
        gene_id = structured_goal.get("gene_id")
        if not gene:
            return {}
        try:
            tx_listing = _default_splice_context_transcript_listing(gene, species=species, gene_id=gene_id)
        except EnsemblServiceError as exc:
            if locked_default or str(structured_goal.get("transcript_policy") or "").strip().lower() == "user_locked":
                raise
            print(f"[warn] Failed to list transcripts for default splice context: {exc}")
            return {}
        except Exception as exc:
            if requested_id:
                raise
            print(f"[warn] Failed to list transcripts for default splice context: {exc}")
            return {}
        if isinstance(tx_listing, dict) and tx_listing.get("error"):
            if requested_id:
                raise RuntimeError(f"Could not load the reference list for the requested transcript {requested_id}.")
            print(f"[warn] Transcript listing error for default splice context: {tx_listing.get('error')}")
            return {}
        transcripts = [
            {**entry, "id": entry.get("id") or entry.get("transcript_id")}
            for entry in tx_listing.get("transcripts") or [] if isinstance(entry, dict)
        ]
        structures_by_id = (
            tx_listing.get("structures")
            if isinstance(tx_listing, dict) and isinstance(tx_listing.get("structures"), dict)
            else {}
        )
        selected_tx, selection_record = _select_locked_default_splice_context_transcript(
            structured_goal,
            transcripts,
            species=species,
        )
        if selected_tx is None:
            if requested_id:
                raise RequestedTranscriptUnavailable(
                    f"The requested transcript {requested_id} could not be verified in the reference list for {gene}."
                )
            selected_tx = _select_default_splice_context_transcript(transcripts)
            if not selected_tx:
                return {}
            selection_record = {
                "method": "default_splice_context",
                "confidence": "resolver_inferred",
                "selection_basis": default_basis(selected_tx),
            }
        if not isinstance(selected_tx, dict) or not selected_tx.get("id"):
            return {}
        # A resolved external accession remains a user choice even when the
        # confidence field describes the mapping between two catalogs.
        candidate_txs = (
            [selected_tx]
            if locked_default
            else _default_splice_context_candidate_order(transcripts, selected_tx)
        )
        tx_id = ""
        structure: Dict[str, Any] = {}
        fetch_errors: List[str] = []
        for candidate_tx in candidate_txs:
            candidate_id = str(candidate_tx.get("id") or "").strip() if isinstance(candidate_tx, dict) else ""
            if not candidate_id:
                continue
            try:
                candidate_structure = structures_by_id.get(candidate_id)
                if not isinstance(candidate_structure, dict) and "." in candidate_id:
                    candidate_structure = structures_by_id.get(candidate_id.split(".", 1)[0])
                if not isinstance(candidate_structure, dict):
                    candidate_structure = _fetch_transcript_structure(candidate_id)
            except EnsemblServiceError as exc:
                fetch_errors.append(f"{candidate_id}: {exc}")
                if locked_default:
                    raise
                continue
            except Exception as exc:
                if locked_default:
                    raise
                fetch_errors.append(f"{candidate_id}: {exc}")
                continue
            if not isinstance(candidate_structure, dict) or not candidate_structure.get("exons_tx"):
                fetch_errors.append(f"{candidate_id}: missing exons_tx")
                continue
            if not structure_matches_choice(candidate_structure, candidate_tx, requested_id):
                fetch_errors.append(f"{candidate_id}: transcript identifier or version mismatch")
                continue
            tx_id = candidate_id
            selected_tx = candidate_tx
            structure = candidate_structure
            if candidate_id != str((candidate_txs[0] or {}).get("id") or "").strip():
                selection_record = {
                    "method": "default_splice_context_fallback",
                    "confidence": "resolver_inferred",
                    "selection_basis": "available_alternative",
                    "initial_transcript": candidate_txs[0]["id"],
                    "failed_transcript_fetches": fetch_errors[:5],
                }
            break
        if not tx_id or not structure:
            if locked_default:
                raise RequestedTranscriptUnavailable(
                    f"Could not verify the identifier, version and exon structure of the requested transcript {requested_id}."
                )
            if fetch_errors:
                print(
                    "[warn] Failed to fetch any default splice-context transcript: "
                    + "; ".join(fetch_errors[:5])
                )
            return {}
        sites = _extract_splice_sites(structure)
        strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
        isoform_transcripts[tx_id] = {
            "transcript_id": tx_id,
            **_transcript_reference_identity(structure),
            "metadata": resolved_transcript_metadata(structure, selected_tx),
            "sites": sites,
            "exons_tx": structure.get("exons_tx") or [],
            "chrom": structure.get("seq_region_name"),
            "strand": strand_char,
        }
        record = dict(selection_record or {})
        identifier = isoform_transcripts[tx_id].get("versioned_id") or tx_id
        if record.get("method") == "resolved_user_rule":
            record = rule_choice(structured_goal, identifier) or record
        reason = choice_text(identifier, record)
        if reason:
            record.setdefault("rationale", reason)
        match_records[tx_id] = record
        isoform_transcripts[tx_id]["match_info"] = deepcopy(record)
        if record.get("selection_basis") in {"supplied_cross_reference", "automatic_cross_reference"}:
            isoform_transcripts[tx_id]["metadata"]["reference_accession_resolution"] = {
                "requested_accession": requested_id, "method": record["method"], "transcript_id": tx_id,
                "exact_accession_verified": record["exact_accession_verified"],
            }

    if not isoform_transcripts:
        return {}

    default_isoform_label = (
        existing_choice(isoform_transcripts, requested_id) if existing_isoforms and requested_id
        else next(iter(isoform_transcripts), "")
    )
    if existing_isoforms:
        match_records = {label: deepcopy(item["match_info"]) for label, item in isoform_transcripts.items()
                         if isinstance(item, dict) and isinstance(item.get("match_info"), dict)}
    _seed_default_splice_context_direction(structured_goal, default_isoform_label)

    structured_goal["isoform_transcripts"] = isoform_transcripts
    final_payload["isoform_transcripts"] = deepcopy(isoform_transcripts)
    for key in ("splice_isoform_objectives", "site_direction_hints", "desired_effect", "isoform_scope_source"):
        value = structured_goal.get(key)
        if value is not None:
            final_payload[key] = deepcopy(value)
    resolution_notes = final_payload.setdefault("isoform_resolution_notes", {})
    if isinstance(resolution_notes, dict):
        resolution_notes["default_splice_context"] = {
            "status": "seeded",
            "transcript_ids": sorted(
                str(entry.get("transcript_id") or label)
                for label, entry in isoform_transcripts.items()
                if isinstance(entry, dict)
            ),
        }

    splice_plan, splice_comparisons = _compute_splice_site_plan(
        [],
        isoform_transcripts,
        structured_goal,
    )
    steric_regions = _compute_steric_regions(splice_plan, isoform_transcripts, structured_goal)
    strategy_analysis = None
    if splice_plan and (
        structured_goal.get("splice_isoform_objectives")
        or structured_goal.get("site_direction_hints")
        or structured_goal.get("desired_effect")
    ):
        strategy_analysis = _generate_splice_strategy_analysis(
            structured_goal,
            isoform_transcripts,
            splice_plan,
            [],
            user_request=user_request,
        )

    result: Dict[str, Any] = {
        "isoform_transcripts": _summarize_isoform_transcripts(isoform_transcripts, match_records),
        "resolved_transcript_strategy": {
            "mode": "default_splice_context",
            "source": "user_locked" if locked_default and not automatic_reference(structured_goal) else "resolver_inferred",
            "transcript_ids": sorted(
                str(entry.get("transcript_id") or label)
                for label, entry in isoform_transcripts.items()
                if isinstance(entry, dict)
            ),
        },
    }
    if splice_plan:
        structured_goal["splice_site_plan"] = splice_plan
        final_payload["splice_site_plan"] = deepcopy(splice_plan)
        result["splice_site_plan"] = splice_plan
    if splice_comparisons:
        structured_goal["splice_site_comparisons"] = splice_comparisons
        final_payload["splice_site_comparisons"] = deepcopy(splice_comparisons)
        result["splice_site_comparisons"] = splice_comparisons
    if steric_regions:
        structured_goal["steric_regions"] = steric_regions
        final_payload["steric_regions"] = deepcopy(steric_regions)
        result["steric_regions"] = steric_regions
    if isinstance(strategy_analysis, dict):
        if strategy_analysis.get("error"):
            structured_goal["splice_strategy_analysis_error"] = strategy_analysis
            final_payload["splice_strategy_analysis_error"] = deepcopy(strategy_analysis)
            result["splice_strategy_analysis_error"] = strategy_analysis
        else:
            structured_goal["splice_strategy_analysis"] = strategy_analysis
            final_payload["splice_strategy_analysis"] = deepcopy(strategy_analysis)
            result["splice_strategy_analysis"] = strategy_analysis
    return result


def _normalize_target_region(value: Optional[Any]) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, dict):
        # Intake models sometimes wrap an otherwise valid feature enum together
        # with its relative window.  The wrapper is not an executable region.
        value = value.get("feature") or value.get("region") or value.get("target_region")
        if value is None or isinstance(value, (dict, list)):
            return None
    text = str(value).strip().lower()
    if not text:
        return None
    compact = (
        text.replace("'", "")
        .replace("-", "_")
        .replace(" ", "_")
        .replace("__", "_")
    )
    compact = compact.replace("3′", "3").replace("5′", "5").replace("utr_3", "utr3").replace("utr_5", "utr5")
    aliases = {
        "3utr": "utr3",
        "3_utr": "utr3",
        "three_prime_utr": "utr3",
        "utr3": "utr3",
        "utr_3_prime": "utr3",
        "3prime_utr": "utr3",
        "3_prime_utr": "utr3",
        "5utr": "utr5",
        "5_utr": "utr5",
        "five_prime_utr": "utr5",
        "utr5": "utr5",
        "utr_5_prime": "utr5",
        "5prime_utr": "utr5",
        "5_prime_utr": "utr5",
        "both_utrs": "utrs",
        "utr": "utrs",
        "utrs": "utrs",
        "utr_regions": "utrs",
        "translation_start_site": "translation_start",
        "start_codon": "translation_start",
        "start_codon_region": "translation_start",
        "translation_initiation_site": "translation_start",
        "coding_sequence": "cds",
        "coding_region": "cds",
        "coding": "cds",
    }
    text = aliases.get(compact, text)
    allowed = {"utr3", "utr5", "utrs", "translation_start", "cds"}
    return text if text in allowed else None


def _canonicalize_relative_flanks(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    normalized = dict(value)
    for canonical, aliases in (
        ("up", ("up", "upstream_nt", "upstream")),
        ("down", ("down", "downstream_nt", "downstream")),
    ):
        if canonical in normalized:
            continue
        for alias in aliases[1:]:
            numeric = _coerce_nonnegative_int(value.get(alias))
            if numeric is not None:
                normalized[canonical] = numeric
                break
    return normalized


def _coerce_nonnegative_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _summarize_steric_program_modes(structured_goal: Dict[str, Any]) -> Dict[str, bool]:
    programs = program_rules._iter_design_programs(structured_goal, "steric")
    has_splice_objective = _has_splice_objective_signal(structured_goal)
    intent = str(structured_goal.get("intent") or "").strip().lower()
    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if intent == "binding" and target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return {
            "has_steric_programs": bool(programs),
            "run_splice_eval": False,
            "run_splice_router": False,
        }
    if not programs:
        return {
            "has_steric_programs": False,
            "run_splice_eval": has_splice_objective,
            "run_splice_router": has_splice_objective,
        }
    return {
        "has_steric_programs": True,
        "run_splice_eval": any(
            program_rules._design_program_requires_splice_eval(program)
            or (has_splice_objective and _coerce_bool(program.get("run_splice_eval")) is None)
            for program in programs
        ),
        "run_splice_router": has_splice_objective or any(program_rules._design_program_requires_splice_router(program) for program in programs),
    }


def _resolve_run_splice_router(
    structured_goal: Dict[str, Any],
    user_request: str,
) -> bool:
    if canonical_gapmer_programs_exclude_splicing(structured_goal):
        return False
    program_modes = _summarize_steric_program_modes(structured_goal)
    if program_modes["has_steric_programs"]:
        return bool(program_modes["run_splice_router"] or program_modes["run_splice_eval"])

    if _resolve_run_splice_eval(structured_goal):
        return True

    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False

    run_flag = _coerce_bool(structured_goal.get("run_splice_router"))
    if run_flag is not None:
        return run_flag

    intent = (structured_goal.get("intent") or "").lower()
    if intent == "splice_modulation":
        return True
    if intent == "binding":
        return False

    if structured_goal.get("site_direction_hints") or structured_goal.get("splice_site_plan"):
        return True

    return True


def _resolve_run_splice_eval(structured_goal: Dict[str, Any]) -> bool:
    if canonical_gapmer_programs_exclude_splicing(structured_goal):
        return False
    program_modes = _summarize_steric_program_modes(structured_goal)
    if program_modes["has_steric_programs"]:
        return bool(program_modes["run_splice_eval"])

    explicit = _coerce_bool(structured_goal.get("run_splice_eval"))
    if explicit is not None:
        return explicit

    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False

    intent = (structured_goal.get("intent") or "").lower()
    if intent == "binding":
        return False
    if intent in {"knockdown", "splice_modulation"}:
        return True

    run_router = _coerce_bool(structured_goal.get("run_splice_router"))
    if run_router is True:
        return True

    if structured_goal.get("site_direction_hints") or structured_goal.get("splice_site_plan"):
        return True

    return True


def _should_skip_splice_strategy(structured_goal: Dict[str, Any]) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    if canonical_gapmer_programs_exclude_splicing(structured_goal):
        return True
    if _coerce_bool(structured_goal.get("run_splice_router")) is True:
        return False

    intent = (structured_goal.get("intent") or "").lower()
    if intent == "binding":
        return True

    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return True

    if structured_goal.get("patient_variant"):
        return True
    if structured_goal.get("explicit_splice_targets"):
        if _coerce_bool(structured_goal.get("run_splice_router")) is True:
            return False
        transcript_lock = structured_goal.get("transcript_lock")
        if isinstance(transcript_lock, dict) and transcript_lock.get("value"):
            return False
        isoform_transcripts = structured_goal.get("isoform_transcripts")
        if isinstance(isoform_transcripts, dict) and isoform_transcripts:
            return False
        return True
    if (
        structured_goal.get("rbp_binding")
        or structured_goal.get("rbp_bed_rows")
        or structured_goal.get("mirna_binding")
        or structured_goal.get("mirna_bed_rows")
    ):
        return True

    constraints = structured_goal.get("constraints")
    if isinstance(constraints, dict):
        # Gapmer chemistry does not necessarily mean "gapmer-only".
        # Keep splice/PTC planning enabled whenever splice evaluation is on.
        if _coerce_bool(constraints.get("gapmer")) is True:
            if not _resolve_run_splice_eval(structured_goal):
                return True
        chem = constraints.get("chemistry")
        if isinstance(chem, str) and "gapmer" in chem.lower():
            if not _resolve_run_splice_eval(structured_goal):
                return True

    junction = structured_goal.get("junction_gapmers")
    if isinstance(junction, dict) and _coerce_bool(junction.get("enabled")) is True:
        if not _resolve_run_splice_eval(structured_goal):
            return True

    return False


def _translation_start_needs_isoform(structured_goal: Dict[str, Any]) -> bool:
    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region != "translation_start":
        return False
    transcript_policy = (structured_goal.get("transcript_policy") or "").strip().lower()
    if transcript_policy in {"user_locked", "agent_choice"}:
        return False
    transcript_lock = structured_goal.get("transcript_lock")
    if isinstance(transcript_lock, dict) and transcript_lock.get("value"):
        return False
    requested_isoforms = structured_goal.get("requested_isoform_labels")
    if isinstance(requested_isoforms, list) and requested_isoforms:
        return False
    return True


def _resolve_uniqueness_target_label(
    structured_goal: Dict[str, Any],
    iso_label_primary: Optional[str],
) -> Optional[str]:
    scope = structured_goal.get("target_scope") or structured_goal.get("isoform_scope")
    if isinstance(scope, str):
        scope_norm = scope.strip().lower()
        if scope_norm in {"isoform_specific", "isoform", "specific"}:
            return iso_label_primary
        if scope_norm in {"gene_wide", "all_isoforms", "all"}:
            return None

    # A coordinate-reference lock identifies the sequence/exon numbering, not
    # a biological selectivity objective. Typed whole-gene outcomes take
    # precedence over the legacy lock fallback; explicit isoform outcomes and
    # preservation objectives retain their established selective treatment.
    gene = str(structured_goal.get("gene_symbol") or "").casefold()
    outcomes = [item for item in structured_goal.get("evaluation_targets") or []
                if isinstance(item, dict)
                and item.get("objective_type") in {"primary_outcome", "route_target"}
                and not (gene and item.get("gene_symbol")
                         and str(item["gene_symbol"]).casefold() != gene)]
    gene_decrease = any(item.get("target_type") == "gene" and item.get("desired_delta") == "decrease"
                        for item in outcomes)
    isoform_outcome = any(item.get("target_type") in {"transcript", "isoform"} for item in outcomes)
    isoform_objectives = structured_goal.get("splice_isoform_objectives") or []
    from aso_agents.preservation_context import preservation_resolution_objectives
    protected_objectives = preservation_resolution_objectives(structured_goal)
    if gene_decrease and not isoform_outcome and not isoform_objectives and not protected_objectives:
        return None

    lock_requested = bool(structured_goal.get("transcript_lock"))
    requested_labels = structured_goal.get("requested_isoform_labels")
    single_requested = isinstance(requested_labels, list) and len(requested_labels) == 1
    if lock_requested or single_requested:
        return iso_label_primary

    return None


def _resolve_gapmer_uniqueness_context(
    structured_goal: Dict[str, Any],
    iso_label_primary: Optional[str],
) -> Dict[str, Any]:
    from aso_agents.gapmer_target_groups import group_objectives, objective_roles
    aggregate_objectives = group_objectives(structured_goal)
    has_target_group = any('target' in objective_roles(obj) for _, obj in aggregate_objectives)
    target_label = _resolve_uniqueness_target_label(structured_goal, iso_label_primary)
    if has_target_group:
        target_label = None
    beneficial_labels: List[str] = []
    pathogenic_labels: List[str] = []
    objectives = structured_goal.get("splice_isoform_objectives")
    if isinstance(objectives, list):
        for objective in objectives:
            if not isinstance(objective, dict):
                continue
            if objective.get('objective_scope') == 'aggregate_class' or objective.get('aggregate_class'):
                continue
            isoform_label = str(
                objective.get("isoform_label")
                or objective.get("transcript_label")
                or objective.get("transcript_id")
                or ""
            ).strip()
            if not isoform_label:
                continue
            direction = str(
                objective.get("desired_abundance")
                or objective.get("direction")
                or objective.get("goal")
                or ""
            ).strip().lower()
            role = str(objective.get("role") or "").strip().lower()
            if direction == "increase" or role == "beneficial":
                beneficial_labels.append(isoform_label)
            if direction == "decrease" or role == "pathogenic":
                pathogenic_labels.append(isoform_label)

    if not has_target_group and not target_label and iso_label_primary and iso_label_primary in pathogenic_labels:
        target_label = iso_label_primary

    beneficial_labels.extend(preserved_catalog_labels(structured_goal, structured_goal.get("isoform_transcripts") or structured_goal.get("all_transcripts_full") or {}))
    beneficial_labels = list(dict.fromkeys(label for label in beneficial_labels if label))
    pathogenic_labels = list(dict.fromkeys(label for label in pathogenic_labels if label))
    target_labels = [target_label] if target_label else []
    mode = "gene_wide"
    if target_labels and beneficial_labels:
        mode = "pathogenic_preferred"
    elif target_labels:
        mode = "target_isoform_specific"
    if has_target_group:
        mode = "target_group_specific"
    return {
        "mode": mode,
        "target_labels": target_labels,
        "beneficial_labels": beneficial_labels,
        "pathogenic_labels": pathogenic_labels,
        "target_label": target_label,
        "has_target_group": has_target_group,
    }


def _gapmer_uniqueness_sort_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    class_rank_map = {
        "target_only": 0,
        "target_without_beneficial": 1,
        "target_shared_with_beneficial": 2,
        "non_target": 3,
        "gene_wide": 4,
    }
    uniqueness_class = str(row.get("isoform_uniqueness_class") or "").strip().lower()
    class_rank = class_rank_map.get(uniqueness_class, 4)
    score = row.get("isoform_uniqueness_score")
    beneficial_hits = row.get("beneficial_isoform_match_count")
    other_hits = row.get("other_isoform_match_count")
    total_hits = row.get("isoform_uniqueness_count")
    gc = row.get("GC")
    if gc is None:
        gc = row.get("gc_fraction")
    if gc is None:
        gc = row.get("gc")
    try:
        score_val = float(score) if score is not None else -1.0
    except Exception:
        score_val = -1.0
    try:
        beneficial_val = int(beneficial_hits) if beneficial_hits is not None else 9999
    except Exception:
        beneficial_val = 9999
    try:
        other_val = int(other_hits) if other_hits is not None else 9999
    except Exception:
        other_val = 9999
    try:
        total_val = int(total_hits) if total_hits is not None else 9999
    except Exception:
        total_val = 9999
    if row.get('isoform_ranking_status') == 'unresolved_group_sequence_and_risk_only':
        total_val = 0
    try:
        gc_val = float(gc) if gc is not None else 0.0
    except Exception:
        gc_val = 0.0
    try:
        risk_val = float(row.get("Off_target_weighted_risk_score") or row.get("off_target_weighted_risk_score") or 0.0)
    except Exception:
        risk_val = 0.0
    expression_risk_raw = None
    for expression_field in (
        "Off_target_expression_weighted_risk",
        "off_target_expression_weighted_risk",
        "Off_target_expression_ratio",
        "off_target_expression_ratio",
        "Off_target_expression_sum",
        "off_target_expression_sum",
    ):
        candidate_risk = row.get(expression_field)
        if candidate_risk not in (None, ""):
            expression_risk_raw = candidate_risk
            break
    try:
        expression_risk_val = float(expression_risk_raw) if expression_risk_raw not in (None, "") else float("inf")
    except Exception:
        expression_risk_val = float("inf")
    cross_species_value = _coerce_bool(row.get("cross_species_pass"))
    cross_species_rank = 0 if cross_species_value is True else 1 if cross_species_value is None else 2
    try:
        worst_species_offtargets = int(row.get("worst_species_off_target_gene_count") or 0)
    except Exception:
        worst_species_offtargets = 9999
    expression_incomplete = _coerce_bool(row.get("worst_species_off_target_expression_incomplete"))
    expression_incomplete_rank = 1 if expression_incomplete is True else 0
    worst_expression_raw = row.get("worst_species_off_target_expression_risk")
    try:
        worst_species_expression = (
            float(worst_expression_raw)
            if worst_expression_raw not in (None, "")
            else (0.0 if worst_species_offtargets == 0 else float("inf"))
        )
    except Exception:
        worst_species_expression = float("inf")
    no_structure = _coerce_bool(row.get("No_secondary_structure"))
    structure_rank = 0 if no_structure is True else 1 if no_structure is None else 2
    def conservation_value(*keys):
        import math
        for key in keys:
            if row.get(key) is not None:
                try:
                    value = float(row[key])
                    if math.isfinite(value):
                        return value
                except (ValueError, TypeError, OverflowError):
                    pass
        # Unknown conservation is ordered after measured values only at this
        # final tie-break; it is never represented as an observed zero.
        return float('-inf')
    phastcons = conservation_value('Phastcon', 'phastcons')
    phylop = conservation_value('PhyloP', 'phylop')
    allele_specific = _coerce_bool(row.get("allele_specific")) is True
    allele_evidence_rank = 0
    allele_gap_rank = 0
    allele_central_distance = 0.0
    wildtype_mismatch_rank = 0
    if allele_specific:
        try:
            wildtype_mismatches = int(row.get("wildtype_mismatch_count"))
        except Exception:
            wildtype_mismatches = 0
        try:
            variant_position = int(row.get("variant_position_in_aso"))
        except Exception:
            variant_position = 0
        aso_sequence = str(row.get("mutant_aso_sequence") or row.get("Synthesis") or "").strip()
        aso_length = len(aso_sequence)
        valid_position = bool(aso_length and 1 <= variant_position <= aso_length)
        allele_evidence_rank = 0 if wildtype_mismatches > 0 and valid_position else 1
        allele_gap_rank = 0 if _coerce_bool(row.get("variant_in_gap")) is True else 1
        allele_central_distance = (
            abs(float(variant_position) - ((float(aso_length) + 1.0) / 2.0))
            if valid_position
            else float("inf")
        )
        wildtype_mismatch_rank = -wildtype_mismatches
    gc_distance = abs(gc_val - 0.5)
    return gapmer_selection_key({
        "allele_evidence": allele_evidence_rank,
        "allele_gap": allele_gap_rank,
        "allele_center_distance": allele_central_distance,
        "wildtype_mismatch": wildtype_mismatch_rank,
        "cross_species_status": cross_species_rank,
        "worst_species_offtargets": worst_species_offtargets,
        "expression_incomplete": expression_incomplete_rank,
        "worst_species_expression": worst_species_expression,
        "target_accessibility": -float(row.get("target_accessibility_min_probability") or 0),
        "structure_status": structure_rank,
        "isoform_class": class_rank,
        "isoform_score": -score_val,
        "target_group_coverage": -float(row.get("target_group_coverage_fraction") or 0),
        "beneficial_hits": beneficial_val,
        "other_isoform_hits": other_val,
        "total_isoform_hits": total_val,
        "weighted_offtarget_risk": risk_val,
        "expression_risk": expression_risk_val,
        "gc_distance": gc_distance,
        "phastcons": -phastcons,
        "phylop": -phylop,
    })


def _annotate_gapmer_selection_ranks(tiles_json_path: str) -> Dict[str, Any]:
    """Persist transparent lexicographic selection ranks on eligible gapmer rows."""
    path = Path(str(tiles_json_path or ""))
    if not path.exists():
        return {"error": "rank_input_missing", "path": str(path)}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"rank_input_invalid:{exc}", "path": str(path)}
    rows = payload.get("rows") if isinstance(payload, dict) else []
    if not isinstance(rows, list):
        return {"error": "rank_rows_invalid", "path": str(path)}
    ranked = sorted([row for row in rows if isinstance(row, dict)], key=_gapmer_uniqueness_sort_key)
    for rank, row in enumerate(ranked, start=1):
        row["selection_rank"] = rank
        row["selection_score_components"] = {
            "target_accessibility_min_probability": row.get("target_accessibility_min_probability"),
            "allele_specific": _coerce_bool(row.get("allele_specific")),
            "wildtype_mismatch_count": row.get("wildtype_mismatch_count"),
            "variant_position_in_aso": row.get("variant_position_in_aso"),
            "variant_in_gap": _coerce_bool(row.get("variant_in_gap")),
            "cross_species_pass": _coerce_bool(row.get("cross_species_pass")),
            "worst_species_off_target_gene_count": row.get("worst_species_off_target_gene_count"),
            "worst_species_off_target_expression_risk": row.get("worst_species_off_target_expression_risk"),
            "worst_species_off_target_expression_incomplete": row.get(
                "worst_species_off_target_expression_incomplete"
            ),
            "no_secondary_structure": _coerce_bool(row.get("No_secondary_structure")),
            "isoform_uniqueness_class": row.get("isoform_uniqueness_class"),
            "isoform_uniqueness_score": row.get("isoform_uniqueness_score"),
            "isoform_hit_count": row.get("isoform_hit_count"),
            "isoform_catalog_size": row.get("isoform_catalog_size"),
            "isoform_coverage_fraction": row.get("isoform_coverage_fraction"),
            "target_group_coverage_fraction": row.get("target_group_coverage_fraction"),
            "target_isoform_catalog_size": row.get("target_isoform_catalog_size"),
            "unclassified_isoform_match_count": row.get("unclassified_isoform_match_count"),
            "isoform_group_definitions": row.get("isoform_group_definitions"),
            "isoform_ranking_status": row.get("isoform_ranking_status"),
            "gc_fraction": row.get("GC") if row.get("GC") is not None else row.get("gc_fraction"),
            "phastcons": row.get("Phastcon"),
            "phylop": row.get("PhyloP"),
        }
    payload["rows"] = ranked
    schema = payload.get("schema") if isinstance(payload.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns["selection_rank"] = "number"
    columns["selection_score_components"] = "object"
    schema["columns"] = columns
    payload["schema"] = schema
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "status": "complete",
        "row_count": len(ranked),
        "path": str(path),
        "method": "lexicographic_required_target_evidence_then_worst_species_risk_then_sequence_proxies",
        "ordering": gapmer_selection_order(),
        "rank_field": "selection_rank",
        "scope": "final_eligible_candidates",
        "tie_policy": "Preserve input order when every recorded criterion ties.",
    }


def _compute_steric_regions(
    splice_plan: List[Dict[str, Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Derive genomic spans that cover all unique exon junctions for tiling."""
    PADDING_BP = 200  # extend into flanking introns when available

    if structured_goal and not splice_plan:
        explicit_targets = _normalize_explicit_splice_targets(structured_goal, isoform_transcripts)
        if explicit_targets:
            flanks = structured_goal.get("flanks") if isinstance(structured_goal.get("flanks"), dict) else {}
            flank_up = _coerce_positive_int(flanks.get("up"))
            flank_down = _coerce_positive_int(flanks.get("down"))
            pad_default = 200
            if flank_up is None and flank_down is None:
                flank_up = pad_default
                flank_down = pad_default

            chrom_values = {target.get("chrom") for target in explicit_targets if target.get("chrom")}
            chrom = next(iter(chrom_values)) if len(chrom_values) == 1 else None
            strand_values = {target.get("strand") for target in explicit_targets if target.get("strand")}
            strand = next(iter(strand_values)) if len(strand_values) == 1 else None
            global_start = min(target.get("start") for target in explicit_targets if isinstance(target.get("start"), int))
            global_end = max(target.get("end") for target in explicit_targets if isinstance(target.get("end"), int))
            if isinstance(global_start, int) and isinstance(global_end, int):
                global_start = max(1, global_start - (flank_up or 0))
                global_end = global_end + (flank_down or 0)

            isoform_regions: Dict[str, Dict[str, Any]] = {}
            for idx, target in enumerate(explicit_targets, start=1):
                label = target.get("isoform_label") or f"explicit_{idx}"
                start, end = _explicit_target_effective_span(target)
                if not isinstance(start, int) or not isinstance(end, int):
                    continue
                strand_val = target.get("strand") or strand or "+"
                span_start = max(1, start - (flank_up or 0))
                span_end = end + (flank_down or 0)
                if strand_val == "-":
                    acceptor_pos = end
                    donor_pos = start
                else:
                    acceptor_pos = start
                    donor_pos = end
                isoform_regions[label] = {
                    "chrom": target.get("chrom") or chrom,
                    "strand": strand_val,
                    "start": span_start,
                    "end": span_end,
                    "start0": span_start - 1,
                    "site_count": 2,
                    "unique_sites": [
                        {"site": "acceptor", "position": acceptor_pos, "exon_index": target.get("exon_label")},
                        {"site": "donor", "position": donor_pos, "exon_index": target.get("exon_label")},
                    ],
                    "min_exon_index": target.get("exon_label"),
                    "max_exon_index": target.get("exon_label"),
                    "span_basis": "explicit_target",
                }

            return {
                "global_region": {
                    "chrom": chrom,
                    "strand": strand,
                    "start": global_start,
                    "end": global_end,
                    "start0": (global_start - 1) if isinstance(global_start, int) else None,
                    "junction_start": global_start,
                    "junction_end": global_end,
                    "site_count": len(explicit_targets) * 2,
                    "isoforms": sorted(isoform_regions.keys()),
                    "notes": "Explicit user-provided genomic span(s).",
                },
                "isoform_regions": isoform_regions,
            }

    def _intron_bounds(prev_exon: Dict[str, Any], curr_exon: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
        try:
            prev_start = int(prev_exon.get("start"))
            prev_end = int(prev_exon.get("end"))
            curr_start = int(curr_exon.get("start"))
            curr_end = int(curr_exon.get("end"))
        except Exception:
            return None, None

        if prev_end < curr_start:
            intron_start = prev_end + 1
            intron_end = curr_start - 1
        elif curr_end < prev_start:
            intron_start = curr_end + 1
            intron_end = prev_start - 1
        else:
            intron_start = min(prev_start, prev_end, curr_start, curr_end)
            intron_end = max(prev_start, prev_end, curr_start, curr_end)

        if intron_start is not None and intron_end is not None and intron_start <= intron_end:
            return intron_start, intron_end
        return None, None

    unique_entries: List[Tuple[str, Dict[str, Any], str]] = []
    focus_exon_idx: Optional[int] = None
    single_iso_focus = len(isoform_transcripts) == 1
    if structured_goal and isinstance(structured_goal.get("exon_label"), int):
        focus_exon_idx = int(structured_goal["exon_label"])
        if single_iso_focus:
            focus_exon_idx = _resolve_authoritative_transcript_exon_ordinal(
                next(iter(isoform_transcripts.values())), focus_exon_idx, structured_goal)

    for entry in splice_plan:
        added_isoforms: Set[str] = set()
        delta_per_isoform = entry.get("delta_per_isoform")
        if isinstance(delta_per_isoform, dict):
            for iso_label, iso_delta in delta_per_isoform.items():
                iso_delta_norm = (iso_delta or "").strip().lower()
                if iso_delta_norm in {"increase", "decrease"}:
                    unique_entries.append((iso_label, entry, iso_delta_norm))
                    added_isoforms.add(iso_label)
        if entry.get("uniqueness") == "unique":
            present_in = entry.get("present_in") or []
            if len(present_in) == 1:
                iso_label = present_in[0]
                if iso_label not in added_isoforms:
                    delta_value = (entry.get("delta_direction") or "").strip().lower()
                    unique_entries.append((iso_label, entry, delta_value))

    if not unique_entries:
        return None

    # Collect per-isoform data and shared chromosome/strand context
    isoform_sites: Dict[str, List[Tuple[Dict[str, Any], str]]] = {}
    chrom: Optional[str] = None
    strand: Optional[str] = None
    for iso_label, entry, iso_delta in unique_entries:
        isoform_sites.setdefault(iso_label, []).append((entry, iso_delta))
        chrom = chrom or entry.get("chrom")
        strand = strand or entry.get("strand")

    if not chrom or not strand:
        for iso_data in isoform_transcripts.values():
            chrom = chrom or iso_data.get("chrom")
            strand = strand or iso_data.get("strand")
            if chrom and strand:
                break

    isoform_regions: Dict[str, Dict[str, Any]] = {}
    per_isoform_positions: List[int] = []
    per_isoform_span_starts: List[int] = []
    per_isoform_span_ends: List[int] = []

    for iso_label, entries in isoform_sites.items():
        iso_data = isoform_transcripts.get(iso_label, {})
        exons_tx = iso_data.get("exons_tx") or []

        exon_indices: List[int] = []
        junction_positions: List[int] = []
        for entry, _iso_delta in entries:
            idx = entry.get("exon_indices", {}).get(iso_label)
            if isinstance(idx, int):
                exon_indices.append(idx)
            pos = entry.get("position")
            if isinstance(pos, (int, float)):
                junction_positions.append(int(pos))
                per_isoform_positions.append(int(pos))

        span_start: Optional[int] = None
        span_end: Optional[int] = None
        span_basis = ""
        exon_index_lookup: Dict[int, Tuple[int, Dict[str, Any]]] = {}
        for order_idx, exon in enumerate(exons_tx):
            idx_val = exon.get("index")
            if isinstance(idx_val, int) and idx_val not in exon_index_lookup:
                exon_index_lookup[idx_val] = (order_idx, exon)

        if exon_indices and exons_tx:
            min_idx = min(exon_indices)
            max_idx = max(exon_indices)
            coords: List[int] = []
            for exon in exons_tx:
                ex_idx = exon.get("index")
                if not isinstance(ex_idx, int):
                    continue
                if min_idx <= ex_idx <= max_idx:
                    start_bp = exon.get("start")
                    end_bp = exon.get("end")
                    if isinstance(start_bp, int):
                        coords.append(start_bp)
                    if isinstance(end_bp, int):
                        coords.append(end_bp)
            if coords:
                span_start = min(coords)
                span_end = max(coords)
                span_basis = "exons"

            if exons_tx and min_idx in exon_index_lookup:
                order_idx, curr_exon = exon_index_lookup[min_idx]
                prev_idx = order_idx - 1
                if prev_idx >= 0:
                    prev_exon = exons_tx[prev_idx]
                    intron_start, intron_end = _intron_bounds(prev_exon, curr_exon)
                    if intron_start is not None:
                        span_start = intron_start if span_start is None else min(span_start, intron_start)
                    if intron_end is not None:
                        span_end = intron_end if span_end is None else max(span_end, intron_end)
            if exons_tx and max_idx in exon_index_lookup:
                order_idx, curr_exon = exon_index_lookup[max_idx]
                next_idx = order_idx + 1
                if next_idx < len(exons_tx):
                    next_exon = exons_tx[next_idx]
                    intron_start, intron_end = _intron_bounds(curr_exon, next_exon)
                    if intron_start is not None:
                        span_start = intron_start if span_start is None else min(span_start, intron_start)
                    if intron_end is not None:
                        span_end = intron_end if span_end is None else max(span_end, intron_end)

        if (span_start is None or span_end is None) and junction_positions:
            span_start = min(junction_positions)
            span_end = max(junction_positions)
            span_basis = span_basis or "junctions"

        if (
            single_iso_focus
            and isinstance(focus_exon_idx, int)
            and exons_tx
            and focus_exon_idx in exon_index_lookup
        ):
            order_idx, target_exon = exon_index_lookup[focus_exon_idx]
            exon_start = target_exon.get("start")
            exon_end = target_exon.get("end")
            if isinstance(exon_start, int) and isinstance(exon_end, int):
                exon_low = min(exon_start, exon_end)
                exon_high = max(exon_start, exon_end)
                left_limit = max(1, exon_low - PADDING_BP)
                right_limit = exon_high + PADDING_BP

                def _classify_intron(bounds: Tuple[Optional[int], Optional[int]]) -> Optional[Tuple[int, int, str]]:
                    if not bounds or bounds[0] is None or bounds[1] is None:
                        return None
                    intr_low = min(bounds[0], bounds[1])
                    intr_high = max(bounds[0], bounds[1])
                    if intr_high <= exon_low:
                        return intr_low, intr_high, "left"
                    if intr_low >= exon_high:
                        return intr_low, intr_high, "right"
                    return None

                prev_idx = order_idx - 1
                next_idx = order_idx + 1
                if prev_idx >= 0:
                    intron = _classify_intron(_intron_bounds(exons_tx[prev_idx], target_exon))
                    if intron:
                        intr_low, intr_high, side = intron
                        if side == "left":
                            left_limit = max(intr_low, exon_low - PADDING_BP)
                        elif side == "right":
                            right_limit = min(intr_high, exon_high + PADDING_BP)
                if next_idx < len(exons_tx):
                    intron = _classify_intron(_intron_bounds(target_exon, exons_tx[next_idx]))
                    if intron:
                        intr_low, intr_high, side = intron
                        if side == "left":
                            left_limit = max(intr_low, exon_low - PADDING_BP)
                        elif side == "right":
                            right_limit = min(intr_high, exon_high + PADDING_BP)

                span_start = left_limit
                span_end = max(span_start + 1, right_limit)
                span_basis = "targeted_exon±200"

        # Always extend padding into flanking introns when exon context is available
        if exon_indices and exons_tx and span_start is not None and span_end is not None:
            min_idx = min(exon_indices)
            max_idx = max(exon_indices)
            low_exon = min(coords) if coords else span_start
            high_exon = max(coords) if coords else span_end
            left_limit = None
            right_limit = None
            if min_idx in exon_index_lookup:
                order_idx, curr_exon = exon_index_lookup[min_idx]
                prev_idx = order_idx - 1
                if prev_idx >= 0:
                    intron = _intron_bounds(exons_tx[prev_idx], curr_exon)
                    if intron[0] is not None:
                        left_limit = intron[0]
            if max_idx in exon_index_lookup:
                order_idx, curr_exon = exon_index_lookup[max_idx]
                next_idx = order_idx + 1
                if next_idx < len(exons_tx):
                    intron = _intron_bounds(curr_exon, exons_tx[next_idx])
                    if intron[1] is not None:
                        right_limit = intron[1]

            padded_start = low_exon - PADDING_BP
            padded_end = high_exon + PADDING_BP
            if left_limit is not None:
                padded_start = max(padded_start, left_limit)
            if right_limit is not None:
                padded_end = min(padded_end, right_limit)
            padded_start = max(1, padded_start)
            if padded_end <= padded_start:
                padded_end = padded_start + 1
            span_start = min(span_start, padded_start)
            span_end = max(span_end, padded_end)

        if span_start is not None:
            per_isoform_span_starts.append(span_start)
        if span_end is not None:
            per_isoform_span_ends.append(span_end)

        isoform_regions[iso_label] = {
            "chrom": iso_data.get("chrom") or chrom,
            "strand": iso_data.get("strand") or strand,
            "start": span_start,
            "end": span_end,
            "start0": (span_start - 1) if isinstance(span_start, int) else None,
            "site_count": len(entries),
            "unique_sites": [
                {
                    "site": entry.get("site"),
                    "position": entry.get("position"),
                    "exon_index": entry.get("exon_indices", {}).get(iso_label),
                    "delta_direction": iso_delta or entry.get("delta_direction"),
                }
                for entry, iso_delta in entries
            ],
            "min_exon_index": min(exon_indices) if exon_indices else None,
            "max_exon_index": max(exon_indices) if exon_indices else None,
            "span_basis": span_basis or None,
        }

    if not isoform_regions:
        return None

    global_start: Optional[int] = None
    global_end: Optional[int] = None

    if per_isoform_span_starts and per_isoform_span_ends:
        global_start = min(per_isoform_span_starts)
        global_end = max(per_isoform_span_ends)
    elif per_isoform_positions:
        global_start = min(per_isoform_positions)
        global_end = max(per_isoform_positions)

    junction_positions = per_isoform_positions[:]
    junction_start = min(junction_positions) if junction_positions else None
    junction_end = max(junction_positions) if junction_positions else None

    target_isoforms: Set[str] = set(isoform_sites.keys())

    return {
        "global_region": {
            "chrom": chrom,
            "strand": strand,
            "start": global_start,
            "end": global_end,
            "start0": (global_start - 1) if isinstance(global_start, int) else None,
            "junction_start": junction_start,
            "junction_end": junction_end,
            "site_count": len(unique_entries),
            "isoforms": sorted(target_isoforms),
            "notes": "Span from first to last targeted splice junction across isoforms.",
        },
        "isoform_regions": isoform_regions,
    }


def _is_terminal_donor(iso_entry: Optional[Dict[str, Any]], exon_idx: Optional[Any]) -> bool:
    if not isinstance(iso_entry, dict):
        return False
    if exon_idx is None:
        return False
    try:
        exon_idx_int = int(exon_idx)
    except Exception:
        return False

    terminal_info = iso_entry.get("snapgene_terminal_info")
    if isinstance(terminal_info, dict):
        if not terminal_info.get("has_utrs"):
            return False
        terminal_idx_set: Set[int] = set()
        for key in ("three_prime_exon_order",):
            value = terminal_info.get(key)
            try:
                if value is not None:
                    terminal_idx_set.add(int(value))
            except Exception:
                continue
        if terminal_idx_set:
            return exon_idx_int in terminal_idx_set

    exons = iso_entry.get("exons_tx") or []
    exon_indices: List[int] = []
    for exon in exons:
        if not isinstance(exon, dict):
            continue
        idx = exon.get("index")
        try:
            exon_indices.append(int(idx))
        except Exception:
            continue
    if not exon_indices:
        return False

    # exons_tx indices follow transcript order on BOTH genomic strands.
    terminal_idx = max(exon_indices)
    return exon_idx_int == terminal_idx


def _model_attribution_from_trace(
    logical_model: str,
    trace: List[Dict[str, Any]],
) -> str:
    attributed_model = get_provider_config(require_credentials=False).resolve_model(logical_model)
    for trace_entry in reversed(trace):
        if not isinstance(trace_entry, dict):
            continue
        responses = trace_entry.get("responses")
        if not isinstance(responses, list):
            continue
        for history_entry in reversed(responses):
            if not isinstance(history_entry, dict):
                continue
            response_meta = history_entry.get("response")
            if not isinstance(response_meta, dict):
                continue
            trace_model = (
                response_meta.get("resolved_model")
                or response_meta.get("model")
                or response_meta.get("requested_model")
            )
            if isinstance(trace_model, str) and trace_model.strip():
                return trace_model.strip()
    return attributed_model


def _generate_splice_strategy_analysis(
    structured_goal: Optional[Dict[str, Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    splice_plan: List[Dict[str, Any]],
    isoform_objectives: Optional[List[Dict[str, Any]]],
    user_request: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if canonical_gapmer_programs_exclude_splicing(structured_goal):
        return None
    if not isoform_transcripts or not splice_plan:
        return None

    intent = (structured_goal.get("intent") or "").lower() if isinstance(structured_goal, dict) else ""
    gene_wide_exons = structured_goal.get("gene_wide_exons") if isinstance(structured_goal, dict) else None
    gene_wide_mode = bool(gene_wide_exons)
    isoform_knockdown_targets = intent == "knockdown" and bool(isoform_objectives) and not gene_wide_mode

    conservation_by_exon: Dict[Tuple[str, str, int, int], float] = {}
    if isinstance(gene_wide_exons, dict):
        total_txs = 0
        try:
            total_txs = int(gene_wide_exons.get("transcript_count") or 0)
        except Exception:
            total_txs = 0

        def _strand_char(value: Any, default: str = "+") -> str:
            try:
                if int(value) == -1:
                    return "-"
            except Exception:
                pass
            text = str(value).strip()
            if text == "-":
                return "-"
            if text in {"+", "1"}:
                return "+"
            return default

        for exon in gene_wide_exons.get("exons") or []:
            try:
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                continue
            chrom = str(exon.get("chrom") or gene_wide_exons.get("chrom_hint") or "")
            strand = _strand_char(exon.get("strand") or gene_wide_exons.get("strand_hint") or "+")
            score: Optional[float] = None
            for field in ("expression_fraction", "fraction"):
                value = exon.get(field)
                if value is None:
                    continue
                try:
                    score = float(value)
                    break
                except Exception:
                    continue
            if score is None:
                freq = exon.get("frequency")
                try:
                    freq_val = float(freq) if freq is not None else None
                    if freq_val is not None and total_txs:
                        score = freq_val / float(total_txs)
                except Exception:
                    score = None
            if score is None:
                continue
            key = (chrom, strand, start, end)
            key_norm = (chrom, strand, min(start, end), max(start, end))
            conservation_by_exon[key] = score
            conservation_by_exon[key_norm] = score

    def _conservation_for_site(site_entry: Dict[str, Any]) -> Optional[float]:
        """Return conservation score for a site based on exon start/end matching gene-wide rankings."""
        if not conservation_by_exon:
            return None
        exon_idx_map = site_entry.get("exon_indices") or {}
        for iso_label in site_entry.get("present_in") or []:
            idx = exon_idx_map.get(iso_label)
            if not isinstance(idx, int):
                continue
            iso_entry = isoform_transcripts.get(iso_label) if isinstance(isoform_transcripts, dict) else None
            if not isinstance(iso_entry, dict):
                continue
            exons_tx = iso_entry.get("exons_tx") or []
            for exon in exons_tx:
                try:
                    exon_idx = int(exon.get("index"))
                except Exception:
                    continue
                if exon_idx != idx:
                    continue
                try:
                    start = int(exon.get("start"))
                    end = int(exon.get("end"))
                except Exception:
                    continue
                chrom_val = exon.get("seq_region_name") or iso_entry.get("chrom") or (gene_wide_exons.get("chrom_hint") if gene_wide_mode and gene_wide_exons else None)
                strand_val = exon.get("strand") or iso_entry.get("strand") or (gene_wide_exons.get("strand_hint") if gene_wide_mode and gene_wide_exons else None)
                strand_char = "-" if str(strand_val).strip() in {"-", "-1"} else "+"
                chrom_str = str(chrom_val) if chrom_val is not None else ""
                candidates = [
                    (chrom_str, strand_char, start, end),
                    (chrom_str, strand_char, min(start, end), max(start, end)),
                ]
                for key in candidates:
                    if key in conservation_by_exon:
                        return conservation_by_exon[key]
        return None

    unique_sites = [entry for entry in splice_plan if (entry.get("uniqueness") or "").lower() == "unique"]
    fallback_sites = [entry for entry in splice_plan if entry not in unique_sites]
    if not unique_sites and not fallback_sites:
        return None

    transcript_context: Dict[str, Optional[str]] = {}
    for iso_label, details in isoform_transcripts.items():
        if not isinstance(details, dict):
            continue
        tid = details.get("transcript_id") or details.get("id")
        transcript_context[iso_label] = tid if tid is None or isinstance(tid, str) else str(tid)

    all_sites = unique_sites + fallback_sites
    def _sort_key(site: Dict[str, Any]) -> tuple:
        chrom = site.get("chrom")
        position = site.get("position")
        site_kind = site.get("site")
        # unique sites should appear first to highlight isoform-specific leverage
        uniqueness_rank = 0 if (site.get("uniqueness") or "").lower() == "unique" else 1
        return (uniqueness_rank, str(chrom), int(position) if isinstance(position, int) else 0, str(site_kind))

    ordered_sites = sorted(all_sites, key=_sort_key)

    isoform_direction_map: Dict[str, str] = {}
    increase_isoforms: List[str] = []
    decrease_isoforms: List[str] = []
    if isoform_objectives:
        for objective in isoform_objectives:
            label = objective.get("isoform_label")
            desired = (objective.get("desired_abundance") or "").strip().lower()
            if not label or desired not in {"increase", "decrease"}:
                continue
            label_str = str(label)
            isoform_direction_map[label_str] = desired
            if desired == "increase":
                increase_isoforms.append(label_str)
            else:
                decrease_isoforms.append(label_str)

    def _site_label_hint(site_entry: Dict[str, Any]) -> str:
        chrom_raw = site_entry.get("chrom")
        chrom_str = str(chrom_raw).strip() if chrom_raw is not None else ""
        if chrom_str and not chrom_str.lower().startswith("chr"):
            chrom_part = f"chr{chrom_str}"
        else:
            chrom_part = chrom_str or "chr?"
        position = site_entry.get("position")
        site_kind = site_entry.get("site") or "junction"
        iso_labels = site_entry.get("present_in") or []
        if iso_labels:
            iso_part = "/".join(str(lbl) for lbl in iso_labels)
        else:
            iso_part = "shared"
        return f"{iso_part}:{site_kind}@{chrom_part}_{position}"

    protected_set = preserved_catalog_labels(structured_goal or {}, isoform_transcripts)
    beneficial_set: Set[str] = set(increase_isoforms) | protected_set
    pathogenic_set: Set[str] = set(decrease_isoforms)

    from aso_agents.splice_priority_scope import eligible_priorities, no_priorities, unresolved_product_pair
    conflict = unresolved_product_pair(
        structured_goal, isoform_transcripts, splice_plan,
        decrease_isoforms, increase_isoforms, protected_set,
    )
    if conflict:
        structured_goal["safeguard_candidates"] = []
        return conflict

    from aso_agents.splice_reference_scope import splice_site_reference_scope
    agent_trace: List[Dict[str, Any]] = []
    candidate_entries: List[Dict[str, Any]] = []
    pending_entries: List[Dict[str, Any]] = []

    for site_entry in ordered_sites:
        if not isinstance(site_entry, dict):
            continue
        original_present = [str(lbl) for lbl in (site_entry.get("present_in") or []) if lbl]
        present: List[str] = []
        terminal_for_isoforms: List[str] = []
        exon_idx_map = site_entry.get("exon_indices") or {}
        site_kind = (site_entry.get("site") or "").strip().lower()
        for iso_label in original_present:
            if site_kind == "donor" and _is_terminal_donor(
                isoform_transcripts.get(iso_label),
                exon_idx_map.get(iso_label),
            ):
                terminal_for_isoforms.append(iso_label)
                continue
            present.append(iso_label)
        absent = [str(lbl) for lbl in (site_entry.get("absent_in") or []) if lbl]
        if terminal_for_isoforms:
            for iso_label in terminal_for_isoforms:
                if iso_label not in absent:
                    absent.append(iso_label)
        if not present:
            continue
        iso_status_list: List[Dict[str, Any]] = []
        for iso_label in original_present:
            if iso_label in pathogenic_set:
                role = "pathogenic"
            elif iso_label in beneficial_set:
                role = "beneficial"
            else:
                role = "neutral"
            iso_status_list.append(
                {
                    "label": iso_label,
                    "role": role,
                    "targetable": iso_label in present,
                }
            )

        if not present:
            continue

        beneficial_present = [iso for iso in present if iso in beneficial_set]
        pathogenic_present = [iso for iso in present if iso in pathogenic_set]
        neutral_present = [iso for iso in present if iso not in beneficial_set and iso not in pathogenic_set]

        forced_direction: Optional[str] = None
        if pathogenic_present and not beneficial_present:
            forced_direction = "decrease"
        elif set(present) & set(increase_isoforms) and not pathogenic_present:
            forced_direction = "increase"

        recommended: List[Dict[str, str]] = []
        protected_only = bool(set(present) & protected_set) and not (set(present) & (set(increase_isoforms) | pathogenic_set))
        decision_required = forced_direction is None and not protected_only

        if forced_direction == "decrease":
            targets = pathogenic_present or present
            recommended = [{"isoform": iso, "direction": "decrease"} for iso in targets]
        elif forced_direction == "increase":
            targets = [iso for iso in present if iso in beneficial_set] or present
            recommended = [{"isoform": iso, "direction": "increase"} for iso in targets]

        conflict = bool(pathogenic_present and beneficial_present)
        shared_with_beneficial = bool(beneficial_present and len(present) > len(beneficial_present))
        unique_to_pathogenic = bool(pathogenic_present and not beneficial_present and len(present) == 1)
        unique_to_beneficial = bool(beneficial_present and not pathogenic_present and len(present) == 1)
        if conflict:
            net_hint = "conflict_between_objectives"
        elif unique_to_pathogenic:
            net_hint = "pathogenic_only"
        elif unique_to_beneficial:
            net_hint = "beneficial_only"
        elif shared_with_beneficial:
            net_hint = "shared_with_beneficial"
        elif pathogenic_present:
            net_hint = "pathogenic_shared"
        elif beneficial_present:
            net_hint = "beneficial_shared"
        else:
            net_hint = "context_only"
        canonical_label = None
        if site_kind in {"acceptor", "donor"}:
            position_raw = site_entry.get("position")
            try:
                position_int = int(position_raw)
            except Exception:
                position_int = None
            if position_int is not None:
                canonical_label = f"{site_kind}@{position_int}"

        pathogenic_gain = len(pathogenic_present)
        beneficial_penalty = len(beneficial_present)
        present_count = len(present)

        net_leverage = pathogenic_gain - beneficial_penalty
        ranking_basis = "default_net_leverage"
        if isoform_knockdown_targets:
            net_leverage = 1000 - present_count
            ranking_basis = "isoform_uniqueness"
        elif gene_wide_mode:
            conservation_score = _conservation_for_site(site_entry)
            if conservation_score is not None:
                net_leverage = conservation_score
                ranking_basis = "gene_wide_conservation"

        entry_dict = {
            "label_hint": _site_label_hint(site_entry),
            "canonical_label": canonical_label,
            "site_kind": site_entry.get("site"),
            "chrom": site_entry.get("chrom"),
            "position": site_entry.get("position"),
            "strand": site_entry.get("strand"),
            "uniqueness": site_entry.get("uniqueness"),
            "reference_scope": splice_site_reference_scope(site_entry, {**(structured_goal or {}), "isoform_transcripts": isoform_transcripts}),
            "objective_metadata_scope": "selected_design_transcripts",
            "delta_direction": site_entry.get("delta_direction"),
            "present_in": present,
            "absent_in": absent,
            "exon_indices": site_entry.get("exon_indices"),
            "covers_all_isoforms": site_entry.get("covers_all_isoforms"),
            "recommended_directions": recommended,
            "fallback": (str(site_entry.get("delta_direction") or "").strip().lower() == "context"),
            "beneficial_isoforms": beneficial_present,
            "preserved_isoforms": sorted(set(present) & protected_set),
            "preservation_only_context": protected_only,
            "pathogenic_isoforms": pathogenic_present,
            "neutral_isoforms": neutral_present,
            "conflict_between_objectives": conflict,
            "shared_with_beneficial": shared_with_beneficial,
            "unique_to_pathogenic": unique_to_pathogenic,
            "unique_to_beneficial": unique_to_beneficial,
            "terminal_donor_isoforms": terminal_for_isoforms,
            "pathogenic_gain": pathogenic_gain,
            "beneficial_penalty": beneficial_penalty,
            "net_leverage": net_leverage,
            "net_effect_hint": net_hint,
            "ranking_basis": ranking_basis,
        }
        if gene_wide_mode:
            conservation_score = _conservation_for_site(site_entry)
            if conservation_score is not None:
                entry_dict["conservation_score"] = conservation_score
        if isoform_knockdown_targets:
            entry_dict["site_uniqueness_count"] = present_count

        if decision_required:
            decision_key = canonical_label or entry_dict["label_hint"]
            pending_entries.append(
                {
                    "entry": entry_dict,
                    "decision_key": decision_key,
                    "present": present,
                    "beneficial_present": beneficial_present,
                    "pathogenic_present": pathogenic_present,
                    "iso_status_list": iso_status_list,
                    "covers_all": bool(site_entry.get("covers_all_isoforms")),
                }
            )
        else:
            candidate_entries.append(entry_dict)

    if pending_entries:
        decision_payload: List[Dict[str, Any]] = []
        for item in pending_entries:
            junction_isoforms = [
                {
                    "label": iso_info["label"],
                    "role": iso_info["role"],
                    "targetable": bool(iso_info.get("targetable")),
                }
                for iso_info in item.get("iso_status_list", [])
            ]
            decision_payload.append(
                {
                    "label": item["decision_key"],
                    "isoforms": junction_isoforms,
                    "all_isoforms_shared": bool(item.get("covers_all")),
                }
            )

        decisions = resolve_mixed_junction_directions(user_request or "", decision_payload, agent_trace)
        for item in pending_entries:
            decision = decisions.get(item["decision_key"])
            if not decision:
                continue
            direction = (decision.get("direction") or "").lower()
            if direction == "skip":
                continue
            if direction == "increase" and item.get("covers_all"):
                continue
            if direction not in {"increase", "decrease"}:
                continue
            entry = item["entry"]
            if direction == "increase":
                target_isos = [iso for iso in item["present"] if iso in beneficial_set] or item["present"]
            else:
                target_isos = [iso for iso in item["present"] if iso in pathogenic_set] or item["present"]
            entry["recommended_directions"] = [
                {"isoform": iso, "direction": direction} for iso in target_isos
            ]
            entry["decision_direction"] = direction
            rationale = decision.get("rationale")
            if isinstance(rationale, str) and rationale.strip():
                entry["decision_rationale"] = rationale.strip()
            candidate_entries.append(entry)

    safeguard_candidates = _build_safeguard_candidates(candidate_entries)
    if isinstance(structured_goal, dict):
        structured_goal["safeguard_candidates"] = safeguard_candidates

    from aso_agents.preservation import protected_junctions
    protected = protected_junctions({**(structured_goal or {}), "isoform_transcripts": isoform_transcripts})
    candidate_entries = eligible_priorities(candidate_entries, protected)
    if not candidate_entries:
        return no_priorities(agent_trace)

    analysis_context = {
        "gene_symbol": structured_goal.get("gene_symbol") if isinstance(structured_goal, dict) else None,
        "desired_effect": structured_goal.get("desired_effect") if isinstance(structured_goal, dict) else None,
        "intent": structured_goal.get("intent") if isinstance(structured_goal, dict) else None,
        "isoform_objectives": isoform_objectives,
        "unique_splice_sites": unique_sites,
        "shared_splice_sites": fallback_sites,
        "splice_site_plan": structured_goal.get("splice_site_plan") if isinstance(structured_goal, dict) else None,
        "steric_site_candidates": candidate_entries,
        "safeguard_candidates": safeguard_candidates,
        "isoform_direction_map": isoform_direction_map,
        "preservation_references": preservation_reference_context(structured_goal or {}, isoform_transcripts),
        "preserved_isoforms": sorted(protected_set),
        "increase_isoforms": sorted(set(increase_isoforms)),
        "decrease_isoforms": sorted(set(decrease_isoforms)),
        "isoform_transcript_ids": transcript_context,
        "exon_nomenclature_resolutions": {
            str(label): deepcopy(details.get("exon_nomenclature_resolutions") or
                                 (details.get("metadata") or {}).get("exon_nomenclature_resolutions") or {})
            for label, details in isoform_transcripts.items() if isinstance(details, dict)
        },
        "user_request": user_request,
    }

    try:
        context_json = json.dumps(analysis_context, ensure_ascii=False, separators=(",", ":"))
    except Exception as exc:
        return {"error": f"analysis_context_serialization_failed: {exc}"}

    analysis_prompt = (
        "Only steric_site_candidates contains eligible priorities. Other site lists document reference context "
        "and monitoring obligations. Never promote a site from those lists to a priority. "
        "Focus on which exon junctions (acceptor or donor) should be modulated to satisfy all or part of the user objectives, "
        "highlight why they are compelling, and acknowledge every viable backup option drawn from steric_site_candidates. "
        "Preservation constraints are not requests to increase an isoform. Assess every protected reference and the shared/unique feature evidence explicitly. "
        "reference_scope describes physical sharing within the listed transcript catalog. Other objective metadata, including unique_splice_sites, concerns selected design transcripts only. Scope selectivity conclusions to those references; outside-catalog specificity remains unknown. "
        "A site present in both a suppressed and a protected transcript is not selective merely because the suppressed transcript uses it. "
        "Do not call a shared boundary a unique cryptic lever. Explain any proposed selectivity mechanism and uncertainties, and prioritize supported discriminatory routes when the user prioritizes preservation. "
        "The supplied exon_nomenclature_resolutions distinguish requested biological names from annotation indices. "
        "Explain verified alternate labels using their source-backed mapping and actual coordinates; a mapped structural "
        "index is the intended biological feature, not a different-exon fallback. An unresolved mapping cannot be "
        "treated as proof of biological nomenclature or silently replaced by an ordinal. "
        "Always refer to donor and acceptor junctions using the 'donor@<position>' or 'acceptor@<position>' format.\n\n"
        "Context for analysis:\n"
        f"{context_json}"
    )

    from aso_agents.splice_strategy_agent import InvalidPriorities
    try:
        analysis_text, strategy_trace = generate_splice_strategy_report(analysis_prompt, analysis_context)
        analysis_text = analysis_text.strip()
    except InvalidPriorities as exc:
        return {"error": "invalid_splice_priorities", "status": "invalid_priorities",
                "message": "The model could not supply a valid list of splice-site priorities. "
                           "The rejected list was withheld from the plan.",
                "agent_trace": agent_trace + exc.traces}
    except Exception as exc:
        return {"error": f"analysis_failed: {exc}"}

    if not analysis_text:
        return {"error": "analysis_empty"}

    agent_trace.extend(strategy_trace)

    strategy_model = _model_attribution_from_trace(
        DEFAULT_MODEL,
        strategy_trace,
    )

    return {
        "model": strategy_model,
        "analysis": analysis_text,
        "unique_splice_site_count": len(unique_sites),
        "additional_site_count": len(fallback_sites),
        "context_payload": analysis_context,
        "context_prompt": analysis_prompt,
        "agent_trace": agent_trace,
    }


def _slug_label(text: Optional[str], fallback: str = "isoform") -> str:
    if not text:
        return fallback
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower())
    slug = slug.strip("_")
    return slug or fallback


def _strand_char(value: Any, default: str = "+") -> str:
    if value is None:
        return default
    if isinstance(value, int):
        return "-" if value < 0 else "+"
    text = str(value).strip()
    if text in {"-", "-1"}:
        return "-"
    if text in {"+", "1"}:
        return "+"
    return default


def _select_isoform_for_utr(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    structured_goal: Dict[str, Any],
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    if not isoform_transcripts:
        return None, None

    transcript_lock = structured_goal.get("transcript_lock") if structured_goal.get("transcript_policy") == "user_locked" else None
    if isinstance(transcript_lock, dict):
        lock_value = transcript_lock.get("value")
        if lock_value:
            lock_text = str(lock_value).strip()
            lock_base = lock_text.split(".", 1)[0]
            for label, entry in isoform_transcripts.items():
                tid = entry.get("transcript_id") or entry.get("metadata", {}).get("id")
                if not tid:
                    continue
                tid_text = str(tid).strip()
                metadata = entry.get("metadata") or {}
                receipts = [metadata.get("reference_accession_resolution"),
                            *(metadata.get("reference_accession_resolutions") or [])]
                if any(isinstance(receipt, dict) and (
                        receipt.get("reference_accession") == lock_text
                        or (receipt.get("requested_accession") == lock_text
                            and receipt.get("exact_accession_verified") is True)) for receipt in receipts):
                    return label, entry
                identity = {**(entry.get("metadata") or {}), "id": tid_text}
                if (tid_text == lock_text or tid_text.split(".", 1)[0] == lock_base) and _source_identifier_matches(identity, lock_text):
                    return label, entry
            # A named reference cannot silently become the best available
            # different isoform (or a different unverified accession version).
            return None, None

    def _score(entry: Dict[str, Any]) -> Tuple[int, int, int]:
        meta = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        mane = 1 if meta.get("is_mane_select") or meta.get("mane_select") or meta.get("MANE_Select") else 0
        canonical = 1 if meta.get("is_canonical") else 0
        exon_len = 0
        for exon in entry.get("exons_tx") or []:
            try:
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                continue
            exon_len += abs(end - start) + 1
        return (mane, canonical, exon_len)

    best_label = None
    best_entry = None
    best_score: Optional[Tuple[int, int, int]] = None
    for label, entry in isoform_transcripts.items():
        score = _score(entry)
        if best_score is None or score > best_score:
            best_score = score
            best_label = label
            best_entry = entry

    return best_label, best_entry


def _build_utr_bed_rows(goal: Dict[str, Any], target_region: str) -> List[List[Any]]:
    isoform_transcripts = goal.get("isoform_transcripts") or {}
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return []

    iso_label, iso_entry = _select_isoform_for_utr(isoform_transcripts, goal)
    if not iso_entry:
        return []

    exons_tx = iso_entry.get("exons_tx") or []
    if not isinstance(exons_tx, list) or not exons_tx:
        return []

    strand = _strand_char(iso_entry.get("strand") or iso_entry.get("metadata", {}).get("strand"))
    iso_slug = _slug_label(iso_label or iso_entry.get("transcript_id") or "isoform")

    coding_indices: List[int] = []
    for idx, exon in enumerate(exons_tx):
        if not isinstance(exon, dict):
            continue
        if not exon.get("contains_coding"):
            continue
        if exon.get("coding_start_genomic") is None or exon.get("coding_end_genomic") is None:
            continue
        coding_indices.append(idx)

    if not coding_indices:
        return []

    def _exon_bounds(exon: Dict[str, Any]) -> Optional[Tuple[int, int]]:
        try:
            start = int(exon.get("start"))
            end = int(exon.get("end"))
        except Exception:
            return None
        low = min(start, end)
        high = max(start, end)
        return low, high

    if target_region == "utr5":
        anchor_idx = min(coding_indices)
        anchor_exon = exons_tx[anchor_idx]
        boundary = anchor_exon.get("coding_start_genomic") if strand == "+" else anchor_exon.get("coding_end_genomic")
        region_prefix = "utr5"
    else:
        anchor_idx = max(coding_indices)
        anchor_exon = exons_tx[anchor_idx]
        boundary = anchor_exon.get("coding_end_genomic") if strand == "+" else anchor_exon.get("coding_start_genomic")
        region_prefix = "utr3"

    rows: List[List[Any]] = []
    for idx, exon in enumerate(exons_tx):
        bounds = _exon_bounds(exon)
        if not bounds:
            continue
        exon_start, exon_end = bounds
        exon_index = exon.get("index", idx + 1)

        if target_region == "utr5":
            if idx > anchor_idx:
                continue
            if idx < anchor_idx:
                segment_start = exon_start
                segment_end = exon_end
            else:
                if boundary is None:
                    continue
                if strand == "+":
                    segment_start = exon_start
                    segment_end = boundary - 1
                else:
                    segment_start = boundary + 1
                    segment_end = exon_end
        else:
            if idx < anchor_idx:
                continue
            if idx > anchor_idx:
                segment_start = exon_start
                segment_end = exon_end
            else:
                if boundary is None:
                    continue
                if strand == "+":
                    segment_start = boundary + 1
                    segment_end = exon_end
                else:
                    segment_start = exon_start
                    segment_end = boundary - 1

        if segment_end < segment_start:
            continue

        chrom_raw = iso_entry.get("chrom") or iso_entry.get("metadata", {}).get("seq_region_name") or exon.get("seq_region_name")
        chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
        chrom = chrom_norm or chrom_short or chrom_raw
        if not chrom:
            continue

        start0 = max(0, int(segment_start) - 1)
        end_bp = int(segment_end)
        label = f"{region_prefix}_{iso_slug}_exon{exon_index}"
        rows.append([str(chrom), start0, end_bp, label, 0, strand])

    return rows


def _build_cds_bed_rows(goal: Dict[str, Any]) -> List[List[Any]]:
    isoform_transcripts = goal.get("isoform_transcripts") or {}
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return []

    iso_label, iso_entry = _select_isoform_for_utr(isoform_transcripts, goal)
    if not iso_entry:
        return []

    exons_tx = iso_entry.get("exons_tx") or []
    if not isinstance(exons_tx, list) or not exons_tx:
        return []

    strand = _strand_char(iso_entry.get("strand") or iso_entry.get("metadata", {}).get("strand"))
    iso_slug = _slug_label(iso_label or iso_entry.get("transcript_id") or "isoform")

    rows: List[List[Any]] = []
    for idx, exon in enumerate(exons_tx):
        if not isinstance(exon, dict):
            continue
        if not exon.get("contains_coding"):
            continue
        start_gen = exon.get("coding_start_genomic")
        end_gen = exon.get("coding_end_genomic")
        if start_gen is None or end_gen is None:
            continue
        try:
            start_gen = int(start_gen)
            end_gen = int(end_gen)
        except Exception:
            continue
        seg_start = min(start_gen, end_gen)
        seg_end = max(start_gen, end_gen)
        if seg_end <= seg_start:
            continue

        chrom_raw = iso_entry.get("chrom") or iso_entry.get("metadata", {}).get("seq_region_name") or exon.get("seq_region_name")
        chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
        chrom = chrom_norm or chrom_short or chrom_raw
        if not chrom:
            continue

        exon_index = exon.get("index", idx + 1)
        start0 = max(0, int(seg_start) - 1)
        end_bp = int(seg_end)
        label = f"cds_{iso_slug}_exon{exon_index}"
        rows.append([str(chrom), start0, end_bp, label, 0, strand])

    return rows


def _build_translation_start_bed_rows(goal: Dict[str, Any]) -> List[List[Any]]:
    isoform_transcripts = goal.get("isoform_transcripts") or {}
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return []

    iso_label, iso_entry = _select_isoform_for_utr(isoform_transcripts, goal)
    if not iso_entry:
        return []

    exons_tx = _ensure_cdna_positions(iso_entry.get("exons_tx") or [])
    if not isinstance(exons_tx, list) or not exons_tx:
        return []

    strand = _strand_char(iso_entry.get("strand") or iso_entry.get("metadata", {}).get("strand"))
    iso_slug = _slug_label(iso_label or iso_entry.get("transcript_id") or "isoform")

    coding_starts: List[int] = []
    coding_ends: List[int] = []
    for exon in exons_tx:
        if not isinstance(exon, dict):
            continue
        if not exon.get("contains_coding"):
            continue
        start_gen = exon.get("coding_start_genomic")
        end_gen = exon.get("coding_end_genomic")
        if isinstance(start_gen, int):
            coding_starts.append(start_gen)
        if isinstance(end_gen, int):
            coding_ends.append(end_gen)

    if not coding_starts or not coding_ends:
        return []

    if strand == "+":
        start_coord = min(coding_starts)
    else:
        start_coord = max(coding_ends)

    flanks = goal.get("flanks") if isinstance(goal, dict) else None
    if not isinstance(flanks, dict):
        flanks = {}
    default_window = 100
    up = _coerce_nonnegative_int(flanks.get("up"))
    down = _coerce_nonnegative_int(flanks.get("down"))
    up = default_window if up is None else up
    down = default_window if down is None else down

    start_cdna: Optional[int] = None
    transcript_end = 0
    for exon in exons_tx:
        if not isinstance(exon, dict):
            continue
        try:
            exon_left = min(int(exon["start"]), int(exon["end"]))
            exon_right = max(int(exon["start"]), int(exon["end"]))
            cdna_first = int(exon["cdna_start"])
            transcript_end = max(transcript_end, int(exon["cdna_end"]))
        except (KeyError, TypeError, ValueError):
            continue
        if exon_left <= start_coord <= exon_right:
            start_cdna = cdna_first + (
                start_coord - exon_left if strand == "+" else exon_right - start_coord
            )
    if start_cdna is None or transcript_end < start_cdna:
        return []

    # Resolve the window on the mature transcript first, then project each
    # exonic segment back to genomic BED.  A raw genomic flank can include an
    # intron and would falsely describe it as a mature-RNA target site.
    start0 = max(0, start_cdna - 1 - up)
    end_bp = min(transcript_end, start_cdna + down)
    if end_bp <= start0:
        return []
    label = f"translation_start_{iso_slug}"
    cdna_row = [str(iso_entry.get("transcript_id") or iso_label), start0, end_bp, label, 0, strand]
    return _map_cdna_bed_rows_to_genomic([cdna_row], iso_entry, iso_label)


def _make_steric_bed_rows(goal: Dict[str, Any]) -> List[List[Any]]:
    rows: List[List[Any]] = []
    explicit_targets = _normalize_explicit_splice_targets(goal, goal.get("isoform_transcripts") or {})
    if explicit_targets:
        flanks = goal.get("flanks") if isinstance(goal.get("flanks"), dict) else {}
        up = _coerce_positive_int(flanks.get("up"))
        down = _coerce_positive_int(flanks.get("down"))
        if up is None and down is None:
            up = 200
            down = 200
        for idx, target in enumerate(explicit_targets, start=1):
            chrom = target.get("chrom")
            start, end = _explicit_target_effective_span(target)
            strand = target.get("strand") or "+"
            if chrom is None or start is None or end is None:
                continue
            span_start = start
            span_end = end
            if up is not None or down is not None:
                flank_up = up if up is not None else 0
                flank_down = down if down is not None else 0
                if strand == "+":
                    span_start = max(1, start - flank_up)
                    span_end = end + flank_down
                else:
                    span_start = max(1, start - flank_down)
                    span_end = end + flank_up
            if span_end <= span_start:
                span_end = span_start + 1
            start0 = max(0, int(span_start) - 1)
            end_bp = int(span_end)
            label = target.get("label") or f"explicit_span_{idx}"
            rows.append([str(chrom), start0, end_bp, str(label), 0, strand])
        if rows:
            return rows
    steric = goal.get("steric_regions") or {}
    iso_regions = steric.get("isoform_regions") or {}
    global_region = steric.get("global_region") or {}
    chrom_hint = str(global_region.get("chrom")) if global_region.get("chrom") else None
    strand_hint = global_region.get("strand") or "+"
    WINDOW_BP = 200  # flank size for junction windows and trimming

    def _limit_flanks_for_bed(region: Dict[str, Any]) -> Dict[str, Any]:
        """Trim flanking intron spans to at most WINDOW_BP before writing BED rows."""
        trimmed = dict(region)
        start_raw = trimmed.get("start")
        end_raw = trimmed.get("end")
        junction_start = trimmed.get("junction_start")
        junction_end = trimmed.get("junction_end")
        if isinstance(start_raw, int) and isinstance(junction_start, int):
            if junction_start - start_raw > WINDOW_BP:
                trimmed["start"] = max(1, junction_start - WINDOW_BP)
        start_val = trimmed.get("start")
        start_floor = start_val if isinstance(start_val, int) else 1
        if isinstance(end_raw, int) and isinstance(junction_end, int):
            if end_raw - junction_end > WINDOW_BP:
                trimmed["end"] = max(start_floor, junction_end + WINDOW_BP)
        return trimmed

    def _add_region(label: str, region: Dict[str, Any]) -> None:
        if not isinstance(region, dict):
            return
        start = region.get("start")
        end = region.get("end")
        chrom = region.get("chrom") or chrom_hint
        strand = region.get("strand") or strand_hint or "+"
        if start is None or end is None or not chrom:
            return
        try:
            start0 = max(0, int(start) - 1)
            end_bp = int(end)
        except Exception:
            return
        if end_bp <= start0:
            return
        rows.append([str(chrom), start0, end_bp, label, 0, strand])

    def _collect_junctions() -> List[Tuple[str, int, str]]:
        junctions: List[Tuple[str, int, str]] = []

        plan_entries = goal.get("splice_site_plan")
        if isinstance(plan_entries, list):
            for entry in plan_entries:
                chrom = entry.get("chrom") or entry.get("chromosome") or chrom_hint
                position = entry.get("position")
                strand = entry.get("strand") or strand_hint or "+"
                if chrom and isinstance(position, int):
                    junctions.append((str(chrom), int(position), strand))
            if junctions:
                return junctions

        isoform_transcripts = goal.get("isoform_transcripts")
        if isinstance(isoform_transcripts, dict):
            for payload in isoform_transcripts.values():
                sites = payload.get("sites") or []
                for site in sites:
                    chrom_raw = site.get("chrom") or chrom_hint
                    strand_val = site.get("strand") or strand_hint or "+"
                    for pos in (site.get("acceptor"), site.get("donor")):
                        if chrom_raw and isinstance(pos, int):
                            junctions.append((str(chrom_raw), int(pos), strand_val or "+"))
        return junctions

    target_region = _normalize_target_region(goal.get("target_region"))
    if target_region == "cds":
        cds_rows = _build_cds_bed_rows(goal)
        if cds_rows:
            return cds_rows
        print("[warn] CDS targeting requested but CDS spans could not be derived; falling back to splice junction windows.")
    elif target_region == "translation_start":
        start_rows = _build_translation_start_bed_rows(goal)
        if start_rows:
            return start_rows
        print("[warn] Translation-start targeting requested but start-codon span could not be derived; falling back to splice junction windows.")
    elif target_region == "utrs":
        utr5_rows = _build_utr_bed_rows(goal, "utr5")
        utr3_rows = _build_utr_bed_rows(goal, "utr3")
        combined = [row for row in (utr5_rows + utr3_rows) if row]
        if combined:
            return combined
        print("[warn] UTR targeting requested but UTR spans could not be derived; falling back to splice junction windows.")
    elif target_region in {"utr3", "utr5"}:
        utr_rows = _build_utr_bed_rows(goal, target_region)
        if utr_rows:
            return utr_rows
        print("[warn] UTR targeting requested but UTR spans could not be derived; falling back to splice junction windows.")

    junctions = _collect_junctions()
    if junctions:
        windows_by_chrom: Dict[str, List[Tuple[int, int, Set[str]]]] = {}
        for chrom, pos, strand in junctions:
            start = max(1, pos - WINDOW_BP)
            end = pos + WINDOW_BP
            windows_by_chrom.setdefault(chrom, []).append((start, end, {strand or "+"}))

        for chrom, intervals in windows_by_chrom.items():
            intervals.sort(key=lambda item: item[0])
            merged: List[Tuple[int, int, Set[str]]] = []
            for start, end, strands in intervals:
                if not merged:
                    merged.append((start, end, set(strands)))
                    continue
                last_start, last_end, last_strands = merged[-1]
                if start <= last_end:
                    merged[-1] = (last_start, max(last_end, end), last_strands.union(strands))
                else:
                    merged.append((start, end, set(strands)))

            for idx, (start, end, strands) in enumerate(merged, start=1):
                strand = strands.pop() if len(strands) == 1 else "."
                region = {
                    "chrom": chrom,
                    "strand": strand or strand_hint or "+",
                    "start": start,
                    "end": end,
                    "junction_start": start,
                    "junction_end": end,
                }
                _add_region(f"junction_window_{chrom}_{idx}", region)

        if rows:
            return rows

    if global_region:
        _add_region("steric_global", _limit_flanks_for_bed(global_region))

    for label, region in iso_regions.items():
        _add_region(f"steric_{label}", _limit_flanks_for_bed(region))

    return rows


SNAPGENE_EXTENSIONS = (".dna", ".gb", ".gbk", ".genbank", ".snapgene")
SNAPGENE_PATH_PATTERN = re.compile(
    r"([A-Za-z]:)?[^\s\"']+\.(?:dna|gbk|genbank|gb|snapgene)",
    re.IGNORECASE,
)
snapgene_isoform_mapper_agent = Agent(
    name="SnapGene Isoform Mapper",
    instructions=(
        "Map each SnapGene file to the isoform label it represents.\n"
        "Input JSON: {user_request, isoform_objectives:[{isoform_label, desired_abundance, rationale}], snapgene_paths}\n"
        "Rules:\n"
        "- Assign every snapgene path to exactly one isoform_label.\n"
        "- Only use isoform_label values from isoform_objectives.\n"
        "- Prefer labels explicitly tied to the SnapGene file in the user_request.\n"
        "- Return the snapgene path string exactly as provided in the input.\n"
        "Output JSON only: {\"assignments\": [{\"path\": \"...\", \"isoform_label\": \"...\"}, ...]}.\n"
        "- If error_hint is provided, fix the output accordingly.\n"
    ),
    tools=[],
    model=DEFAULT_SMALL_MODEL,
)


def _revcomp(seq: str) -> str:
    comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(comp)[::-1]


def _resolve_snapgene_path(path_str: str) -> Optional[Path]:
    if not path_str:
        return None
    candidate = Path(path_str).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd().joinpath(candidate).resolve()
    if candidate.is_file():
        return candidate
    return None


def _detect_snapgene_paths(*texts: str) -> List[str]:
    found: List[str] = []
    seen: Set[str] = set()
    for text in texts:
        if not text:
            continue
        quoted = [match[2] for match in re.finditer(
            r"([\"'])(.+?\.(?:dna|gbk|genbank|gb|snapgene))\1", text, re.IGNORECASE)]
        candidates = quoted + [match.group(0) for match in SNAPGENE_PATH_PATTERN.finditer(text)]
        for candidate in candidates:
            # Try the literal name first: punctuation can be part of a filename.
            # Parentheses/brackets around a prose path are not part of that path.
            resolved = (_resolve_snapgene_path(candidate)
                        or _resolve_snapgene_path(candidate.lstrip("([{<")))
            if resolved:
                path_str = str(resolved)
                if path_str not in seen:
                    seen.add(path_str)
                    found.append(path_str)
    return found


def _select_snapgene_isoform_labels_with_llm(
    user_request: str,
    snapgene_paths: List[str],
    isoform_objectives: List[Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]] = None,
    max_attempts: int = 3,
) -> Dict[str, str]:
    if not snapgene_paths or not isoform_objectives:
        return {}
    objectives: List[Dict[str, Any]] = []
    valid_labels: Set[str] = set()
    snapgene_labels: Set[str] = set()
    for obj in isoform_objectives:
        label = str(obj.get("isoform_label") or "").strip()
        if not label:
            continue
        if structured_goal and _objective_uses_snapgene(obj, structured_goal):
            snapgene_labels.add(label)
        objectives.append(
            {
                "isoform_label": label,
                "desired_abundance": obj.get("desired_abundance"),
                "rationale": obj.get("rationale"),
            }
        )
    if snapgene_labels:
        valid_labels = set(snapgene_labels)
    else:
        valid_labels = {obj.get("isoform_label") for obj in isoform_objectives if obj.get("isoform_label")}
    if not objectives:
        return {}

    error_hint = ""
    for _ in range(max_attempts):
        payload = {
            "user_request": user_request or "",
            "isoform_objectives": objectives,
            "snapgene_paths": snapgene_paths,
            "error_hint": error_hint,
        }
        try:
            result = Runner._run_sync(
                snapgene_isoform_mapper_agent,
                input=json.dumps(payload, ensure_ascii=False),
                max_steps=1,
            )
        except Exception:
            result = None

        choice = result.final_output if result is not None else None
        parsed: Optional[Dict[str, Any]] = None
        if isinstance(choice, str):
            try:
                parsed = json.loads(choice)
            except Exception:
                parsed = None
        elif isinstance(choice, dict):
            parsed = choice

        assignments = (parsed or {}).get("assignments") if isinstance(parsed, dict) else None
        if not isinstance(assignments, list):
            error_hint = "Return JSON with assignments: list of {path, isoform_label}."
            continue

        mapping: Dict[str, str] = {}
        for item in assignments:
            if not isinstance(item, dict):
                continue
            path = item.get("path")
            label = item.get("isoform_label")
            if isinstance(path, str) and path in snapgene_paths and isinstance(label, str) and label in valid_labels:
                mapping[path] = label
        if len(mapping) == len(snapgene_paths):
            return mapping
        error_hint = "Each snapgene path must be assigned to a valid isoform_label from isoform_objectives."
    return {}


def _objective_uses_snapgene(objective: Dict[str, Any], structured_goal: Dict[str, Any]) -> bool:
    label = str(objective.get("isoform_label") or "").strip().lower()
    if "snapgene" in label or "snap gene" in label:
        return True
    if (objective.get("snapgene_path") or objective.get("source") == "snapgene"
            or (objective.get("artifact_ref_path") and not catalog_path(objective, structured_goal))):
        return True
    preseeded = structured_goal.get("preseeded_isoform_transcripts") or {}
    entry = preseeded.get(objective.get("isoform_label"))
    if isinstance(entry, dict):
        metadata = entry.get("metadata") or {}
        if str(metadata.get("source") or "").lower() == "snapgene":
            return True
    return False


def _normalize_snapgene_objective_labels(
    structured_goal: Dict[str, Any],
    snapgene_paths: List[str],
) -> Dict[str, str]:
    """Replace isoform labels that are raw snapgene paths with stable SnapGene labels."""
    if not isinstance(structured_goal, dict):
        return {}
    objectives = structured_goal.get("splice_isoform_objectives")
    if not isinstance(objectives, list) or not objectives:
        return {}
    path_set = {str(p) for p in snapgene_paths if p}
    if not path_set:
        return {}

    existing_labels: Set[str] = set()
    for obj in objectives:
        if isinstance(obj, dict):
            label = str(obj.get("isoform_label") or "").strip()
            if label:
                existing_labels.add(label)

    name_map: Dict[str, str] = {}
    stem_map: Dict[str, str] = {}
    for p in path_set:
        try:
            name_map.setdefault(Path(p).name, p)
            stem_map.setdefault(Path(p).stem, p)
        except Exception:
            continue

    def _strip_snapgene_prefix(raw: str) -> Optional[str]:
        if not raw:
            return None
        lowered = raw.strip().lower()
        if lowered.startswith("snapgene:") or lowered.startswith("snap gene:"):
            return raw.split(":", 1)[1].strip() or None
        return None

    def _resolve_path_from_label(label: str) -> Optional[str]:
        if not label:
            return None
        if label in path_set:
            return label
        maybe = _strip_snapgene_prefix(label)
        if maybe:
            if maybe in path_set:
                return maybe
            try:
                maybe_norm = str(Path(maybe).expanduser())
            except Exception:
                maybe_norm = maybe
            if maybe_norm in path_set:
                return maybe_norm
            try:
                maybe_name = Path(maybe).name
                maybe_stem = Path(maybe).stem
            except Exception:
                maybe_name = None
                maybe_stem = None
            if maybe_name and maybe_name in name_map:
                return name_map[maybe_name]
            if maybe_stem and maybe_stem in stem_map:
                return stem_map[maybe_stem]
        return None

    path_label_map: Dict[str, str] = {}
    for obj in objectives:
        if not isinstance(obj, dict):
            continue
        label = str(obj.get("isoform_label") or "").strip()
        resolved_path = _resolve_path_from_label(label)
        if not label or not resolved_path:
            continue
        filename = Path(resolved_path).name or Path(resolved_path).stem or "snapgene"
        base_label = f"SnapGene isoform ({filename})"
        new_label = base_label
        counter = 1
        while new_label in existing_labels:
            counter += 1
            new_label = f"{base_label} #{counter}"
        existing_labels.discard(label)
        existing_labels.add(new_label)
        obj["isoform_label"] = new_label
        path_label_map[resolved_path] = new_label

    if path_label_map:
        hints = structured_goal.get("site_direction_hints")
        if isinstance(hints, list):
            for hint in hints:
                if not isinstance(hint, dict):
                    continue
                label = str(hint.get("isoform_label") or "").strip()
                resolved = _resolve_path_from_label(label)
                if resolved and resolved in path_label_map:
                    hint["isoform_label"] = path_label_map[resolved]
        targets = structured_goal.get("explicit_splice_targets")
        if isinstance(targets, list):
            for target in targets:
                if not isinstance(target, dict):
                    continue
                label = str(target.get("isoform_label") or "").strip()
                resolved = _resolve_path_from_label(label)
                if resolved and resolved in path_label_map:
                    target["isoform_label"] = path_label_map[resolved]

    return path_label_map


def _snapgene_patient_reference_requested(structured_goal: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    if structured_goal.get("use_supplied_sequence_variants") is True:
        return True
    if isinstance(structured_goal.get("patient_variant"), dict):
        return True
    patient_variants = structured_goal.get("patient_variants")
    if isinstance(patient_variants, list) and patient_variants:
        return True
    patient_reference_cfg = structured_goal.get("patient_reference")
    if isinstance(patient_reference_cfg, dict):
        if patient_reference_cfg.get("fasta_path") or patient_reference_cfg.get("vcf_path"):
            return True
        if any(
            _coerce_bool(patient_reference_cfg.get(key))
            for key in (
                "build_from_snapgene",
                "generate_from_snapgene",
                "use_snapgene_variants",
            )
        ):
            return True
    return any(
        _coerce_bool(structured_goal.get(key))
        for key in (
            "build_patient_reference",
            "generate_patient_reference",
            "patient_reference_from_snapgene",
            "snapgene_patient_reference",
        )
    )


def _apply_patient_reference_from_snapgene_annotations(
    structured_goal: Optional[Dict[str, Any]],
    final_payload: Optional[Dict[str, Any]],
    run_dir: str,
    annotations: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(structured_goal, dict) or not run_dir:
        return None
    if structured_goal.get("patient_reference"):
        return structured_goal.get("patient_reference")

    variant_map: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}
    reference_path: Optional[Path] = None
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        ref_path = annotation.get("reference_fasta_path")
        if reference_path is None and isinstance(ref_path, str) and ref_path:
            candidate = Path(ref_path).expanduser()
            if candidate.exists():
                reference_path = candidate
        for variant in annotation.get("patient_variants") or []:
            if not isinstance(variant, dict):
                continue
            chrom = str(variant.get("chrom") or "").strip()
            pos = _coerce_positive_int(variant.get("pos"))
            ref = str(variant.get("ref") or "").strip().upper()
            alt = str(variant.get("alt") or "").strip().upper()
            if not chrom or pos is None or not ref or not alt:
                continue
            variant_map[(chrom, int(pos), ref, alt)] = {
                "chrom": chrom,
                "pos": int(pos),
                "ref": ref,
                "alt": alt,
            }

    if not variant_map:
        return None

    if reference_path is None or not reference_path.exists():
        species_key = normalize_species(structured_goal.get("species"))
        reference_path = Path(get_species_config(species_key).genome_fasta)
        if not reference_path.exists():
            return None

    patient_base_dir = canonical_run_path(run_dir, "patient_reference")
    aggregated_vcf_path = patient_base_dir / "patient_variants.vcf"
    aggregated_fasta_path = patient_base_dir / "patient_reference.fa"
    patient_base_dir.mkdir(parents=True, exist_ok=True)

    from aso_agents.snapgene_ingestion import merge_substitution_variants
    variant_list = merge_substitution_variants(list(variant_map.values()))
    sample_name = str(structured_goal.get("gene_symbol") or "patient")
    _write_patient_vcf(variant_list, reference_path, aggregated_vcf_path, sample_name=sample_name)

    if not _snapgene_patient_reference_requested(structured_goal):
        variant_evidence = {
            "vcf_path": str(aggregated_vcf_path),
            "reference_fasta_path": str(reference_path),
            "variant_count": len(variant_list),
            "patient_reference_fasta_generated": False,
            "note": (
                "SnapGene-derived sequence differences were recorded as variant evidence; "
                "no whole-genome patient FASTA was generated because the request did not "
                "explicitly ask for a patient-specific reference."
            ),
        }
        structured_goal["snapgene_variant_evidence"] = variant_evidence
        if isinstance(final_payload, dict):
            final_payload["snapgene_variant_evidence"] = deepcopy(variant_evidence)
        for annotation in annotations:
            if not isinstance(annotation, dict):
                continue
            annotation["snapgene_variant_evidence"] = deepcopy(variant_evidence)
        return None

    _write_patient_reference(reference_path, variant_list, aggregated_fasta_path, sample_name=sample_name)

    patient_reference = {
        "vcf_path": str(aggregated_vcf_path),
        "fasta_path": str(aggregated_fasta_path),
        "variant_count": len(variant_list),
        "matches_reference": False,
    }
    structured_goal["patient_reference"] = patient_reference
    structured_goal["patient_reference_combined"] = patient_reference
    if isinstance(final_payload, dict):
        final_payload["patient_reference"] = patient_reference
        final_payload["patient_reference_combined"] = patient_reference
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        annotation["patient_reference"] = patient_reference
        annotation["patient_reference_combined"] = patient_reference
    return patient_reference


def _prepare_snapgene_objectives(
    structured_goal: Optional[Dict[str, Any]],
    final_payload: Optional[Dict[str, Any]],
    run_dir: str = "",
    *,
    user_request: Optional[str] = None,
) -> Dict[str, Any]:
    if not isinstance(structured_goal, dict):
        return {}

    from aso_agents.isoform_outcome_contract import complete_isoform_outcomes
    complete_isoform_outcomes(structured_goal)

    raw_objectives = structured_goal.get("splice_isoform_objectives")
    isoform_objectives = raw_objectives if isinstance(raw_objectives, list) else []
    detected_texts: List[str] = []
    if isinstance(user_request, str) and user_request.strip():
        detected_texts.append(user_request)
    snapgene_path_value = str(structured_goal.get("snapgene_path") or "").strip()
    if snapgene_path_value:
        detected_texts.append(snapgene_path_value)
    for objective in isoform_objectives:
        if not isinstance(objective, dict):
            continue
        for key in ("isoform_label", "snapgene_path", "artifact_ref_path", "rationale"):
            text = str(objective.get(key) or "").strip()
            if text:
                detected_texts.append(text)
    detected_paths = _detect_snapgene_paths(*detected_texts)
    snapgene_paths = []
    # Typed paths survive spaces and punctuation, and cannot silently disappear
    # because a prose path detector fails. Format does not assign biological role.
    declared_paths = [ref.get("path") for ref in structured_goal.get("artifact_refs") or []
                      if isinstance(ref, dict)]
    declared_paths += [obj.get(key) for obj in isoform_objectives if isinstance(obj, dict)
                       for key in ("artifact_ref_path", "snapgene_path")]
    if snapgene_path_value:
        declared_paths.insert(0, snapgene_path_value)
    for path in declared_paths:
        if not isinstance(path, str) or Path(path).suffix.lower() not in SNAPGENE_EXTENSIONS:
            continue
        resolved = _resolve_snapgene_path(path)
        if resolved is None:
            raise ValueError("supplied_isoform_reference_unavailable: " + path)
        if str(resolved) not in snapgene_paths:
            snapgene_paths.append(str(resolved))
    snapgene_paths.extend(path for path in detected_paths if path not in snapgene_paths)
    if not snapgene_paths:
        return {}

    if snapgene_path_value:
        resolved_primary = _resolve_snapgene_path(snapgene_path_value)
        if resolved_primary:
            resolved_text = str(resolved_primary)
            if resolved_text not in snapgene_paths:
                snapgene_paths.insert(0, resolved_text)

    from aso_agents.supplied_reference_identity import canonical_supplied_paths, single_declared_reference
    snapgene_paths = canonical_supplied_paths(snapgene_paths, structured_goal)
    path_label_map = _normalize_snapgene_objective_labels(structured_goal, snapgene_paths)
    for objective in isoform_objectives:
        if not isinstance(objective, dict):
            continue
        path_value = objective.get("artifact_ref_path") or objective.get("snapgene_path")
        if not path_value:
            continue
        resolved = _resolve_snapgene_path(path_value)
        label = str(objective.get("isoform_label") or "").strip()
        if resolved and label:
            path = str(resolved)
            if path in path_label_map and path_label_map[path] != label:
                raise ValueError("supplied_isoform_reference_ambiguous: " + path)
            path_label_map[path] = label
    declared_reference = single_declared_reference(structured_goal)
    # A named desired splice product is an outcome, not a label for the input
    # template. Explicit objective/file bindings above take precedence; otherwise
    # bind the sole file to the sole typed reference and verify that identity.
    if len(snapgene_paths) == 1 and declared_reference and not path_label_map:
        path_label_map[snapgene_paths[0]] = declared_reference
    unresolved_paths = [path for path in snapgene_paths if path not in path_label_map]
    if unresolved_paths and isoform_objectives:
        llm_mapping = _select_snapgene_isoform_labels_with_llm(
            user_request or "",
            unresolved_paths,
            isoform_objectives,
            structured_goal,
        )
        if isinstance(llm_mapping, dict):
            for path, label in llm_mapping.items():
                if path not in path_label_map and isinstance(label, str) and label.strip():
                    path_label_map[path] = label.strip()

    reverse_label_map: Dict[str, str] = {}
    for path, label in path_label_map.items():
        if isinstance(label, str) and label.strip():
            if label in reverse_label_map and reverse_label_map[label] != path:
                raise ValueError("supplied_isoform_reference_ambiguous: " + label)
            reverse_label_map[label] = path

    for target in structured_goal.get("evaluation_targets") or []:
        if not isinstance(target, dict):
            continue
        path = target.get("artifact_ref_path") or target.get("isoform_label")
        if not isinstance(path, str):
            continue
        resolved = _resolve_snapgene_path(path)
        if resolved and str(resolved) in path_label_map:
            target["isoform_label"] = path_label_map[str(resolved)]

    for objective in isoform_objectives:
        if not isinstance(objective, dict):
            continue
        label = str(objective.get("isoform_label") or "").strip()
        mapped_path = reverse_label_map.get(label)
        if mapped_path:
            objective["source"] = "snapgene"
            objective["snapgene_path"] = mapped_path

    if isinstance(final_payload, dict) and isoform_objectives:
        final_payload["splice_isoform_objectives"] = deepcopy(isoform_objectives)

    preseeded = structured_goal.get("preseeded_isoform_transcripts")
    if not isinstance(preseeded, dict):
        preseeded = {}
    else:
        preseeded = deepcopy(preseeded)

    existing_annotations_raw = structured_goal.get("snapgene_annotations")
    existing_annotations: Dict[str, Dict[str, Any]] = {}
    if isinstance(existing_annotations_raw, dict):
        for label, annotation in existing_annotations_raw.items():
            if isinstance(annotation, dict):
                existing_annotations[str(label)] = deepcopy(annotation)
    existing_single = structured_goal.get("snapgene_annotation")
    if isinstance(existing_single, dict):
        single_label = str(existing_single.get("snapgene_label") or "").strip()
        if single_label:
            existing_annotations.setdefault(single_label, deepcopy(existing_single))

    prepared_annotations: Dict[str, Dict[str, Any]] = {}
    expected_chroms = _collect_expected_chroms(structured_goal)
    expected_strand = _collect_expected_strand(structured_goal)
    species_key = normalize_species(structured_goal.get("species"))
    patient_reference_fasta = _resolve_patient_reference_fasta(structured_goal)
    # Discover differences independently of the decision to apply them. A default
    # false intake flag must not hide a supplied non-reference background.
    derive_patient_variants = True
    resolution_notes = final_payload.setdefault("isoform_resolution_notes", {}) if isinstance(final_payload, dict) else {}
    snapgene_errors: Dict[str, str] = {}

    for path in snapgene_paths:
        label = path_label_map.get(path)
        if not label:
            snapgene_errors[path] = "snapgene_label_unresolved"
            continue

        from aso_agents.supplied_reference_role import artifact_sha256
        input_sha256 = artifact_sha256(path)
        annotation = existing_annotations.get(label)
        if (not isinstance(annotation, dict) or str(annotation.get("snapgene_path") or "") != path
                or not annotation.get("variant_derivation_attempted")
                or annotation.get("input_file_sha256") != input_sha256):
            try:
                annotation = ingest_snapgene_file(
                    path,
                    gene_symbol=str(structured_goal.get("gene_symbol") or "").strip() or None,
                    expected_chroms=expected_chroms or None,
                    expected_strand=expected_strand,
                    reference_fasta_path=patient_reference_fasta,
                    species=species_key,
                    derive_patient_variants=derive_patient_variants,
                )
            except Exception as exc:
                snapgene_errors[path] = f"snapgene_ingest_failed: {exc}"
                continue
        annotation = deepcopy(annotation)
        annotation["input_file_sha256"] = input_sha256
        annotation["snapgene_label"] = label
        references = {obj.get("transcript_id") for obj in isoform_objectives
                      if isinstance(obj, dict) and obj.get("isoform_label") == label and obj.get("transcript_id")}
        if len(snapgene_paths) == 1 and declared_reference and label == declared_reference:
            references.add(declared_reference)
        if len(references) == 1:
            annotation["declared_reference"] = next(iter(references))
        prepared_annotations[label] = annotation

        transcript_entry = _build_snapgene_transcript_entry(annotation, label)
        if not isinstance(transcript_entry, dict):
            snapgene_errors[path] = "snapgene_transcript_entry_missing"
            continue
        preseeded[label] = transcript_entry

    if snapgene_errors:
        structured_goal["snapgene_resolution_errors"] = dict(snapgene_errors)
        if isinstance(final_payload, dict):
            final_payload["snapgene_resolution_errors"] = dict(snapgene_errors)
        raise ValueError("supplied_isoform_reference_unresolved: " + json.dumps(snapgene_errors, sort_keys=True))

    structured_goal.pop("snapgene_resolution_errors", None)
    if isinstance(final_payload, dict):
        final_payload.pop("snapgene_resolution_errors", None)

    if preseeded:
        structured_goal["preseeded_isoform_transcripts"] = deepcopy(preseeded)
        if isinstance(final_payload, dict):
            final_payload["preseeded_isoform_transcripts"] = deepcopy(preseeded)
        if isinstance(resolution_notes, dict):
            resolution_notes["preseeded_isoforms"] = sorted(preseeded.keys())

    if prepared_annotations:
        annotations_payload = deepcopy(prepared_annotations)
        structured_goal["snapgene_annotations"] = annotations_payload
        if isinstance(final_payload, dict):
            final_payload["snapgene_annotations"] = deepcopy(annotations_payload)
        if len(annotations_payload) == 1:
            only_label, only_annotation = next(iter(annotations_payload.items()))
            structured_goal["snapgene_annotation"] = deepcopy(only_annotation)
            structured_goal["snapgene_label"] = only_label
            if isinstance(final_payload, dict):
                final_payload["snapgene_annotation"] = deepcopy(only_annotation)
                final_payload["snapgene_label"] = only_label
        from aso_agents.supplied_reference_role import role_question, resolved_roles
        if _snapgene_patient_reference_requested(structured_goal):
            structured_goal["use_supplied_sequence_variants"] = True
        question = role_question(structured_goal, list(prepared_annotations.values()), user_request or "")
        roles = resolved_roles(structured_goal, list(prepared_annotations.values()), user_request or "")
        background_annotations = [annotation for annotation in prepared_annotations.values()
                                  if roles.get(str(Path(annotation["snapgene_path"]).resolve())) == "design_background"]
        if isinstance(final_payload, dict):
            final_payload["pending_supplied_reference_roles"] = deepcopy(structured_goal["pending_supplied_reference_roles"])
        if run_dir and background_annotations and not question:
            structured_goal["use_supplied_sequence_variants"] = True
            _apply_patient_reference_from_snapgene_annotations(
                structured_goal,
                final_payload,
                run_dir,
                background_annotations,
            )

    return {
        "snapgene_paths": snapgene_paths,
        "snapgene_labels": sorted(prepared_annotations.keys()),
        "preseeded_isoforms": sorted(preseeded.keys()),
        "errors": snapgene_errors,
        "clarification_request": question if prepared_annotations else None,
    }


def _normalize_chromosome_label(chrom: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    if not chrom:
        return None, None
    chrom_str = str(chrom)
    if chrom_str.lower().startswith("chr"):
        return chrom_str[3:], chrom_str
    return chrom_str, f"chr{chrom_str}"


def _encode_organism_name(species: Optional[str]) -> str:
    key = normalize_species(species)
    if key == "mouse":
        return "Mus musculus"
    return "Homo sapiens"


def _extract_rbp_binding_request(structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return None
    raw = structured_goal.get("rbp_binding")
    if not raw and isinstance(structured_goal.get("binding_site_tiling"), dict):
        tiling = structured_goal.get("binding_site_tiling") or {}
        binding_text = " ".join(
            str(tiling.get(key) or "")
            for key in ("source", "database", "assay", "feature_type", "site_type")
        ).lower()
        if any(token in binding_text for token in ("rbp", "eclip", "encode", "clip")):
            raw = {
                "rbp": tiling.get("rbp") or tiling.get("factor") or tiling.get("target") or tiling.get("protein"),
                "assay": tiling.get("assay") or "eCLIP",
                "biosample_hint": tiling.get("biosample_hint") or tiling.get("cell_line") or tiling.get("biosample"),
                "max_peaks": tiling.get("max_peaks") or tiling.get("top_n") or tiling.get("limit"),
                "aso_overlap_requirement": (
                    tiling.get("aso_overlap_requirement")
                    or tiling.get("overlap_requirement")
                    or tiling.get("overlap_rule")
                    or structured_goal.get("aso_overlap_requirement")
                ),
            }
    if not raw:
        return None
    if isinstance(raw, str):
        rbp = raw.strip()
        return {"rbp": rbp} if rbp else None
    if isinstance(raw, dict):
        rbp = raw.get("rbp") or raw.get("target") or raw.get("name")
        rbp_text = str(rbp).strip() if rbp else ""
        if not rbp_text:
            return None
        request = dict(raw)
        request["rbp"] = rbp_text
        overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            raw.get("aso_overlap_requirement")
            or raw.get("overlap_requirement")
            or raw.get("tile_overlap_requirement")
            or structured_goal.get("aso_overlap_requirement")
        )
        if overlap_requirement:
            request["aso_overlap_requirement"] = overlap_requirement
        return request
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                return {"rbp": entry.strip()}
            if isinstance(entry, dict):
                rbp = entry.get("rbp") or entry.get("target") or entry.get("name")
                rbp_text = str(rbp).strip() if rbp else ""
                if rbp_text:
                    request = dict(entry)
                    request["rbp"] = rbp_text
                    overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
                        entry.get("aso_overlap_requirement")
                        or entry.get("overlap_requirement")
                        or entry.get("tile_overlap_requirement")
                        or structured_goal.get("aso_overlap_requirement")
                    )
                    if overlap_requirement:
                        request["aso_overlap_requirement"] = overlap_requirement
                    return request
    return None


def _normalize_mirna_text_token(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = text.replace("microRNA", "miR").replace("MicroRNA", "miR")
    text = re.sub(r"\s+", "", text)
    text = text.replace("_", "-")
    text = re.sub(r"^(?!mir-|let-)[a-z]{3}-", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^mirna-", "miR-", text, flags=re.IGNORECASE)
    text = re.sub(r"^mirna", "miR", text, flags=re.IGNORECASE)
    text = re.sub(r"^mir(?=\d)", "miR-", text, flags=re.IGNORECASE)
    text = re.sub(r"^mir-", "miR-", text, flags=re.IGNORECASE)
    return text


def _mirna_alias_variants(value: Any) -> Set[str]:
    token = _normalize_mirna_text_token(value)
    if not token:
        return set()
    variants: Set[str] = {token.lower()}

    def _without_arm(text: str) -> str:
        return re.sub(r"-(?:3p|5p)$", "", text, flags=re.IGNORECASE)

    variants.add(_without_arm(token).lower())
    parts = [part for part in token.split("/") if part]
    if len(parts) > 1:
        prefix = ""
        first = parts[0]
        match = re.match(r"^([A-Za-z]+-)", first)
        if match:
            prefix = match.group(1)
        for part in parts:
            expanded = part
            if prefix and re.match(r"^\d", expanded):
                expanded = f"{prefix}{expanded}"
            expanded = _normalize_mirna_text_token(expanded)
            if expanded:
                variants.add(expanded.lower())
                variants.add(_without_arm(expanded).lower())
    return {variant for variant in variants if variant}


def _extract_mirna_ids_from_value(value: Any) -> List[str]:
    values: List[Any] = []
    if value is None:
        return []
    if isinstance(value, list):
        for item in value:
            values.extend(_extract_mirna_ids_from_value(item))
        return list(dict.fromkeys(str(item).strip() for item in values if str(item).strip()))
    if isinstance(value, dict):
        for key in (
            "mirnas",
            "miRNAs",
            "mirna_ids",
            "miRNA_ids",
            "mirna_family_or_id",
            "miRNA_family_or_id",
            "mirna_family",
            "miRNA_family",
            "family",
            "id",
            "name",
            "target",
            "targets",
        ):
            if key in value:
                values.extend(_extract_mirna_ids_from_value(value.get(key)))
        return list(dict.fromkeys(str(item).strip() for item in values if str(item).strip()))

    text = str(value or "").strip()
    if not text:
        return []
    chunks = [text]
    chunks.extend(
        part
        for part in re.split(r"\s*(?:,|;|\+|\band\b|\bor\b)\s*", text, flags=re.IGNORECASE)
        if part and part != text
    )
    out: List[str] = []
    for chunk in chunks:
        chunk_text = _normalize_mirna_text_token(chunk)
        if not chunk_text:
            continue
        out.append(chunk_text)
        if "/" in chunk_text:
            parts = [part for part in chunk_text.split("/") if part]
            prefix = ""
            match = re.match(r"^([A-Za-z]+-)", parts[0]) if parts else None
            if match:
                prefix = match.group(1)
            for part in parts:
                expanded = part
                if prefix and re.match(r"^\d", expanded):
                    expanded = f"{prefix}{expanded}"
                expanded = _normalize_mirna_text_token(expanded)
                if expanded:
                    out.append(expanded)
    return list(dict.fromkeys(item for item in out if item))


def _normalize_mirna_binding_request(
    raw: Any,
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    constraints = goal.get("constraints") if isinstance(goal.get("constraints"), dict) else {}
    request: Dict[str, Any] = {}
    if isinstance(raw, str):
        request["mirnas"] = [raw]
    elif isinstance(raw, list):
        request["mirnas"] = raw
    elif isinstance(raw, dict):
        request = dict(raw)
    else:
        return None

    mirnas = _extract_mirna_ids_from_value(request)
    if not mirnas:
        return None
    source = str(
        request.get("source")
        or request.get("database")
        or request.get("annotation_source")
        or "TargetScan"
    ).strip() or "TargetScan"
    target_level = overlap_rules._normalize_motif_target_level(
        request.get("target_level")
        or request.get("target_space")
        or request.get("coordinate_space")
        or "mature_mrna"
    ) or "mature_mrna"
    overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
        request.get("aso_overlap_requirement")
        or request.get("overlap_requirement")
        or request.get("overlap_rule")
        or goal.get("aso_overlap_requirement")
        or constraints.get("aso_overlap_requirement")
        or constraints.get("overlap_requirement")
    ) or "any_overlap"
    operator = _normalize_bed_operator(
        request.get("operator") or request.get("region_operator")
    ) or "union"
    normalized = {
        "mirnas": mirnas,
        "source": source,
        "target_level": target_level,
        "operator": operator,
        "aso_overlap_requirement": overlap_requirement,
    }
    for key in (
        "species_taxon_id",
        "max_sites",
        "transcript_id",
        "release",
        "include_nonconserved",
        "min_pct",
        "site_types",
    ):
        value = request.get(key)
        if value not in (None, "", [], {}):
            normalized[key] = deepcopy(value)
    return normalized


def _target_feature_as_mirna_binding(feature: Dict[str, Any], structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(feature, dict):
        return None
    descriptor = " ".join(
        str(feature.get(key) or "")
        for key in (
            "feature_type",
            "site_type",
            "source",
            "database",
            "annotation_source",
            "label",
            "name",
        )
    ).lower()
    has_mirna_keys = any(
        key in feature
        for key in (
            "mirnas",
            "miRNAs",
            "mirna_family_or_id",
            "miRNA_family_or_id",
            "mirna_family",
            "miRNA_family",
        )
    )
    if not has_mirna_keys and not any(token in descriptor for token in ("mirna", "microrna", "targetscan")):
        return None
    return _normalize_mirna_binding_request(feature, structured_goal)


def _target_feature_as_rbp_binding(feature: Dict[str, Any], structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(feature, dict):
        return None
    descriptor = " ".join(
        str(feature.get(key) or "")
        for key in ("feature_type", "site_type", "source", "database", "annotation_source", "label", "name", "assay")
    ).lower()
    if any(token in descriptor for token in ("mirna", "microrna", "targetscan")):
        return None
    rbp = feature.get("rbp") or feature.get("factor") or feature.get("protein") or feature.get("target")
    if not rbp:
        return None
    if not any(token in descriptor for token in ("rbp", "eclip", "encode", "clip", "binding")):
        return None
    request = {
        "rbp": rbp,
        "assay": feature.get("assay") or "eCLIP",
        "biosample_hint": feature.get("biosample_hint") or feature.get("biosample") or feature.get("cell_line"),
        "max_peaks": feature.get("max_peaks") or feature.get("top_n") or feature.get("limit"),
        "aso_overlap_requirement": (
            feature.get("aso_overlap_requirement")
            or feature.get("overlap_requirement")
            or feature.get("overlap_rule")
            or structured_goal.get("aso_overlap_requirement")
        ),
    }
    probe = {"rbp_binding": request, "aso_overlap_requirement": structured_goal.get("aso_overlap_requirement")}
    return _extract_rbp_binding_request(probe)


def _append_canonical_region_constraint(
    scope: Dict[str, Any],
    *,
    source_type: str,
    request_key: str,
    request: Dict[str, Any],
    label: str,
    operator: Optional[str] = None,
    overlap_requirement: Optional[str] = None,
) -> None:
    if not isinstance(scope, dict) or not isinstance(request, dict) or not request:
        return
    constraints = scope.get("region_constraints")
    if not isinstance(constraints, list):
        constraints = []
    else:
        constraints = list(constraints)
    entry = {
        "constraint_id": f"{source_type}_constraint_{len(constraints) + 1:02d}",
        "label": label,
        "source_type": source_type,
        "operator": operator or request.get("operator") or "union",
        "aso_overlap_requirement": overlap_requirement
        or overlap_rules._normalize_aso_overlap_requirement(request.get("aso_overlap_requirement"))
        or "any_overlap",
        request_key: deepcopy(request),
    }
    def _semantic_fingerprint(item: Dict[str, Any]) -> str:
        comparable = {
            "source_type": item.get("source_type"),
            "operator": item.get("operator"),
            "aso_overlap_requirement": item.get("aso_overlap_requirement"),
            request_key: item.get(request_key),
        }
        return json.dumps(comparable, sort_keys=True, default=str)

    fingerprint = _semantic_fingerprint(entry)
    existing = {
        _semantic_fingerprint(item)
        for item in constraints
        if isinstance(item, dict)
    }
    if fingerprint not in existing:
        constraints.append(entry)
    scope["region_constraints"] = constraints


def _normalize_binding_site_schemas_in_goal(structured_goal: Optional[Dict[str, Any]]) -> None:
    if not isinstance(structured_goal, dict):
        return

    if not isinstance(structured_goal.get("flanks"), dict) and isinstance(structured_goal.get("target_region"), dict):
        from_region = _canonicalize_relative_flanks(structured_goal["target_region"])
        if "up" in from_region or "down" in from_region:
            structured_goal["flanks"] = {key: from_region[key] for key in ("up", "down") if key in from_region}
    if isinstance(structured_goal.get("flanks"), dict):
        structured_goal["flanks"] = _canonicalize_relative_flanks(structured_goal["flanks"])
    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region:
        structured_goal["target_region"] = target_region
    elif "target_region" in structured_goal:
        structured_goal.pop("target_region", None)
    if str(structured_goal.get("intent") or "").strip().lower() == "binding":
        if _coerce_bool(structured_goal.get("run_splice_router")) is None:
            structured_goal["run_splice_router"] = False
        if _coerce_bool(structured_goal.get("run_splice_eval")) is None:
            structured_goal["run_splice_eval"] = False

    tiling = structured_goal.get("binding_site_tiling")
    if isinstance(tiling, dict):
        rbp_probe = _extract_rbp_binding_request({"binding_site_tiling": tiling, **structured_goal})
        if rbp_probe and not isinstance(structured_goal.get("rbp_binding"), dict):
            structured_goal["rbp_binding"] = rbp_probe
        mirna_probe = _normalize_mirna_binding_request(tiling, structured_goal)
        tiling_text = json.dumps(tiling, ensure_ascii=False, default=str).lower()
        if mirna_probe and any(token in tiling_text for token in ("mirna", "microrna", "targetscan")) and not isinstance(structured_goal.get("mirna_binding"), dict):
            structured_goal["mirna_binding"] = mirna_probe

    mirna_request = _normalize_mirna_binding_request(structured_goal.get("mirna_binding"), structured_goal)
    if mirna_request:
        structured_goal["mirna_binding"] = mirna_request

    target_features = structured_goal.get("target_features")
    if isinstance(target_features, list):
        for feature in target_features:
            if not isinstance(feature, dict):
                continue
            rbp_request = _target_feature_as_rbp_binding(feature, structured_goal)
            if rbp_request:
                if not isinstance(structured_goal.get("rbp_binding"), dict):
                    structured_goal["rbp_binding"] = rbp_request
                _append_canonical_region_constraint(
                    structured_goal,
                    source_type="rbp_binding",
                    request_key="rbp_binding",
                    request=rbp_request,
                    label=f"RBP:{rbp_request.get('rbp')}",
                    operator=feature.get("operator") or feature.get("region_operator") or "union",
                )
            mirna_feature = _target_feature_as_mirna_binding(feature, structured_goal)
            if mirna_feature:
                if not isinstance(structured_goal.get("mirna_binding"), dict):
                    structured_goal["mirna_binding"] = mirna_feature
                _append_canonical_region_constraint(
                    structured_goal,
                    source_type="mirna_binding",
                    request_key="mirna_binding",
                    request=mirna_feature,
                    label=f"miRNA:{';'.join(mirna_feature.get('mirnas') or [])}",
                    operator=feature.get("operator") or feature.get("region_operator") or "union",
                )

    for program in program_rules._iter_design_programs(structured_goal):
        changed = False
        if not isinstance(program.get("flanks"), dict) and isinstance(program.get("target_region"), dict):
            from_region = _canonicalize_relative_flanks(program["target_region"])
            if "up" in from_region or "down" in from_region:
                program["flanks"] = {key: from_region[key] for key in ("up", "down") if key in from_region}
                changed = True
        if isinstance(program.get("flanks"), dict):
            canonical_flanks = _canonicalize_relative_flanks(program["flanks"])
            if canonical_flanks != program["flanks"]:
                program["flanks"] = canonical_flanks
                changed = True
        program_region = _normalize_target_region(program.get("target_region"))
        if program_region:
            program["target_region"] = program_region
            changed = True
        if str(program.get("intent") or structured_goal.get("intent") or "").strip().lower() == "binding":
            if _coerce_bool(program.get("run_splice_router")) is None:
                program["run_splice_router"] = False
                changed = True
            if _coerce_bool(program.get("run_splice_eval")) is None:
                program["run_splice_eval"] = False
                changed = True
        tiling_program = program.get("binding_site_tiling")
        if isinstance(tiling_program, dict):
            mirna_program = _normalize_mirna_binding_request(tiling_program, structured_goal)
            tiling_text = json.dumps(tiling_program, ensure_ascii=False, default=str).lower()
            if mirna_program and any(token in tiling_text for token in ("mirna", "microrna", "targetscan")):
                _append_canonical_region_constraint(
                    program,
                    source_type="mirna_binding",
                    request_key="mirna_binding",
                    request=mirna_program,
                    label=f"miRNA:{';'.join(mirna_program.get('mirnas') or [])}",
                    operator=tiling_program.get("operator") or "union",
                )
                changed = True
            rbp_program = _extract_rbp_binding_request({"binding_site_tiling": tiling_program, **structured_goal})
            if rbp_program:
                _append_canonical_region_constraint(
                    program,
                    source_type="rbp_binding",
                    request_key="rbp_binding",
                    request=rbp_program,
                    label=f"RBP:{rbp_program.get('rbp')}",
                    operator=tiling_program.get("operator") or "union",
                )
                changed = True
        program_features = program.get("target_features")
        if isinstance(program_features, list):
            for feature in program_features:
                if not isinstance(feature, dict):
                    continue
                rbp_program = _target_feature_as_rbp_binding(feature, structured_goal)
                if rbp_program:
                    _append_canonical_region_constraint(
                        program,
                        source_type="rbp_binding",
                        request_key="rbp_binding",
                        request=rbp_program,
                        label=f"RBP:{rbp_program.get('rbp')}",
                        operator=feature.get("operator") or feature.get("region_operator") or "union",
                    )
                    changed = True
                mirna_program = _target_feature_as_mirna_binding(feature, structured_goal)
                if mirna_program:
                    _append_canonical_region_constraint(
                        program,
                        source_type="mirna_binding",
                        request_key="mirna_binding",
                        request=mirna_program,
                        label=f"miRNA:{';'.join(mirna_program.get('mirnas') or [])}",
                        operator=feature.get("operator") or feature.get("region_operator") or "union",
                    )
                    changed = True
        if changed:
            raw_programs = structured_goal.get("design_programs")
            if isinstance(raw_programs, list):
                for idx, raw_program in enumerate(raw_programs):
                    if (
                        isinstance(raw_program, dict)
                        and str(raw_program.get("program_id") or "").strip()
                        == str(program.get("program_id") or "").strip()
                    ):
                        raw_programs[idx] = program
                        break


def _normalize_binding_site_schemas_in_intake(intake_out: Dict[str, Any]) -> None:
    if not isinstance(intake_out, dict):
        return
    structured_goal = intake_out.get("structured_goal")
    if isinstance(structured_goal, dict):
        _normalize_binding_site_schemas_in_goal(structured_goal)


_IUPAC_MOTIF_REGEX: Dict[str, str] = {
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "U": "T",
    "R": "[AG]",
    "Y": "[CT]",
    "S": "[GC]",
    "W": "[AT]",
    "K": "[GT]",
    "M": "[AC]",
    "B": "[CGT]",
    "D": "[AGT]",
    "H": "[ACT]",
    "V": "[ACG]",
    "N": "[ACGT]",
}


def _normalize_motif_display_sequence(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().upper().replace(" ", "")
    if not text:
        return None
    allowed = set(_IUPAC_MOTIF_REGEX.keys()) | {"U"}
    if any(ch not in allowed for ch in text):
        return None
    return text


def _normalize_motif_sequence(value: Any) -> Optional[str]:
    text = _normalize_motif_display_sequence(value)
    if not text:
        return None
    text = text.replace("U", "T")
    if any(ch not in _IUPAC_MOTIF_REGEX for ch in text):
        return None
    return text


def _extract_embedded_motif_tokens(value: Any) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, str):
        return []
    text = str(value).strip().upper()
    if not text:
        return []
    tokens: List[str] = []
    seen: Set[str] = set()
    for match in re.findall(r"[ACGTURYSWKMBDHVN]{6,}", text):
        normalized = _normalize_motif_sequence(match)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        tokens.append(normalized)
    return tokens


def _motif_sequence_values_from_mapping(value: Any) -> List[Any]:
    if not isinstance(value, dict):
        return []
    values: List[Any] = []
    for key in (
        "motif",
        "motifs",
        "sequence",
        "sequences",
        "pattern",
        "patterns",
        "consensus",
        "consensus_sequence",
        "iupac",
        "iupac_motif",
        "motif_sequence",
        "motif_sequences",
    ):
        raw = value.get(key)
        if raw in (None, "", [], {}):
            continue
        if isinstance(raw, list):
            values.extend(raw)
        else:
            values.append(raw)
    return values


def _detect_motif_input_alphabet(motifs_input: List[str]) -> Optional[str]:
    cleaned = [str(motif).strip().upper() for motif in motifs_input if str(motif).strip()]
    if not cleaned:
        return None
    has_u = any("U" in motif for motif in cleaned)
    has_t = any("T" in motif for motif in cleaned)
    if has_u and has_t:
        return "mixed"
    if has_u:
        return "rna"
    return "dna"


def _motif_to_regex(motif: str) -> Optional[str]:
    normalized = _normalize_motif_sequence(motif)
    if not normalized:
        return None
    chunks: List[str] = []
    for ch in normalized:
        token = _IUPAC_MOTIF_REGEX.get(ch)
        if not token:
            return None
        chunks.append(token)
    return "".join(chunks)


def _revcomp_iupac(seq: str) -> str:
    complement = {
        "A": "T",
        "C": "G",
        "G": "C",
        "T": "A",
        "R": "Y",
        "Y": "R",
        "S": "S",
        "W": "W",
        "K": "M",
        "M": "K",
        "B": "V",
        "D": "H",
        "H": "D",
        "V": "B",
        "N": "N",
    }
    normalized = _normalize_motif_sequence(seq) or ""
    return "".join(complement.get(ch, "N") for ch in reversed(normalized))


def _extract_motif_tiling_request(structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return None

    raw_constraints = structured_goal.get("constraints")
    constraints = raw_constraints if isinstance(raw_constraints, dict) else {}
    raw_request = overlap_rules._raw_motif_tiling_request(structured_goal)
    if not raw_request:
        return None

    motifs_raw: Any = None
    motifs_input_raw: Any = None
    operator: Optional[str] = None
    max_hits: Optional[int] = None
    strand_mode = "transcribed"
    target_level = overlap_rules._normalize_motif_target_level(
        structured_goal.get("motif_target_level")
        or constraints.get("motif_target_level")
    )
    overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
        structured_goal.get("aso_overlap_requirement")
        or constraints.get("aso_overlap_requirement")
        or constraints.get("overlap_requirement")
        or constraints.get("tile_overlap_requirement")
    )

    if isinstance(raw_request, str):
        motifs_raw = [raw_request]
    elif isinstance(raw_request, list):
        motifs_raw = raw_request
    elif isinstance(raw_request, dict):
        motifs_raw = (
            raw_request.get("motifs")
            if raw_request.get("motifs") is not None
            else raw_request.get("patterns")
            if raw_request.get("patterns") is not None
            else raw_request.get("sequences")
            if raw_request.get("sequences") is not None
            else raw_request.get("motif")
        )
        motifs_input_raw = (
            raw_request.get("motifs_input")
            if raw_request.get("motifs_input") is not None
            else raw_request.get("motifs_display")
            if raw_request.get("motifs_display") is not None
            else raw_request.get("motifs_original")
        )
        operator = raw_request.get("operator") or raw_request.get("region_operator")
        max_hits = _coerce_positive_int(raw_request.get("max_hits"))
        strand_mode_raw = str(raw_request.get("strand_mode") or raw_request.get("search_strand") or "").strip().lower()
        if strand_mode_raw in {"both", "transcribed"}:
            strand_mode = strand_mode_raw
        overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            raw_request.get("aso_overlap_requirement")
            or raw_request.get("overlap_requirement")
            or raw_request.get("tile_overlap_requirement")
            or overlap_requirement
        )
        target_level = overlap_rules._normalize_motif_target_level(
            raw_request.get("target_level")
            or raw_request.get("target_space")
            or raw_request.get("coordinate_space")
            or raw_request.get("coordinate_system")
            or target_level
        )
    else:
        return None

    if motifs_raw is None:
        return None
    if not isinstance(motifs_raw, list):
        motifs_raw = [motifs_raw]
    if motifs_input_raw is None:
        motifs_input_raw = motifs_raw
    if not isinstance(motifs_input_raw, list):
        motifs_input_raw = [motifs_input_raw]

    motifs: List[str] = []
    motifs_input: List[str] = []
    seen: Set[str] = set()
    for idx, entry in enumerate(motifs_raw):
        display_entry = motifs_input_raw[idx] if idx < len(motifs_input_raw) else entry
        candidate_motifs: List[Tuple[str, str]] = []
        sequence_entries = _motif_sequence_values_from_mapping(entry) if isinstance(entry, dict) else [entry]
        display_entries = (
            _motif_sequence_values_from_mapping(display_entry)
            if isinstance(display_entry, dict)
            else [display_entry]
        )
        for seq_idx, sequence_entry in enumerate(sequence_entries):
            display_value = display_entries[seq_idx] if seq_idx < len(display_entries) else sequence_entry
            motif = _normalize_motif_sequence(sequence_entry)
            if motif:
                motif_display = _normalize_motif_display_sequence(display_value)
                if not motif_display:
                    motif_display = _normalize_motif_display_sequence(sequence_entry) or motif
                candidate_motifs.append((motif, motif_display))
            if display_value is not sequence_entry:
                display_motif = _normalize_motif_sequence(display_value)
                if display_motif:
                    candidate_motifs.append((display_motif, _normalize_motif_display_sequence(display_value) or display_motif))
            if not isinstance(sequence_entry, dict):
                embedded_tokens = _extract_embedded_motif_tokens(sequence_entry)
                candidate_motifs.extend((token, token) for token in embedded_tokens)

        for motif, motif_display in candidate_motifs:
            if not motif or motif in seen:
                continue
            seen.add(motif)
            motifs.append(motif)
            motifs_input.append(motif_display or motif)
    if not motifs:
        return None

    op = _normalize_bed_operator(operator) or "intersect"
    return {
        "motifs": motifs,
        "motifs_input": motifs_input,
        "motif_input_alphabet": _detect_motif_input_alphabet(motifs_input),
        "aso_overlap_requirement": overlap_requirement,
        "operator": op,
        "max_hits": max_hits,
        "strand_mode": strand_mode,
        "target_level": target_level,
    }


def _build_motif_bed_rows(
    structured_goal: Dict[str, Any],
    base_rows: Optional[List[List[Any]]],
) -> Tuple[List[List[Any]], Optional[Dict[str, Any]]]:
    request = _extract_motif_tiling_request(structured_goal)
    if not request:
        return [], None
    target_level = overlap_rules._normalize_motif_target_level(request.get("target_level"))
    motifs_input = request.get("motifs_input") or request.get("motifs") or []
    motif_input_alphabet = request.get("motif_input_alphabet")
    if target_level != "pre_mrna":
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": len(base_rows or []),
            "error": "motif_target_level_not_pre_mrna",
        }
    if not base_rows:
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": 0,
            "error": "motif_base_regions_empty",
        }

    species = normalize_species(structured_goal.get("species"))
    reference_fasta = _resolve_patient_reference_fasta(structured_goal)
    if not reference_fasta or not os.path.exists(reference_fasta):
        try:
            reference_fasta = os.fspath(get_species_config(species).genome_fasta)
        except Exception:
            reference_fasta = None
    if not reference_fasta or not os.path.exists(reference_fasta):
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": len(base_rows),
            "error": "motif_reference_fasta_missing",
        }

    try:
        fasta = Fasta(reference_fasta, rebuild=False)
    except Exception as exc:
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": len(base_rows),
            "error": f"motif_reference_open_failed:{exc}",
        }

    motifs = [str(m) for m in (request.get("motifs") or []) if str(m).strip()]
    if not motifs:
        return [], None
    operator = request.get("operator") or "intersect"
    strand_mode = request.get("strand_mode") or "transcribed"
    max_hits = _coerce_positive_int(request.get("max_hits"))

    regex_cache: Dict[str, re.Pattern[str]] = {}
    for motif in motifs:
        pattern = _motif_to_regex(motif)
        if not pattern:
            continue
        regex_cache[motif] = re.compile(f"(?=({pattern}))")
        if strand_mode == "both":
            rc = _revcomp_iupac(motif)
            if rc and rc not in regex_cache:
                rc_pattern = _motif_to_regex(rc)
                if rc_pattern:
                    regex_cache[rc] = re.compile(f"(?=({rc_pattern}))")

    rows: List[List[Any]] = []
    seen_rows: Set[Tuple[str, int, int, str, int, str]] = set()
    motif_counts: Dict[str, int] = {motif: 0 for motif in motifs}

    def _chrom_candidates(chrom_value: Any) -> List[str]:
        chrom_text = str(chrom_value or "").strip()
        if not chrom_text:
            return []
        chrom_short, chrom_pref = _normalize_chromosome_label(chrom_text)
        candidates = [chrom_text]
        if chrom_pref and chrom_pref not in candidates:
            candidates.append(chrom_pref)
        if chrom_short and chrom_short not in candidates:
            candidates.append(chrom_short)
        return candidates

    for source_row in base_rows:
        if not isinstance(source_row, list) or len(source_row) < 3:
            continue
        chrom_raw = source_row[0]
        try:
            start0 = int(source_row[1])
            end_bp = int(source_row[2])
        except Exception:
            continue
        if end_bp <= start0:
            continue
        row_strand = source_row[5] if len(source_row) > 5 and source_row[5] in {"+", "-"} else "."

        seq = None
        chrom_used = None
        for candidate in _chrom_candidates(chrom_raw):
            try:
                if candidate not in fasta:
                    continue
                fetched = str(fasta[candidate][start0:end_bp]).upper()
            except Exception:
                continue
            if fetched:
                seq = fetched
                chrom_used = candidate
                break
        if not seq or chrom_used is None:
            continue

        for motif in motifs:
            search_terms: List[str]
            if strand_mode == "both":
                rc = _revcomp_iupac(motif)
                search_terms = [motif]
                if rc and rc != motif:
                    search_terms.append(rc)
            elif strand_mode == "transcribed" and row_strand == "-":
                search_terms = [_revcomp_iupac(motif)]
            else:
                search_terms = [motif]

            for search_motif in search_terms:
                regex = regex_cache.get(search_motif)
                if regex is None:
                    continue
                for match in regex.finditer(seq):
                    hit_start0 = start0 + int(match.start())
                    hit_end = hit_start0 + len(search_motif)
                    if hit_end <= hit_start0:
                        continue
                    label = f"motif_{motif}"
                    bed_row = (str(chrom_used), hit_start0, hit_end, label, 0, row_strand)
                    if bed_row in seen_rows:
                        continue
                    seen_rows.add(bed_row)
                    rows.append([bed_row[0], bed_row[1], bed_row[2], bed_row[3], bed_row[4], bed_row[5]])
                    motif_counts[motif] = motif_counts.get(motif, 0) + 1
                    if max_hits is not None and len(rows) >= max_hits:
                        break
                if max_hits is not None and len(rows) >= max_hits:
                    break
            if max_hits is not None and len(rows) >= max_hits:
                break
        if max_hits is not None and len(rows) >= max_hits:
            break

    summary: Dict[str, Any] = {
        "motifs": motifs,
        "motifs_input": motifs_input,
        "motif_input_alphabet": motif_input_alphabet,
        "operator": operator,
        "strand_mode": strand_mode,
        "max_hits": max_hits,
        "target_level": target_level,
        "hit_count": len(rows),
        "hits_by_motif": motif_counts,
        "source_regions": len(base_rows),
        "reference_fasta": reference_fasta,
    }
    if not rows:
        summary["error"] = "motif_hits_empty"
    return rows, summary


def _build_motif_cdna_rows(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Tuple[List[List[Any]], Optional[Dict[str, Any]]]:
    request = _extract_motif_tiling_request(structured_goal)
    if not request:
        return [], None
    target_level = overlap_rules._normalize_motif_target_level(request.get("target_level"))
    if target_level != "mature_mrna":
        return [], None

    motifs_input = request.get("motifs_input") or request.get("motifs") or []
    motif_input_alphabet = request.get("motif_input_alphabet")
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": 0,
            "error": "motif_isoform_transcripts_missing",
        }

    iso_label = iso_label_primary
    if not iso_label or iso_label not in isoform_transcripts:
        iso_label = next(iter(isoform_transcripts.keys()), None)
    if not iso_label or iso_label not in isoform_transcripts:
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": 0,
            "error": "motif_primary_isoform_missing",
        }

    entry = isoform_transcripts.get(iso_label) or {}
    species = structured_goal.get("species") or "human"
    patient_fasta = _resolve_patient_reference_fasta(structured_goal)
    cdna_map = _build_isoform_cdna_sequences({iso_label: entry}, species, reference_fasta=patient_fasta)
    cdna_seq = cdna_map.get(iso_label)
    if not cdna_seq:
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": 1,
            "error": "motif_cdna_sequence_missing",
        }

    motifs = [str(m) for m in (request.get("motifs") or []) if str(m).strip()]
    if not motifs:
        return [], None
    operator = request.get("operator") or "intersect"
    strand_mode = request.get("strand_mode") or "transcribed"
    max_hits = _coerce_positive_int(request.get("max_hits"))

    regex_cache: Dict[str, re.Pattern[str]] = {}
    for motif in motifs:
        pattern = _motif_to_regex(motif)
        if not pattern:
            continue
        regex_cache[motif] = re.compile(f"(?=({pattern}))")
        if strand_mode == "both":
            rc = _revcomp_iupac(motif)
            if rc and rc not in regex_cache:
                rc_pattern = _motif_to_regex(rc)
                if rc_pattern:
                    regex_cache[rc] = re.compile(f"(?=({rc_pattern}))")

    strand_val = entry.get("strand")
    if strand_val is None and isinstance(entry.get("metadata"), dict):
        strand_val = entry["metadata"].get("strand")
    strand_char = "+" if str(strand_val) not in {"-", "-1"} else "-"
    chrom_label = entry.get("transcript_id") or entry.get("id") or iso_label

    rows: List[List[Any]] = []
    seen_rows: Set[Tuple[str, int, int, str, int, str]] = set()
    motif_counts: Dict[str, int] = {motif: 0 for motif in motifs}
    seq_upper = str(cdna_seq).upper()

    for motif in motifs:
        search_terms: List[str]
        if strand_mode == "both":
            rc = _revcomp_iupac(motif)
            search_terms = [motif]
            if rc and rc != motif:
                search_terms.append(rc)
        elif strand_mode == "transcribed" and strand_char == "-":
            search_terms = [_revcomp_iupac(motif)]
        else:
            search_terms = [motif]

        for search_motif in search_terms:
            regex = regex_cache.get(search_motif)
            if regex is None:
                continue
            for match in regex.finditer(seq_upper):
                hit_start0 = int(match.start())
                hit_end = hit_start0 + len(search_motif)
                if hit_end <= hit_start0:
                    continue
                label = f"motif_{motif}"
                bed_row = (str(chrom_label), hit_start0, hit_end, label, 0, strand_char)
                if bed_row in seen_rows:
                    continue
                seen_rows.add(bed_row)
                rows.append([bed_row[0], bed_row[1], bed_row[2], bed_row[3], bed_row[4], bed_row[5]])
                motif_counts[motif] = motif_counts.get(motif, 0) + 1
                if max_hits is not None and len(rows) >= max_hits:
                    break
            if max_hits is not None and len(rows) >= max_hits:
                break
        if max_hits is not None and len(rows) >= max_hits:
            break

    summary: Dict[str, Any] = {
        "motifs": motifs,
        "motifs_input": motifs_input,
        "motif_input_alphabet": motif_input_alphabet,
        "operator": operator,
        "strand_mode": strand_mode,
        "max_hits": max_hits,
        "target_level": target_level,
        "hit_count": len(rows),
        "hits_by_motif": motif_counts,
        "source_regions": 1,
        "isoform_label": iso_label,
        "transcript_id": str(chrom_label),
        "cdna_length": len(seq_upper),
    }
    if not rows:
        summary["error"] = "motif_hits_empty"
    return rows, summary


def _compute_gene_span(structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    spans: Dict[str, Dict[str, Any]] = {}

    def _update_span(chrom_raw: Any, start_val: Any, end_val: Any, strand_val: Any) -> None:
        if chrom_raw is None or start_val is None or end_val is None:
            return
        try:
            start_bp = int(start_val)
            end_bp = int(end_val)
        except Exception:
            return
        low = min(start_bp, end_bp)
        high = max(start_bp, end_bp)
        start0 = max(0, low - 1)
        chrom_short, chrom_pref = _normalize_chromosome_label(chrom_raw)
        chrom_norm = chrom_pref or chrom_short or str(chrom_raw)
        span = spans.get(chrom_norm)
        if not span:
            spans[chrom_norm] = {
                "chrom": chrom_norm,
                "chrom_short": chrom_short,
                "chrom_pref": chrom_pref,
                "start0": start0,
                "end": high,
                "strand": strand_val,
                "count": 1,
            }
            return
        span["start0"] = min(span["start0"], start0)
        span["end"] = max(span["end"], high)
        span["count"] = int(span.get("count", 0)) + 1
        if not span.get("strand") and strand_val:
            span["strand"] = strand_val

    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if isinstance(isoform_transcripts, dict):
        for entry in isoform_transcripts.values():
            if not isinstance(entry, dict):
                continue
            chrom_entry = entry.get("chrom") or (entry.get("metadata") or {}).get("seq_region_name")
            strand_entry = entry.get("strand") or (entry.get("metadata") or {}).get("strand")
            for exon in entry.get("exons_tx") or []:
                if not isinstance(exon, dict):
                    continue
                chrom = exon.get("seq_region_name") or chrom_entry
                _update_span(chrom, exon.get("start"), exon.get("end"), strand_entry)

    gene_wide = structured_goal.get("gene_wide_exons")
    if isinstance(gene_wide, dict):
        chrom_hint = gene_wide.get("chrom_hint")
        strand_hint = gene_wide.get("strand_hint")
        for exon in gene_wide.get("exons") or []:
            if not isinstance(exon, dict):
                continue
            chrom = exon.get("chrom") or chrom_hint
            _update_span(chrom, exon.get("start"), exon.get("end"), exon.get("strand") or strand_hint)

    if not spans:
        gene_symbol = structured_goal.get("gene_symbol")
        species = structured_goal.get("species")
        gene_id = structured_goal.get("gene_id")
        if gene_symbol:
            try:
                transcript_id = _pick_canonical_transcript_id(str(gene_symbol), str(species or "human"), gene_id=gene_id)
            except Exception:
                transcript_id = None
            if transcript_id:
                try:
                    tx = _fetch_transcript_structure(transcript_id)
                except Exception:
                    tx = None
                if isinstance(tx, dict):
                    chrom_hint = tx.get("seq_region_name")
                    strand_hint = tx.get("strand")
                    for exon in tx.get("exons_tx") or []:
                        if not isinstance(exon, dict):
                            continue
                        chrom = exon.get("seq_region_name") or chrom_hint
                        _update_span(chrom, exon.get("start"), exon.get("end"), exon.get("strand") or strand_hint)

    if not spans:
        return None
    ranked = sorted(
        spans.values(),
        key=lambda s: (int(s.get("count", 0)), int(s.get("end", 0)) - int(s.get("start0", 0))),
        reverse=True,
    )
    return ranked[0]


def _pick_encode_peak_candidate(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(result, dict):
        return None
    selected = result.get("selected")
    if isinstance(selected, dict) and selected.get("file_format") == "bed":
        return selected
    candidates = result.get("candidates") if isinstance(result.get("candidates"), list) else []
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("file_format") == "bed":
            return candidate
    return selected if isinstance(selected, dict) else None


def _download_encode_peak_file(url: str, output_path: str) -> None:
    headers = {"User-Agent": os.environ.get("HTTP_USER_AGENT", "aso-encode/0.1 (+https://example.org)")}
    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(output_path, "wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 128):
                if chunk:
                    handle.write(chunk)


def _parse_encode_bed_rows(
    bed_path: str,
    rbp: str,
    gene_span: Optional[Dict[str, Any]],
    max_peaks: Optional[int],
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    scored_rows: List[Tuple[float, List[Any]]] = []
    target_chrom = gene_span.get("chrom") if gene_span else None
    target_short = gene_span.get("chrom_short") if gene_span else None
    target_pref = gene_span.get("chrom_pref") if gene_span else None
    target_start0 = gene_span.get("start0") if gene_span else None
    target_end = gene_span.get("end") if gene_span else None

    if bed_path.endswith(".gz"):
        handle = gzip.open(bed_path, "rt", encoding="utf-8")
    else:
        handle = open(bed_path, "r", encoding="utf-8")
    with handle:
        for idx, line in enumerate(handle, start=1):
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            chrom = parts[0]
            try:
                start0 = int(parts[1])
                end_bp = int(parts[2])
            except Exception:
                continue
            if end_bp <= start0:
                continue
            if gene_span:
                chrom_short, chrom_pref = _normalize_chromosome_label(chrom)
                if target_chrom and chrom != target_chrom and chrom_short != target_chrom and chrom_pref != target_chrom:
                    if target_short and chrom != target_short and chrom_short != target_short and chrom_pref != target_short:
                        if target_pref and chrom != target_pref and chrom_short != target_pref and chrom_pref != target_pref:
                            continue
                if target_start0 is not None and target_end is not None:
                    if end_bp <= target_start0 or start0 >= target_end:
                        continue
            name = parts[3] if len(parts) > 3 and parts[3] else f"rbp_{rbp}_{idx}"
            score_val = 0
            if len(parts) > 4:
                try:
                    score_val = int(float(parts[4]))
                except Exception:
                    score_val = 0
            strand = parts[5] if len(parts) > 5 and parts[5] in {"+", "-", "."} else "."
            row = [chrom, start0, end_bp, name, score_val, strand]
            if max_peaks:
                scored_rows.append((float(score_val), row))
            else:
                rows.append(row)

    if max_peaks:
        scored_rows.sort(key=lambda item: item[0], reverse=True)
        rows = [row for _, row in scored_rows[:max_peaks]]
    return rows


def _union_bed_rows(
    base_rows: Optional[List[List[Any]]],
    extra_rows: Optional[List[List[Any]]],
) -> List[List[Any]]:
    combined: List[List[Any]] = []
    seen: Set[Tuple[Any, ...]] = set()
    for row_set in (base_rows or [], extra_rows or []):
        for row in row_set:
            key = tuple(row)
            if key in seen:
                continue
            seen.add(key)
            combined.append(row)
    return combined


def _intersect_bed_rows(
    base_rows: Optional[List[List[Any]]],
    overlay_rows: Optional[List[List[Any]]],
) -> List[List[Any]]:
    if not base_rows or not overlay_rows:
        return []

    overlay_by_chrom: Dict[str, List[List[Any]]] = {}
    for row in overlay_rows:
        if not isinstance(row, list) or len(row) < 3:
            continue
        chrom = str(row[0])
        overlay_by_chrom.setdefault(chrom, []).append(row)

    intersections: List[List[Any]] = []
    for base in base_rows:
        if not isinstance(base, list) or len(base) < 3:
            continue
        chrom = str(base[0])
        try:
            base_start = int(base[1])
            base_end = int(base[2])
        except Exception:
            continue
        if base_end <= base_start:
            continue

        for overlay in overlay_by_chrom.get(chrom, []):
            try:
                over_start = int(overlay[1])
                over_end = int(overlay[2])
            except Exception:
                continue
            if over_end <= over_start:
                continue
            start0 = max(base_start, over_start)
            end_bp = min(base_end, over_end)
            if end_bp <= start0:
                continue

            base_label = base[3] if len(base) > 3 else None
            over_label = overlay[3] if len(overlay) > 3 else None
            label = over_label or base_label or "intersection"
            if base_label and over_label and base_label != over_label:
                label = f"{over_label}|{base_label}"

            score_val = 0
            if len(overlay) > 4:
                try:
                    score_val = int(float(overlay[4]))
                except Exception:
                    score_val = 0

            base_strand = base[5] if len(base) > 5 else "."
            over_strand = overlay[5] if len(overlay) > 5 else "."
            strand = base_strand if base_strand in {"+", "-"} else over_strand
            if strand not in {"+", "-"}:
                strand = "."

            intersections.append([chrom, start0, end_bp, label, score_val, strand])
    return intersections


def _normalize_bed_operator(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"union", "intersect"}:
        return text
    return None


def _combine_bed_rows(
    base_rows: Optional[List[List[Any]]],
    rbp_rows: Optional[List[List[Any]]],
    operator: Optional[Any],
) -> List[List[Any]]:
    op = _normalize_bed_operator(operator) or "union"
    if op == "intersect":
        return _intersect_bed_rows(base_rows, rbp_rows)
    return _union_bed_rows(base_rows, rbp_rows)


def _expand_bed_rows_for_tile_overlap(
    rows: Optional[List[List[Any]]],
    tile_len: Optional[int],
) -> List[List[Any]]:
    if not rows:
        return []
    length = _coerce_positive_int(tile_len) or 20
    pad = max(0, int(length) - 1)
    expanded: List[List[Any]] = []
    seen: Set[Tuple[str, int, int, str, Any, str]] = set()
    for row in rows:
        if not isinstance(row, list) or len(row) < 3:
            continue
        chrom = str(row[0]) if row[0] is not None else ""
        if not chrom:
            continue
        try:
            start0 = int(row[1])
            end_bp = int(row[2])
        except Exception:
            continue
        if end_bp <= start0:
            continue
        label = str(row[3]) if len(row) > 3 and row[3] else "motif_overlap"
        score = row[4] if len(row) > 4 else 0
        strand = row[5] if len(row) > 5 and row[5] in {"+", "-", "."} else "."
        ex_start0 = max(0, start0 - pad)
        ex_end = end_bp + pad
        key = (chrom, ex_start0, ex_end, label, score, strand)
        if key in seen:
            continue
        seen.add(key)
        expanded.append([key[0], key[1], key[2], key[3], key[4], key[5]])
    return expanded


def _constraint_fingerprint(entry: Dict[str, Any]) -> Tuple[Any, ...]:
    if not isinstance(entry, dict):
        return ()
    source_type = str(entry.get("source_type") or "").strip()
    if source_type == "transcript_feature":
        return (source_type, entry.get("feature_name"), entry.get("reference_transcript_id"),
                entry.get("transcript_id"), entry.get("isoform_label"),
                entry.get("operator"), entry.get("aso_overlap_requirement"),
                entry.get("minimum_overlap_bp"))
    if source_type == "rbp_binding":
        rbp_binding = entry.get("rbp_binding") if isinstance(entry.get("rbp_binding"), dict) else {}
        return (
            source_type,
            str(rbp_binding.get("rbp") or "").strip().lower(),
            str(rbp_binding.get("assay") or "").strip().lower(),
            str(rbp_binding.get("biosample_hint") or "").strip().lower(),
            _coerce_positive_int(rbp_binding.get("max_peaks")) or 0,
            str(entry.get("operator") or "").strip().lower(),
            str(entry.get("aso_overlap_requirement") or "").strip().lower(),
        )
    if source_type == "motif_tiling":
        motif_tiling = entry.get("motif_tiling") if isinstance(entry.get("motif_tiling"), dict) else {}
        motifs = tuple(str(motif).strip().upper() for motif in motif_tiling.get("motifs") or [] if str(motif).strip())
        return (
            source_type,
            motifs,
            str(motif_tiling.get("target_level") or "").strip().lower(),
            str(motif_tiling.get("operator") or entry.get("operator") or "").strip().lower(),
            str(motif_tiling.get("strand_mode") or "").strip().lower(),
            _coerce_positive_int(motif_tiling.get("max_hits")) or 0,
            str(entry.get("aso_overlap_requirement") or "").strip().lower(),
        )
    if source_type == "mirna_binding":
        mirna_binding = entry.get("mirna_binding") if isinstance(entry.get("mirna_binding"), dict) else {}
        mirnas = tuple(str(mirna).strip().lower() for mirna in mirna_binding.get("mirnas") or [] if str(mirna).strip())
        return (
            source_type,
            mirnas,
            str(mirna_binding.get("source") or "").strip().lower(),
            str(mirna_binding.get("target_level") or "").strip().lower(),
            str(mirna_binding.get("operator") or entry.get("operator") or "").strip().lower(),
            _coerce_positive_int(mirna_binding.get("max_sites")) or 0,
            str(entry.get("aso_overlap_requirement") or "").strip().lower(),
        )
    if source_type == "exon":
        return (
            source_type,
            _coerce_standard_exon_constraint_label(entry.get("exon_label")) or 0,
            _constraint_transcript_id_key(entry.get("transcript_id") or entry.get("exon_numbering_transcript_id")),
            str(entry.get("isoform_label") or "").strip().lower(),
            str(entry.get("operator") or "").strip().lower(),
            str(entry.get("aso_overlap_requirement") or "").strip().lower(),
        )
    if source_type == "explicit_rows":
        rows_sig = tuple(
            (
                str(row[0]),
                int(row[1]),
                int(row[2]),
                str(row[5]) if len(row) > 5 else ".",
            )
            for row in _normalize_constraint_rows_payload(
                entry.get("rows"),
                coordinate_space=str(entry.get("coordinate_space") or "genomic"),
            )
        )
        return (
            source_type,
            str(entry.get("coordinate_space") or "").strip().lower(),
            rows_sig,
            str(entry.get("operator") or "").strip().lower(),
            str(entry.get("aso_overlap_requirement") or "").strip().lower(),
        )
    return (source_type, str(entry.get("constraint_id") or "").strip())


def _goal_region_constraints(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    constraints = _normalize_region_constraints(structured_goal.get("region_constraints"), context=structured_goal)
    default_overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
        structured_goal.get("aso_overlap_requirement")
    )
    if default_overlap_requirement:
        patched_constraints: List[Dict[str, Any]] = []
        for entry in constraints:
            if not isinstance(entry, dict):
                continue
            patched = dict(entry)
            if not overlap_rules._normalize_aso_overlap_requirement(patched.get("aso_overlap_requirement")):
                patched["aso_overlap_requirement"] = default_overlap_requirement
            patched_constraints.append(patched)
        constraints = patched_constraints
    seen = {_constraint_fingerprint(entry) for entry in constraints}
    has_explicit_user_interval_constraints = any(
        isinstance(entry, dict)
        and str(entry.get("source_type") or "").strip() == "explicit_rows"
        and isinstance(entry.get("intervals_bed0_half_open"), list)
        and str(entry.get("source") or "").strip().lower().replace("-", "_").replace(" ", "_")
        in {"", "user_provided_bed_intervals", "user_provided_intervals", "explicit_bed_intervals", "explicit_intervals", "bed_intervals"}
        for entry in constraints
    )
    if (
        has_explicit_user_interval_constraints
        and str(structured_goal.get("intent") or "").strip().lower() == "binding"
    ):
        return constraints

    rbp_request = _extract_rbp_binding_request(structured_goal)
    if rbp_request:
        rbp_constraint = {
            "constraint_id": "rbp_binding_constraint",
            "label": f"RBP:{str(rbp_request.get('rbp') or '').strip()}",
            "source_type": "rbp_binding",
            "operator": _normalize_bed_operator(structured_goal.get("rbp_region_operator")) or "union",
            "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(rbp_request.get("aso_overlap_requirement")),
            "rbp_binding": rbp_request,
        }
        fingerprint = _constraint_fingerprint(rbp_constraint)
        if fingerprint and fingerprint not in seen:
            constraints.append(rbp_constraint)
            seen.add(fingerprint)

    motif_request = _extract_motif_tiling_request(structured_goal)
    if motif_request:
        motif_constraint = {
            "constraint_id": "motif_tiling_constraint",
            "label": "motif_tiling",
            "source_type": "motif_tiling",
            "operator": _normalize_bed_operator(motif_request.get("operator")) or "intersect",
            "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(motif_request.get("aso_overlap_requirement")),
            "motif_tiling": motif_request,
        }
        fingerprint = _constraint_fingerprint(motif_constraint)
        if fingerprint and fingerprint not in seen:
            constraints.append(motif_constraint)
            seen.add(fingerprint)

    for named_constraint in _named_motif_splice_relative_constraints(structured_goal):
        fingerprint = _constraint_fingerprint(named_constraint)
        if fingerprint and fingerprint not in seen:
            constraints.append(named_constraint)
            seen.add(fingerprint)

    mirna_request = _normalize_mirna_binding_request(structured_goal.get("mirna_binding"), structured_goal)
    if mirna_request:
        mirna_label = ";".join(str(item).strip() for item in mirna_request.get("mirnas") or [] if str(item).strip())
        mirna_constraint = {
            "constraint_id": "mirna_binding_constraint",
            "label": f"miRNA:{mirna_label}" if mirna_label else "miRNA",
            "source_type": "mirna_binding",
            "operator": _normalize_bed_operator(mirna_request.get("operator")) or "union",
            "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(mirna_request.get("aso_overlap_requirement")) or "any_overlap",
            "mirna_binding": mirna_request,
        }
        fingerprint = _constraint_fingerprint(mirna_constraint)
        if fingerprint and fingerprint not in seen:
            constraints.append(mirna_constraint)
            seen.add(fingerprint)

    return constraints


def _named_motif_splice_relative_constraints(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    raw_request = overlap_rules._raw_motif_tiling_request(structured_goal)
    if not isinstance(raw_request, dict):
        return []
    raw_motifs = raw_request.get("motifs")
    if raw_motifs is None:
        raw_motifs = raw_request.get("features") or raw_request.get("sites")
    if not isinstance(raw_motifs, list):
        raw_motifs = [raw_motifs] if isinstance(raw_motifs, dict) else []
    constraints: List[Dict[str, Any]] = []
    default_operator = _normalize_bed_operator(raw_request.get("operator")) or "union"
    default_overlap = overlap_rules._normalize_aso_overlap_requirement(
        raw_request.get("aso_overlap_requirement")
        or structured_goal.get("aso_overlap_requirement")
    )
    for idx, motif_entry in enumerate(raw_motifs, start=1):
        if not isinstance(motif_entry, dict):
            continue
        if _extract_motif_tiling_request({"motif_tiling": {"motifs": [motif_entry]}}):
            continue
        relative_window = _splice_relative_window_from_mapping(motif_entry)
        if not relative_window:
            continue
        feature_name = str(
            relative_window.get("feature_name")
            or motif_entry.get("motif_name")
            or motif_entry.get("name")
            or motif_entry.get("label")
            or f"named_motif_{idx}"
        ).strip()
        source_id = _slug_label(feature_name, f"named_motif_{idx}")
        constraint = {
            "constraint_id": f"named_motif_relative_window_{source_id}",
            "label": feature_name,
            "source_type": "splice_relative_window",
            "operator": default_operator,
            "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(
                motif_entry.get("aso_overlap_requirement")
            )
            or default_overlap
            or "any_overlap",
            "splice_relative_window": relative_window,
        }
        if relative_window.get("exon_label") is not None:
            constraint["exon_label"] = relative_window.get("exon_label")
        if relative_window.get("reference_transcript_id"):
            constraint["exon_numbering_transcript_id"] = relative_window.get("reference_transcript_id")
        constraints.append(constraint)
    return _normalize_region_constraints(constraints, context=structured_goal)


def _program_region_constraints(program: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(program, dict):
        return []
    return _normalize_region_constraints(program.get("region_constraints"), context=program)


def _normalize_rbp_assay(value: Any) -> str:
    """Database/source descriptions do not name an experimental assay."""
    text = str(value or "").strip()
    words = set(re.findall(r"[a-z]+", text.lower()))
    generic = {"encode", "rbp", "rna", "binding", "protein", "site", "sites", "annotation", "annotations",
               "data", "peak", "peaks", "dataset", "datasets", "source", "experiment", "experiments", "assay", "assays"}
    return "eCLIP" if not words or words <= generic else text


def _materialize_rbp_binding_rows(
    rbp_request: Dict[str, Any],
    structured_goal: Dict[str, Any],
    run_dir: str,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    rbp = str(rbp_request.get("rbp") or "").strip()
    if not rbp:
        return [], {"error": "rbp_name_missing"}
    if services._select_encode_rbp_dataset is None:
        return [], {"rbp": rbp, "error": "encode_rbp_helper_unavailable"}

    species_key = normalize_species(structured_goal.get("species"))
    assembly = rbp_request.get("assembly") or get_species_config(species_key).ucsc_build
    assay = _normalize_rbp_assay(rbp_request.get("assay"))
    biosample_hint = rbp_request.get("biosample_hint")
    include_non_released = bool(rbp_request.get("include_non_released"))
    max_peaks = _coerce_positive_int(rbp_request.get("max_peaks"))
    allow_assembly_fallback = species_key != "mouse"

    summary: Dict[str, Any] = {
        "rbp": rbp,
        "assay": assay,
        "requested_assay_text": rbp_request.get("assay"),
        "assay_resolution": "eCLIP default for a generic RBP annotation source" if assay != rbp_request.get("assay") else "explicit assay",
        "assembly": assembly,
        "biosample_hint": biosample_hint,
        "assembly_fallback": allow_assembly_fallback,
    }
    try:
        result = services._select_encode_rbp_dataset(
            rbp=rbp,
            assay_title=assay,
            organism=_encode_organism_name(species_key),
            assembly=assembly,
            biosample_hint=biosample_hint,
            include_non_released=include_non_released,
            allow_assembly_fallback=allow_assembly_fallback,
        )
    except requests.RequestException as exc:
        summary["error"] = f"encode_query_failed: {exc}"
        return [], summary

    summary["encode_notes"] = result.get("notes") if isinstance(result, dict) else None
    if isinstance(result, dict) and result.get("assay_resolution"):
        summary["assay_resolution"] = result["assay_resolution"]
        summary["assay"] = result["assay_resolution"].get("resolved")
    if isinstance(result, dict) and result.get("error"):
        summary.update(status="unavailable", error=result["error"])
        return [], summary

    candidate = _pick_encode_peak_candidate(result if isinstance(result, dict) else {})
    if not candidate:
        if not allow_assembly_fallback and assembly:
            summary["error"] = f"encode_no_matching_assembly:{assembly}"
            summary["message"] = (
                f"No ENCODE peak files match assembly {assembly!r} for {rbp}. "
                "Mouse queries require an exact assembly match; no fallback was attempted."
            )
        else:
            summary["error"] = "encode_no_candidate_dataset"
        return [], summary
    summary["selected_dataset"] = candidate

    if candidate.get("file_format") != "bed":
        summary["error"] = "encode_peak_format_not_bed"
        return [], summary
    download_url = candidate.get("download_url")
    if not download_url:
        summary["error"] = "encode_peak_download_url_missing"
        return [], summary

    accession = candidate.get("file_accession") or "encode_peaks"
    ext = ".bed.gz" if download_url.endswith(".gz") else ".bed"
    bed_path = str(canonical_run_path(run_dir, f"{accession}{ext}"))
    ensure_run_parent(Path(bed_path))
    if not os.path.exists(bed_path):
        try:
            _download_encode_peak_file(download_url, bed_path)
        except requests.RequestException as exc:
            summary["error"] = f"encode_peak_download_failed: {exc}"
            return [], summary

    # Source constraints are materialized before steric region generation.
    # Resolve the same native reference now, so feature clipping does not turn
    # a not-yet-loaded UTR into evidence that no source peaks were present.
    _ensure_isoform_transcripts_for_target_region(structured_goal)
    gene_span = _compute_gene_span(structured_goal)
    if (structured_goal.get("gene_symbol") or structured_goal.get("gene_id")) and not gene_span:
        summary.update(error="source_gene_reference_unresolved", bed_path=bed_path, search_status="unresolved")
        return [], summary
    rows = _parse_encode_bed_rows(bed_path, rbp, gene_span, max_peaks)
    summary["search_status"] = "completed"
    summary["bed_path"] = bed_path
    summary["peak_count"] = len(rows)
    summary["filtered_to_gene"] = bool(gene_span)
    if gene_span:
        summary["gene_span"] = {
            "chrom": gene_span.get("chrom"),
            "start0": gene_span.get("start0"),
            "end": gene_span.get("end"),
        }
    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "cds"}:
        from aso_agents.coordinate_conversion import assembly_name
        from aso_agents.regulatory_feature_scope import restrict_source_rows
        actual_assembly = candidate.get("assembly")
        reference_assembly = get_species_config(species_key).ucsc_build
        if assembly_name(actual_assembly) != assembly_name(reference_assembly):
            summary.update(error="source_feature_assembly_mismatch", source_peak_count=len(rows),
                           source_rows_bed0_half_open=deepcopy(rows), peak_count=0)
            return [], summary
        if target_region == "cds":
            feature_rows = _build_cds_bed_rows(structured_goal)
        elif target_region == "utrs":
            feature_rows = _build_utr_bed_rows(structured_goal, "utr5") + _build_utr_bed_rows(structured_goal, "utr3")
        else:
            feature_rows = _build_utr_bed_rows(structured_goal, target_region)
        _, reference_entry = _select_isoform_for_utr(structured_goal.get("isoform_transcripts") or {}, structured_goal)
        rows, feature_audit = restrict_source_rows(rows, feature_rows, target_region,
            reference_transcript=(reference_entry or {}).get("transcript_id"))
        summary.update(source_peak_count=summary["peak_count"], peak_count=len(rows),
                       feature_scope=feature_audit, filtered_to_reference_feature=True)
        if feature_audit["status"] != "resolved":
            summary["error"] = "source_reference_feature_unresolved"
    if summary.get("error"):
        summary["search_status"] = "unresolved"
    else:
        summary["status"] = "sites_found" if rows else "no_overlapping_sites"
    return rows, summary


def _targetscan_release_url(kind: str, release: Optional[str] = None) -> str:
    release_key = str(release or TARGETSCAN_RELEASE or "vert_80").strip() or "vert_80"
    filename = TARGETSCAN_DEFAULT_FILES.get(kind)
    if not filename:
        raise ValueError(f"unsupported_targetscan_file_kind:{kind}")
    return f"{TARGETSCAN_SOURCE_BASE}/{release_key}/{release_key}_data_download/{filename}"


def _targetscan_cache_dir(run_dir: str) -> Path:
    configured = str(os.environ.get("ASO_TARGETSCAN_CACHE_DIR") or "").strip()
    if configured:
        return Path(configured).expanduser()
    try:
        data_root = Path(get_species_config("human").genome_fasta).expanduser().parent
    except Exception:
        data_root = Path(run_dir or ".").expanduser()
    return data_root / "targetscan"


def _configured_targetscan_path(kind: str) -> Optional[Path]:
    env_keys = {
        "predicted_targets_info": (
            "ASO_TARGETSCAN_PREDICTIONS_INFO",
            "ASO_TARGETSCAN_PREDICTIONS",
            "ASO_TARGETSCAN_PREDICTIONS_PATH",
        ),
        "mir_family_info": (
            "ASO_TARGETSCAN_MIR_FAMILY_INFO",
            "ASO_TARGETSCAN_MIR_FAMILY",
            "ASO_TARGETSCAN_MIR_FAMILY_PATH",
        ),
        "utr_sequences": ("ASO_TARGETSCAN_UTR_SEQUENCES",),
    }.get(kind, ())
    for env_key in env_keys:
        raw = str(os.environ.get(env_key) or "").strip()
        if raw:
            return Path(raw).expanduser()
    return None


def _download_targetscan_file(url: str, output_path: Path) -> None:
    from aso_agents.asset_store import download
    download(url, output_path, kind="zip" if output_path.suffix == ".zip" else None)


def _ensure_targetscan_data_file(kind: str, run_dir: str, release: Optional[str] = None) -> Path:
    configured = _configured_targetscan_path(kind)
    if configured is not None:
        if configured.exists():
            return configured
        raise FileNotFoundError(f"configured_targetscan_file_missing:{configured}")
    release_key = str(release or TARGETSCAN_RELEASE or "vert_80").strip() or "vert_80"
    filename = TARGETSCAN_DEFAULT_FILES.get(kind)
    if not filename:
        raise ValueError(f"unsupported_targetscan_file_kind:{kind}")
    cache_path = _targetscan_cache_dir(run_dir) / release_key / filename
    from aso_agents.asset_store import attest, verify
    url = _targetscan_release_url(kind, release_key)
    if cache_path.exists() and not verify(cache_path):
        try:
            attest(cache_path, source=url, kind="zip" if cache_path.suffix == ".zip" else None)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            pass
    if verify(cache_path):
        return cache_path
    _download_targetscan_file(url, cache_path)
    return cache_path


def _iter_targetscan_tsv_rows(path: Path) -> Any:
    path = Path(path).expanduser()
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/") and not Path(name).name.startswith(".")]
            if not names:
                return
            with archive.open(names[0], "r") as raw_handle:
                text_handle = io.TextIOWrapper(raw_handle, encoding="utf-8", errors="replace")
                reader = csv.DictReader(text_handle, delimiter="\t")
                for row in reader:
                    yield row
        return
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                yield row
        return
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            yield row


def _targetscan_field(row: Dict[str, Any], *names: str) -> str:
    if not isinstance(row, dict):
        return ""
    normalized = {
        str(key).strip().lower().replace(" ", "_"): value
        for key, value in row.items()
    }
    for name in names:
        key = str(name).strip().lower().replace(" ", "_")
        value = normalized.get(key)
        if value not in (None, ""):
            return str(value).strip()
    return ""


@lru_cache(maxsize=16)
def _targetscan_family_alias_index(family_path: str, species_taxon_id: str) -> Tuple[Dict[str, Tuple[str, ...]], Dict[str, Tuple[str, ...]]]:
    alias_to_families: Dict[str, Set[str]] = {}
    family_aliases: Dict[str, Set[str]] = {}
    for row in _iter_targetscan_tsv_rows(Path(family_path)):
        row_taxon = _targetscan_field(row, "Species ID", "species_id", "Gene Tax ID")
        if species_taxon_id and row_taxon and row_taxon != species_taxon_id:
            continue
        family = _targetscan_field(row, "miR family", "miR Family", "miRNA family")
        if not family:
            continue
        aliases = set()
        for field in (
            family,
            _targetscan_field(row, "MiRBase ID", "miRBase ID"),
            _targetscan_field(row, "Seed+m8", "Seed plus m8"),
            _targetscan_field(row, "Mature sequence"),
        ):
            aliases.update(_mirna_alias_variants(field))
        if not aliases:
            aliases.update(_mirna_alias_variants(family))
        family_aliases.setdefault(family, set()).update(aliases)
        for alias in aliases:
            alias_to_families.setdefault(alias, set()).add(family)
    return (
        {key: tuple(sorted(values)) for key, values in alias_to_families.items()},
        {key: tuple(sorted(values)) for key, values in family_aliases.items()},
    )


def _targetscan_resolve_families(
    mirnas: List[str],
    *,
    family_path: Path,
    species_taxon_id: str,
) -> Tuple[List[str], List[str]]:
    alias_to_families, family_aliases = _targetscan_family_alias_index(str(family_path), species_taxon_id)
    families: Set[str] = set()
    unresolved: List[str] = []
    matches_by_request: List[Set[str]] = []
    family_alias_lookup = {
        alias: family
        for family, aliases in family_aliases.items()
        for alias in aliases
    }
    for mirna in mirnas:
        aliases = _mirna_alias_variants(mirna)
        matched: Set[str] = set()
        for alias in aliases:
            matched.update(alias_to_families.get(alias) or ())
            direct_family = family_alias_lookup.get(alias)
            if direct_family:
                matched.add(direct_family)
        if matched:
            families.update(matched)
            matches_by_request.append(matched)
        else:
            unresolved.append(str(mirna))
    if len(matches_by_request) > 1:
        common = set.intersection(*matches_by_request)
        if common:
            families = common
    return sorted(families), unresolved


def _targetscan_species_taxon_id(mirna_request: Dict[str, Any], structured_goal: Dict[str, Any]) -> Optional[str]:
    requested = str(mirna_request.get("species_taxon_id") or "").strip()
    if requested:
        return requested
    species_key = normalize_species(structured_goal.get("species"))
    return TARGETSCAN_SPECIES_TAXON_IDS.get(species_key)


def _targetscan_gene_matches(row: Dict[str, Any], structured_goal: Dict[str, Any]) -> bool:
    gene_symbol = str(structured_goal.get("gene_symbol") or "").strip().upper()
    gene_id = _strip_ensembl_version(structured_goal.get("gene_id") or "")
    row_symbol = _targetscan_field(row, "Gene Symbol", "gene_symbol").upper()
    row_gene_id = _strip_ensembl_version(_targetscan_field(row, "Gene ID", "gene_id"))
    if gene_symbol and row_symbol == gene_symbol:
        return True
    if gene_id and row_gene_id == gene_id:
        return True
    return False


def _targetscan_requested_transcript_filter(mirna_request: Dict[str, Any], structured_goal: Dict[str, Any]) -> Optional[str]:
    requested = str(
        mirna_request.get("transcript_id")
        or structured_goal.get("transcript_id")
        or ""
    ).strip()
    if not requested:
        lock = structured_goal.get("transcript_lock") if isinstance(structured_goal.get("transcript_lock"), dict) else {}
        requested = str(lock.get("value") or "").strip()
    if re.match(r"^ENST\d+(?:\.\d+)?$", requested, flags=re.IGNORECASE):
        return _strip_ensembl_version(requested)
    return None


def _targetscan_transcript_entry(transcript_id: str) -> Optional[Dict[str, Any]]:
    stable_id = _strip_ensembl_version(transcript_id)
    if not stable_id:
        return None
    try:
        structure = _fetch_transcript_structure(stable_id)
    except Exception:
        return None
    strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
    return {
        "transcript_id": stable_id,
        "metadata": {
            "id": stable_id,
            **_transcript_reference_identity(structure),
            "seq_region_name": structure.get("seq_region_name"),
            "strand": structure.get("strand"),
            "source": "targetscan_transcript_structure",
        },
        "sites": _extract_splice_sites(structure),
        "exons_tx": structure.get("exons_tx") or [],
        "chrom": structure.get("seq_region_name"),
        "strand": strand_char,
    }


def _utr3_cdna_start_for_transcript(transcript_entry: Dict[str, Any]) -> Optional[int]:
    if not isinstance(transcript_entry, dict):
        return None
    coding_positions: List[int] = []
    for exon in _ensure_cdna_positions(transcript_entry.get("exons_tx") or []):
        for key in ("coding_start", "coding_end"):
            value = _coerce_positive_int(exon.get(key))
            if value is not None:
                coding_positions.append(value)
    if not coding_positions:
        return None
    return max(coding_positions) + 1


def _materialize_mirna_binding_rows(
    mirna_request: Dict[str, Any],
    structured_goal: Dict[str, Any],
    run_dir: str,
) -> Tuple[List[List[Any]], List[List[Any]], Dict[str, Any]]:
    request = _normalize_mirna_binding_request(mirna_request, structured_goal)
    if not request:
        return [], [], {"error": "mirna_binding_request_missing"}
    source = str(request.get("source") or "TargetScan").strip() or "TargetScan"
    source_norm = source.lower().replace(" ", "").replace("_", "")
    # Source is a human-facing descriptor. Normalize the named database while
    # retaining the exact supplied text; unrelated databases remain unsupported.
    if re.fullmatch(r"targetscan(?:human|mouse)?(?:[\s_-]+(?:mirna|predictions?|database|sites?|binding|data))*", source, re.I):
        source_norm = "targetscan"
    mirnas = [str(item).strip() for item in request.get("mirnas") or [] if str(item).strip()]
    release = str(request.get("release") or TARGETSCAN_RELEASE or "vert_80").strip() or "vert_80"
    summary: Dict[str, Any] = {
        "source": source,
        "release": release,
        "requested_mirnas": mirnas,
        "target_level": request.get("target_level") or "mature_mrna",
        "aso_overlap_requirement": request.get("aso_overlap_requirement") or "any_overlap",
    }
    if source_norm not in {"targetscan", "targetscanhuman", "targetscanmouse"}:
        summary["error"] = f"mirna_source_unsupported:{source}"
        return [], [], summary
    if not mirnas:
        summary["error"] = "mirna_ids_missing"
        return [], [], summary

    species_taxon_id = _targetscan_species_taxon_id(request, structured_goal)
    summary["species_taxon_id"] = species_taxon_id
    if not species_taxon_id:
        summary["error"] = f"targetscan_species_taxon_unresolved:{normalize_species(structured_goal.get('species'))}"
        return [], [], summary

    try:
        family_path = _ensure_targetscan_data_file("mir_family_info", run_dir, release)
        predicted_path = _ensure_targetscan_data_file("predicted_targets_info", run_dir, release)
        utr_path = _ensure_targetscan_data_file("utr_sequences", run_dir, release)
    except Exception as exc:
        summary["error"] = f"targetscan_data_unavailable:{exc}"
        return [], [], summary
    summary["mir_family_path"] = str(family_path)
    summary["predicted_targets_path"] = str(predicted_path)
    summary["utr_sequences_path"] = str(utr_path)
    summary["projection_policy"] = "Require a unique exact match of the published ungapped UTR, or the complete site with up to 50 source bases on each side (at least 50 bases total), in the resolved reference UTR. Preserve the actual anchor and projection; do not transfer offsets by versionless ID. Source prediction scores are not recalculated for the new reference."

    families, unresolved_mirnas = _targetscan_resolve_families(
        mirnas,
        family_path=family_path,
        species_taxon_id=str(species_taxon_id),
    )
    summary["resolved_families"] = families
    if unresolved_mirnas:
        summary["unresolved_mirnas"] = unresolved_mirnas
    if not families:
        summary["error"] = "targetscan_mirna_family_unresolved"
        return [], [], summary

    requested_transcript = _targetscan_requested_transcript_filter(request, structured_goal)
    max_sites = _coerce_positive_int(request.get("max_sites"))
    min_pct = _safe_float(request.get("min_pct"))
    site_types_raw = request.get("site_types")
    site_types = {
        str(item).strip().lower()
        for item in (site_types_raw if isinstance(site_types_raw, list) else [site_types_raw])
        if str(item or "").strip()
    }
    family_set = set(families)
    transcript_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    transcript_sequences: Dict[str, str] = {}
    projection_failure_records = []
    cdna_rows: List[List[Any]] = []
    genomic_rows: List[List[Any]] = []
    site_records: List[Dict[str, Any]] = []
    matched_families: Set[str] = set()
    projection_failures = 0
    scanned_rows = 0

    for row in _iter_targetscan_tsv_rows(predicted_path):
        scanned_rows += 1
        row_taxon = _targetscan_field(row, "Species ID", "species_id", "Gene Tax ID")
        if row_taxon and row_taxon != str(species_taxon_id):
            continue
        if not _targetscan_gene_matches(row, structured_goal):
            continue
        family = _targetscan_field(row, "miR Family", "miR family", "miRNA family")
        if family not in family_set:
            continue
        transcript_id_raw = _targetscan_field(row, "Transcript ID", "transcript_id")
        transcript_id = _strip_ensembl_version(transcript_id_raw)
        if requested_transcript and transcript_id != requested_transcript:
            continue
        site_type = _targetscan_field(row, "Seed match", "Site type", "site_type") or "site"
        if site_types and site_type.lower() not in site_types:
            continue
        pct = _safe_float(_targetscan_field(row, "PCT", "Aggregate PCT", "Aggregate P_CT"))
        if min_pct is not None and (pct is None or pct < min_pct):
            continue
        utr_start = _coerce_positive_int(_targetscan_field(row, "UTR start", "UTR_start"))
        utr_end = _coerce_positive_int(_targetscan_field(row, "UTR end", "UTR_end"))
        if not transcript_id or utr_start is None or utr_end is None:
            continue
        if transcript_id not in transcript_cache:
            transcript_cache[transcript_id] = _targetscan_transcript_entry(transcript_id)
            if transcript_cache[transcript_id]:
                transcript_sequences.update(_build_isoform_cdna_sequences(
                    {transcript_id:transcript_cache[transcript_id]}, normalize_species(structured_goal.get('species'))))
                expected_length = sum(abs(int(exon['end'])-int(exon['start']))+1
                                      for exon in transcript_cache[transcript_id].get('exons_tx') or [])
                if len(transcript_sequences.get(transcript_id, '')) != expected_length:
                    transcript_sequences.pop(transcript_id, None)
        tx_entry = transcript_cache.get(transcript_id)
        if not tx_entry:
            projection_failures += 1
            continue
        utr3_cdna_start = _utr3_cdna_start_for_transcript(tx_entry)
        if utr3_cdna_start is None:
            projection_failures += 1
            continue
        site_start = min(int(utr_start), int(utr_end))
        site_end = max(int(utr_start), int(utr_end))
        from aso_agents.regulatory_projection import source_utr_record, project_source_utr_site
        source_utr = source_utr_record(utr_path, species_taxon_id, transcript_id_raw)
        projection = project_source_utr_site(source_utr, transcript_sequences.get(transcript_id),
                                             utr3_cdna_start, site_start, site_end)
        if projection['status'] != 'verified':
            projection_failures += 1
            projection_failure_records.append({'source_record':dict(row), 'projection':projection})
            continue
        cdna_start = projection['cdna_start_1based']
        cdna_end = projection['cdna_end_1based']
        label = f"targetscan_{_slug_label(family, 'mirna')}_{_slug_label(site_type, 'site')}"
        score = pct if pct is not None else 0
        strand = str(tx_entry.get("strand") or "+")
        cdna_row = [transcript_id, max(0, cdna_start - 1), int(cdna_end), label, score, strand]
        projected = _map_cdna_bed_rows_to_genomic([cdna_row], tx_entry, transcript_id)
        if not projected:
            projection_failures += 1
            continue
        cdna_rows.append(cdna_row)
        genomic_rows.extend(projected)
        matched_families.add(family)
        site_records.append(
            {
                "family": family,
                "transcript_id": transcript_id_raw or transcript_id,
                "species_taxon_id": row_taxon,
                "utr_start": site_start,
                "utr_end": site_end,
                "site_type": site_type,
                "pct": pct,
                "source_record": dict(row),
                "source_utr": source_utr,
                "reference_identity": tx_entry.get('metadata'),
                "sequence_projection": projection,
                "genomic_segments": deepcopy(projected),
            }
        )
        if max_sites is not None and len(site_records) >= max_sites:
            break

    genomic_rows = _dedupe_region_rows(genomic_rows)
    cdna_rows = _dedupe_region_rows(cdna_rows)
    summary.update(
        {
            "status": "materialized" if genomic_rows else "empty",
            "hit_count": len(site_records),
            "matched_families": sorted(matched_families),
            "projected_genomic_segments": len(genomic_rows),
            "cdna_site_rows": len(cdna_rows),
            "projection_failures": projection_failures,
            "scanned_rows": scanned_rows,
            "site_records": site_records,
            "projection_failure_records": projection_failure_records,
        }
    )
    if requested_transcript:
        summary["transcript_filter"] = requested_transcript
    if not genomic_rows:
        summary["error"] = "targetscan_sites_not_found_or_unprojectable"
    return genomic_rows, cdna_rows, summary


def _constraint_transcript_id_key(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    return text.split(".", 1)[0]


def _select_exon_constraint_isoform(
    constraint: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return None, None
    iso_hint = str(constraint.get("isoform_label") or "").strip()
    if iso_hint and iso_hint in isoform_transcripts:
        return iso_hint, isoform_transcripts[iso_hint]
    transcript_hint = str(
        constraint.get("transcript_id")
        or constraint.get("exon_numbering_transcript_id")
        or ""
    ).strip()
    transcript_key = _constraint_transcript_id_key(transcript_hint)
    if transcript_key:
        for label, entry in isoform_transcripts.items():
            if not isinstance(entry, dict):
                continue
            candidate_ids = {
                _constraint_transcript_id_key(label),
                _constraint_transcript_id_key(entry.get("transcript_id")),
                _constraint_transcript_id_key(entry.get("id")),
                _constraint_transcript_id_key((entry.get("metadata") or {}).get("id") if isinstance(entry.get("metadata"), dict) else None),
            }
            if transcript_key in candidate_ids:
                return label, entry
    if iso_label_primary and iso_label_primary in isoform_transcripts:
        return iso_label_primary, isoform_transcripts[iso_label_primary]
    label = next(iter(isoform_transcripts.keys()), None)
    return (label, isoform_transcripts.get(label)) if label else (None, None)


def _build_exon_constraint_rows(
    *,
    constraint: Dict[str, Any],
    iso_label: str,
    transcript_entry: Dict[str, Any],
) -> Tuple[List[List[Any]], List[List[Any]], Dict[str, Any]]:
    from aso_agents.exon_identity_clarification import execution_exon_identity
    identity = execution_exon_identity(transcript_entry or {}, constraint.get('exon_label'))
    exon_label = (constraint.get('exon_index') or (identity or {}).get('resolved_transcript_ordinal')
                  or _coerce_standard_exon_constraint_label(constraint.get("exon_label")))
    fallback_label = f"exon_{exon_label}" if exon_label else "exon_region"
    label = str(constraint.get("label") or fallback_label).strip()
    if exon_label is None or not isinstance(transcript_entry, dict):
        return [], [], {"status": "empty", "reason": "exon_label_or_transcript_missing"}
    exons_tx = _ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    exon_entry = None
    for exon in exons_tx:
        if not isinstance(exon, dict):
            continue
        try:
            if int(exon.get("index")) == int(exon_label):
                exon_entry = exon
                break
        except Exception:
            continue
    if not isinstance(exon_entry, dict):
        return [], [], {
            "status": "empty",
            "reason": "exon_not_found",
            "exon_label": exon_label,
            "isoform_label": iso_label,
        }
    try:
        cdna_start = int(exon_entry.get("cdna_start"))
        cdna_end = int(exon_entry.get("cdna_end"))
    except Exception:
        return [], [], {
            "status": "empty",
            "reason": "exon_cdna_coordinates_missing",
            "exon_label": exon_label,
            "isoform_label": iso_label,
        }
    if cdna_end < cdna_start:
        cdna_start, cdna_end = cdna_end, cdna_start
    strand = _strand_char(transcript_entry.get("strand") or (transcript_entry.get("metadata") or {}).get("strand"), "+")
    tx_label = str(transcript_entry.get("transcript_id") or transcript_entry.get("id") or iso_label).strip() or str(iso_label)
    cdna_rows = [[tx_label, max(0, cdna_start - 1), cdna_end, label, 0, strand]]

    genomic_rows: List[List[Any]] = []
    try:
        exon_start = int(exon_entry.get("start"))
        exon_end = int(exon_entry.get("end"))
    except Exception:
        exon_start = exon_end = 0
    chrom_raw = (
        transcript_entry.get("chrom")
        or (transcript_entry.get("metadata") or {}).get("seq_region_name")
        or exon_entry.get("seq_region_name")
    )
    chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
    chrom = chrom_norm or chrom_short or chrom_raw
    if chrom and exon_start and exon_end:
        genomic_start = min(exon_start, exon_end)
        genomic_end = max(exon_start, exon_end)
        genomic_rows.append([str(chrom), max(0, genomic_start - 1), genomic_end, label, 0, strand])

    summary = {
        "status": "materialized" if cdna_rows or genomic_rows else "empty",
        "source_type": "exon",
        "exon_label": exon_label,
        "isoform_label": iso_label,
        "transcript_id": tx_label,
        "cdna_rows": len(cdna_rows),
        "genomic_rows": len(genomic_rows),
    }
    return genomic_rows, cdna_rows, summary


def _constraint_reference_isoform_labels(
    constraint: Dict[str, Any],
    *,
    iso_label: str,
    transcript_entry: Dict[str, Any],
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]],
) -> List[str]:
    labels: List[str] = []
    if iso_label:
        labels.append(str(iso_label))
    transcript_keys = {
        _constraint_transcript_id_key(constraint.get("transcript_id")),
        _constraint_transcript_id_key(constraint.get("exon_numbering_transcript_id")),
        _constraint_transcript_id_key(
            (constraint.get("splice_relative_window") or {}).get("reference_transcript_id")
            if isinstance(constraint.get("splice_relative_window"), dict)
            else None
        ),
        _constraint_transcript_id_key(transcript_entry.get("transcript_id") if isinstance(transcript_entry, dict) else None),
        _constraint_transcript_id_key(transcript_entry.get("id") if isinstance(transcript_entry, dict) else None),
    }
    transcript_keys.discard("")
    if isinstance(isoform_transcripts, dict):
        for label, entry in isoform_transcripts.items():
            if not isinstance(entry, dict):
                continue
            candidate_keys = {
                _constraint_transcript_id_key(label),
                _constraint_transcript_id_key(entry.get("transcript_id")),
                _constraint_transcript_id_key(entry.get("id")),
                _constraint_transcript_id_key(
                    (entry.get("metadata") or {}).get("id") if isinstance(entry.get("metadata"), dict) else None
                ),
            }
            candidate_keys.discard("")
            if transcript_keys and transcript_keys & candidate_keys:
                labels.append(str(label))
    return list(dict.fromkeys(label for label in labels if label))


def _splice_relative_reference_direction(
    structured_goal: Optional[Dict[str, Any]],
    reference_labels: List[str],
) -> str:
    if not isinstance(structured_goal, dict) or not reference_labels:
        return ""
    reference_set = {str(label) for label in reference_labels if label}
    reference_tx_keys = {_constraint_transcript_id_key(label) for label in reference_set}
    objectives = structured_goal.get("splice_isoform_objectives")
    if not isinstance(objectives, list):
        objectives = []
    for objective in objectives:
        if not isinstance(objective, dict):
            continue
        objective_labels = {
            str(objective.get("isoform_label") or "").strip(),
            str(objective.get("transcript_id") or "").strip(),
            str(objective.get("target_transcript_id") or "").strip(),
        }
        objective_labels.discard("")
        objective_tx_keys = {_constraint_transcript_id_key(label) for label in objective_labels}
        if not (reference_set & objective_labels or reference_tx_keys & objective_tx_keys):
            continue
        direction = str(objective.get("desired_abundance") or objective.get("desired_delta") or "").strip().lower()
        if direction in {"increase", "decrease"}:
            return direction
    desired_effect = str(structured_goal.get("desired_effect") or "").strip().lower()
    if desired_effect == "inclusion":
        return "increase"
    if desired_effect == "skipping":
        return "decrease"
    return ""


def _find_transcript_exon_entry(exons_tx: List[Dict[str, Any]], exon_label: int) -> Optional[Dict[str, Any]]:
    for exon in exons_tx:
        if not isinstance(exon, dict):
            continue
        try:
            if int(exon.get("index")) == int(exon_label):
                return exon
        except Exception:
            continue
    return None


def _explicit_target_mapped_exon(
    *,
    structured_goal: Dict[str, Any],
    iso_label: str,
    transcript_entry: Dict[str, Any],
    requested_exon_label: int,
) -> Tuple[Optional[int], Dict[str, Any]]:
    targets = structured_goal.get("explicit_splice_targets")
    if not isinstance(targets, list) or not targets:
        return None, {}
    transcript_keys = {
        _constraint_transcript_id_key(iso_label),
        _constraint_transcript_id_key(transcript_entry.get("transcript_id")),
        _constraint_transcript_id_key(transcript_entry.get("id")),
    }
    transcript_keys.discard("")
    exons_tx = _ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    candidate_exons: Dict[int, List[int]] = {}
    for target_index, target in enumerate(targets):
        if not isinstance(target, dict):
            continue
        target_requested_exon = _coerce_standard_exon_constraint_label(
            target.get("requested_exon_label")
        )
        if (
            target_requested_exon is None
            or int(target_requested_exon) != int(requested_exon_label)
        ):
            continue
        target_transcript_keys = {
            _constraint_transcript_id_key(target.get("transcript_id")),
            _constraint_transcript_id_key(target.get("base_isoform_label")),
        }
        target_transcript_keys.discard("")
        if target_transcript_keys and not transcript_keys.intersection(
            target_transcript_keys
        ):
            continue
        try:
            target_start = min(int(target.get("start")), int(target.get("end")))
            target_end = max(int(target.get("start")), int(target.get("end")))
        except (TypeError, ValueError):
            continue
        for exon in exons_tx:
            if not isinstance(exon, dict):
                continue
            try:
                exon_index = int(exon.get("index"))
                exon_start = min(int(exon.get("start")), int(exon.get("end")))
                exon_end = max(int(exon.get("start")), int(exon.get("end")))
            except (TypeError, ValueError):
                continue
            if max(target_start, exon_start) > min(target_end, exon_end):
                continue
            candidate_exons.setdefault(exon_index, []).append(target_index)
    if len(candidate_exons) != 1:
        return None, {}
    exon_index, target_indexes = next(iter(candidate_exons.items()))
    return exon_index, {
        "source": "explicit_splice_target_mapping",
        "requested_exon_label": int(requested_exon_label),
        "resolved_exon_label": int(exon_index),
        "explicit_target_indexes": sorted(set(target_indexes)),
    }


def _resolve_splice_relative_effective_exon(
    *,
    constraint: Dict[str, Any],
    structured_goal: Optional[Dict[str, Any]],
    iso_label: str,
    transcript_entry: Dict[str, Any],
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]],
    requested_exon_label: int,
    requested_site: str,
) -> Tuple[int, Dict[str, Any]]:
    from aso_agents.exon_identity_clarification import execution_exon_identity
    identity = execution_exon_identity(transcript_entry, requested_exon_label)
    explicit_index = constraint.get('exon_index') or (constraint.get('splice_relative_window') or {}).get('exon_index')
    if type(explicit_index) is int and explicit_index > 0:
        return explicit_index, {'source': 'explicit_transcript_ordinal', 'requested_exon_label': requested_exon_label,
                                'resolved_exon_label': explicit_index}
    if identity:
        return identity['resolved_transcript_ordinal'], {'source': identity['status'],
            'requested_exon_label': requested_exon_label,
            'resolved_exon_label': identity['resolved_transcript_ordinal']}
    from aso_agents.curated_exon_nomenclature import VERIFIED_NOMENCLATURE_STATUSES
    metadata: Dict[str, Any] = {
        "source": "transcript_exon_index",
        "requested_exon_label": int(requested_exon_label),
    }
    if isinstance(structured_goal, dict):
        explicitly_mapped_exon, explicit_metadata = _explicit_target_mapped_exon(
            structured_goal=structured_goal,
            iso_label=iso_label,
            transcript_entry=transcript_entry,
            requested_exon_label=int(requested_exon_label),
        )
        if explicitly_mapped_exon is not None:
            return int(explicitly_mapped_exon), explicit_metadata

    nomenclature_resolution = _cached_authoritative_exon_nomenclature_mapping(
        transcript_entry,
        int(requested_exon_label),
    )
    if nomenclature_resolution.get("status") in VERIFIED_NOMENCLATURE_STATUSES:
        resolved_ordinal = nomenclature_resolution.get(
            "resolved_transcript_ordinal"
        )
        if isinstance(resolved_ordinal, int) and not isinstance(
            resolved_ordinal, bool
        ):
            mapping_metadata = {
                "source": "authoritative_exon_nomenclature_mapping",
                "requested_exon_label": int(requested_exon_label),
                "resolved_exon_label": int(resolved_ordinal),
                "authoritative_relation_mapping": True,
            }
            for field in (
                "refseq_accession",
                "evidence_quote",
                "evidence_refs",
                "xref_sha256",
                "source_sha256",
                "ordered_biological_labels",
                "reason",
                "checker_reason",
            ):
                if nomenclature_resolution.get(field) is not None:
                    mapping_metadata[field] = deepcopy(
                        nomenclature_resolution.get(field)
                    )
            return int(resolved_ordinal), mapping_metadata

    if not isinstance(structured_goal, dict):
        return int(requested_exon_label), metadata

    splice_plan = structured_goal.get("splice_site_plan")
    if not isinstance(splice_plan, list) or not splice_plan:
        return int(requested_exon_label), metadata

    reference_labels = _constraint_reference_isoform_labels(
        constraint,
        iso_label=iso_label,
        transcript_entry=transcript_entry,
        isoform_transcripts=isoform_transcripts,
    )
    target_direction = _splice_relative_reference_direction(structured_goal, reference_labels)
    if target_direction not in {"increase", "decrease"}:
        return int(requested_exon_label), metadata

    candidates: List[Tuple[Tuple[int, int, int, int, str], Dict[str, Any], int]] = []
    for entry in splice_plan:
        if not isinstance(entry, dict):
            continue
        exon_indices = entry.get("exon_indices")
        if not isinstance(exon_indices, dict):
            continue
        ref_exon_idx = None
        matched_ref = ""
        for ref_label in reference_labels:
            if ref_label not in exon_indices:
                continue
            try:
                ref_exon_idx = int(exon_indices.get(ref_label))
            except Exception:
                ref_exon_idx = None
            if ref_exon_idx is not None:
                matched_ref = ref_label
                break
        if ref_exon_idx is None:
            continue

        delta_per_isoform = entry.get("delta_per_isoform")
        ref_direction = ""
        if isinstance(delta_per_isoform, dict):
            for ref_label in reference_labels:
                direction = str(delta_per_isoform.get(ref_label) or "").strip().lower()
                if direction in {"increase", "decrease"}:
                    ref_direction = direction
                    break
        if not ref_direction:
            ref_direction = str(entry.get("delta_direction") or "").strip().lower()
        if ref_direction != target_direction:
            continue

        uniqueness = str(entry.get("uniqueness") or "").strip().lower()
        non_shared = uniqueness == "unique" or entry.get("covers_all_isoforms") is False
        if not non_shared:
            continue

        site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
        try:
            position = int(entry.get("position"))
        except Exception:
            position = 0
        score = (
            0 if site_kind == requested_site else 1,
            0 if ref_exon_idx != int(requested_exon_label) else 1,
            position,
            ref_exon_idx,
            str(site_kind),
        )
        candidate = dict(entry)
        candidate["_matched_reference_label"] = matched_ref
        candidates.append((score, candidate, ref_exon_idx))

    if not candidates:
        return int(requested_exon_label), metadata

    candidates.sort(key=lambda item: item[0])
    _score, entry, resolved_exon_label = candidates[0]
    metadata.update(
        {
            "source": "splice_site_plan_route_signal",
            "resolved_exon_label": int(resolved_exon_label),
            "anchor_site_label": _canonical_site_label(entry),
            "anchor_site": entry.get("site") or entry.get("site_kind"),
            "anchor_position": entry.get("position"),
            "anchor_delta_direction": entry.get("delta_direction"),
            "matched_reference_label": entry.get("_matched_reference_label"),
            "target_direction": target_direction,
        }
    )
    return int(resolved_exon_label), metadata


def _build_splice_relative_window_rows(
    *,
    constraint: Dict[str, Any],
    iso_label: str,
    transcript_entry: Dict[str, Any],
    structured_goal: Optional[Dict[str, Any]] = None,
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    window = constraint.get("splice_relative_window") if isinstance(constraint.get("splice_relative_window"), dict) else {}
    exon_label = _coerce_standard_exon_constraint_label(
        window.get("exon_label")
        if window.get("exon_label") is not None
        else constraint.get("exon_label", window.get('exon_index', constraint.get('exon_index')))
    )
    site = _normalize_splice_anchor_site(window.get("anchor_site") or window.get("splice_site") or constraint.get("anchor_site"))
    rel_start = _coerce_relative_offset(window.get("relative_start_nt"))
    rel_end = _coerce_relative_offset(window.get("relative_end_nt"))
    fallback_label = f"{site or 'splice'}_relative_window_exon_{exon_label}" if exon_label else "splice_relative_window"
    label = str(constraint.get("label") or window.get("feature_name") or fallback_label).strip()
    if exon_label is None or site not in {"acceptor", "donor"} or rel_start is None or rel_end is None:
        return [], {
            "status": "empty",
            "source_type": "splice_relative_window",
            "reason": "relative_window_fields_missing",
            "exon_label": exon_label,
            "anchor_site": site,
        }
    if not isinstance(transcript_entry, dict):
        return [], {
            "status": "empty",
            "source_type": "splice_relative_window",
            "reason": "transcript_missing",
            "exon_label": exon_label,
            "anchor_site": site,
        }
    exons_tx = _ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    effective_exon_label, anchor_resolution = _resolve_splice_relative_effective_exon(
        constraint=constraint,
        structured_goal=structured_goal,
        iso_label=iso_label,
        transcript_entry=transcript_entry,
        isoform_transcripts=isoform_transcripts,
        requested_exon_label=int(exon_label),
        requested_site=site,
    )
    exon_entry = _find_transcript_exon_entry(exons_tx, effective_exon_label)
    if not isinstance(exon_entry, dict):
        return [], {
            "status": "empty",
            "source_type": "splice_relative_window",
            "reason": "exon_not_found",
            "exon_label": exon_label,
            "resolved_exon_label": effective_exon_label,
            "anchor_resolution": anchor_resolution,
            "anchor_site": site,
            "isoform_label": iso_label,
        }
    try:
        exon_start = int(exon_entry.get("start"))
        exon_end = int(exon_entry.get("end"))
    except Exception:
        return [], {
            "status": "empty",
            "source_type": "splice_relative_window",
            "reason": "exon_genomic_coordinates_missing",
            "exon_label": exon_label,
            "resolved_exon_label": effective_exon_label,
            "anchor_resolution": anchor_resolution,
            "anchor_site": site,
            "isoform_label": iso_label,
        }
    start_bp = min(exon_start, exon_end)
    end_bp = max(exon_start, exon_end)
    strand = _strand_char(transcript_entry.get("strand") or (transcript_entry.get("metadata") or {}).get("strand"), "+")
    if strand == "-":
        anchor_pos = end_bp if site == "acceptor" else start_bp
        genomic_a = anchor_pos - int(rel_end)
        genomic_b = anchor_pos - int(rel_start)
    else:
        anchor_pos = start_bp if site == "acceptor" else end_bp
        genomic_a = anchor_pos + int(rel_start)
        genomic_b = anchor_pos + int(rel_end)
    span_start = max(1, min(genomic_a, genomic_b))
    span_end = max(genomic_a, genomic_b)
    if span_end < span_start:
        span_end = span_start
    chrom_raw = (
        transcript_entry.get("chrom")
        or (transcript_entry.get("metadata") or {}).get("seq_region_name")
        or exon_entry.get("seq_region_name")
    )
    chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
    chrom = chrom_norm or chrom_short or chrom_raw
    if not chrom:
        return [], {
            "status": "empty",
            "source_type": "splice_relative_window",
            "reason": "chromosome_missing",
            "exon_label": exon_label,
            "anchor_site": site,
            "isoform_label": iso_label,
        }
    rows = [[str(chrom), max(0, int(span_start) - 1), int(span_end), label, 0, strand]]
    summary = {
        "status": "materialized",
        "source_type": "splice_relative_window",
        "exon_label": exon_label,
        "resolved_exon_label": int(effective_exon_label),
        "anchor_site": site,
        "anchor_position": int(anchor_pos),
        "anchor_resolution": anchor_resolution,
        "relative_start_nt": int(rel_start),
        "relative_end_nt": int(rel_end),
        "isoform_label": iso_label,
        "transcript_id": str(transcript_entry.get("transcript_id") or transcript_entry.get("id") or iso_label),
        "genomic_rows": len(rows),
    }
    if bool(anchor_resolution.get("authoritative_relation_mapping")):
        summary["authoritative_relation_mapping"] = True
    if window.get("feature_name"):
        summary["feature_name"] = window.get("feature_name")
    return rows, summary


def _materialize_user_provided_interval_rows(
    constraint: Dict[str, Any], *, default_transcript_id: Optional[str] = None,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    intervals = constraint.get("intervals_bed0_half_open")
    if not isinstance(intervals, list) or not intervals:
        return [], {}
    default_strand = _strand_char(constraint.get("strand"), "+")
    convention = str(constraint.get("coordinate_convention") or "").strip().lower()
    transcript_space = (constraint.get("coordinate_space") == "cdna"
                        or convention.startswith(("mature_transcript_", "cdna_")))
    constraint_reference = str(
        constraint.get("transcript_id") or constraint.get("reference_transcript") or ""
    ).strip()
    rows: List[List[Any]] = []
    for idx, interval in enumerate(intervals, start=1):
        if not isinstance(interval, dict):
            continue
        chrom = str(
            interval.get("chrom") or interval.get("transcript_id")
            or interval.get("reference_transcript") or ""
        ).strip()
        if transcript_space:
            # Intake can retain the interval bounds but omit a redundant
            # transcript reference from each row. Inherit only an explicit,
            # unambiguous reference from the enclosing constraint/program.
            if chrom and constraint_reference and chrom != constraint_reference:
                continue
            chrom = chrom or constraint_reference or str(default_transcript_id or "").strip()
        try:
            start = int(interval.get("start"))
            end = int(interval.get("end"))
        except Exception:
            continue
        if not chrom or end <= start:
            continue
        name = str(
            interval.get("name")
            or interval.get("label")
            or constraint.get("label")
            or constraint.get("constraint_id")
            or f"user_interval_{idx}"
        ).strip()
        try:
            score = int(interval.get("score") if interval.get("score") is not None else constraint.get("score") or 0)
        except Exception:
            score = 0
        strand = _strand_char(interval.get("strand") or default_strand, default_strand)
        rows.append([chrom, start, end, name, score, strand])
    summary = {
        "status": "materialized" if rows else "empty",
        "source": "user_provided_intervals",
        "interval_count": len(intervals),
        "row_count": len(rows),
        "coordinate_space": "genomic",
    }
    return rows, summary


def _materialize_region_constraint_entry(
    *,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    run_dir: str,
    constraint: Dict[str, Any],
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
    iso_label_primary: Optional[str] = None,
) -> Dict[str, Any]:
    materialized = deepcopy(constraint) if isinstance(constraint, dict) else {}
    source_type = str(materialized.get("source_type") or "").strip()
    summary: Dict[str, Any] = {}
    if source_type == "transcript_feature":
        from aso_agents.transcript_features import materialize_feature
        return materialize_feature(materialized, isoform_transcripts or {}, iso_label_primary)

    # An empty explicit interval list is not a genomic interval. Intake may
    # nevertheless emit one alongside two agreeing, typed exon selectors. In
    # that narrow case recover the already requested exon rather than letting
    # the empty interval erase the valid target. Conflicting or absent typed
    # selectors, and any supplied interval rows, retain their usual behavior.
    if (
        source_type == "explicit_rows"
        and materialized.get("rows") in (None, [])
        and materialized.get("intervals_bed0_half_open") in (None, [])
    ):
        program_exons = {
            (_constraint_transcript_id_key(program.get("transcript_id")),
             _coerce_standard_exon_constraint_label(program.get("exon_label")))
            for program in program_rules._iter_design_programs(structured_goal)
            if isinstance(program, dict)
            and str(program.get("target_type") or "").strip() == "exon"
            and _coerce_bool(program.get("focus_exons_only")) is True
        }
        evaluation_exons = {
            (_constraint_transcript_id_key(target.get("transcript_id")),
             _coerce_standard_exon_constraint_label(target.get("exon_label")))
            for target in structured_goal.get("evaluation_targets", [])
            if isinstance(target, dict)
            and str(target.get("target_type") or "").strip() == "exon"
        }
        if len(program_exons) == 1 and program_exons == evaluation_exons:
            transcript_key, exon_label = next(iter(program_exons))
            hint_tx = _constraint_transcript_id_key(
                materialized.get("transcript_id") or materialized.get("exon_numbering_transcript_id")
            )
            hint_exon = _coerce_standard_exon_constraint_label(materialized.get("exon_label"))
            if (transcript_key and exon_label is not None
                    and (not hint_tx or hint_tx == transcript_key)
                    and (hint_exon is None or hint_exon == exon_label)):
                materialized.pop("rows", None)
                materialized.pop("intervals_bed0_half_open", None)
                materialized["source_type"] = "exon"
                materialized["transcript_id"] = next(
                    str(program.get("transcript_id"))
                    for program in program_rules._iter_design_programs(structured_goal)
                    if _constraint_transcript_id_key(program.get("transcript_id")) == transcript_key
                )
                materialized["exon_label"] = exon_label
                materialized["empty_explicit_rows_recovered_from_typed_exon"] = True
                source_type = "exon"

    program_transcripts = {
        str(program.get("transcript_id") or "").strip()
        for program in program_rules._iter_design_programs(structured_goal)
        if isinstance(program, dict) and str(program.get("transcript_id") or "").strip()
    }
    default_transcript_id = next(iter(program_transcripts)) if len(program_transcripts) == 1 else None
    explicit_interval_rows, explicit_interval_summary = _materialize_user_provided_interval_rows(
        materialized, default_transcript_id=default_transcript_id,
    )
    if explicit_interval_rows or explicit_interval_summary:
        convention = str(materialized.get("coordinate_convention") or "").strip().lower()
        from aso_agents.gapmer_selectivity import resolve_catalog_label
        catalog = isoform_transcripts if isinstance(isoform_transcripts, dict) else {}
        from aso_agents.region_projection import bind_transcript_interval_reference
        explicit_interval_rows, reference_binding = bind_transcript_interval_reference(
            explicit_interval_rows, materialized, catalog, default_transcript_id)
        reference_labels = [resolve_catalog_label(row[0], catalog, catalog)
                            for row in explicit_interval_rows]
        reference_bound = bool(reference_labels) and all(
            label and str(row[0]).casefold() in {
                str(value).casefold() for value in (
                    catalog[label].get('transcript_id'), catalog[label].get('id'),
                    catalog[label].get('versioned_id'),
                    (catalog[label].get('metadata') or {}).get('versioned_id')) if value}
            for row, label in zip(explicit_interval_rows, reference_labels))
        if (materialized.get("coordinate_space") == "cdna"
                or convention.startswith(("mature_transcript_", "cdna_")) or reference_bound):
            # Interval dictionaries carry BED0 bounds even when their reference is
            # a mature transcript. Keep that coordinate space; chromosome-span
            # checks and assembly liftover apply only to genomic intervals.
            valid_rows = []
            rejected = []
            for row in explicit_interval_rows:
                reference = str(row[0])
                matched = resolve_catalog_label(reference, catalog, catalog)
                matches = [catalog[matched]] if matched else []
                cdna_length = sum(int(exon['end']) - int(exon['start']) + 1
                                  for entry in matches for exon in entry.get('exons_tx') or [])
                if len(matches) == 1 and 0 <= int(row[1]) < int(row[2]) <= cdna_length:
                    valid_rows.append(row)
                else:
                    rejected.append({"row": row, "reason": "transcript_identity_or_cdna_bounds_unresolved"})
            materialized["coordinate_space"] = "cdna"
            materialized["materialized_rows"] = valid_rows
            materialized["materialized_cdna_rows"] = deepcopy(valid_rows)
            materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(
                materialized.get("aso_overlap_requirement")
            ) or "any_overlap"
            materialized["materialization_summary"] = {
                **explicit_interval_summary,
                "status": "materialized" if len(valid_rows) == len(explicit_interval_rows) else "partially_materialized" if valid_rows else "unresolved",
                "coordinate_space": "cdna", "validated_reference_rows": len(valid_rows),
                "reference_identity_resolution": reference_labels,
                "transcript_reference_binding": reference_binding,
                "original_declared_coordinate_space": constraint.get("coordinate_space"),
                "rejected_rows": rejected, "row_count": len(valid_rows),
            }
            materialized["row_count"] = len(valid_rows)
            return materialized
        from aso_agents.coordinate_conversion import convert_rows
        explicit_interval_rows, conversion_summary = convert_rows(
            explicit_interval_rows, materialized, structured_goal, run_dir)
        explicit_interval_summary.update(conversion_summary)
        explicit_interval_summary["row_count"] = len(explicit_interval_rows)
        rbp_request = materialized.get("rbp_binding") if isinstance(materialized.get("rbp_binding"), dict) else {}
        mirna_request = materialized.get("mirna_binding") if isinstance(materialized.get("mirna_binding"), dict) else {}
        overlap_requirement = (
            materialized.get("aso_overlap_requirement")
            or rbp_request.get("aso_overlap_requirement")
            or mirna_request.get("aso_overlap_requirement")
        )
        materialized["coordinate_space"] = "genomic"
        materialized["materialized_rows"] = explicit_interval_rows
        materialized["materialized_cdna_rows"] = []
        materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(overlap_requirement) or "any_overlap"
        materialized["materialization_summary"] = explicit_interval_summary
        materialized["row_count"] = len(explicit_interval_rows)
        return materialized

    if source_type == "rbp_binding":
        rbp_request = materialized.get("rbp_binding") if isinstance(materialized.get("rbp_binding"), dict) else {}
        rows, summary = _materialize_rbp_binding_rows(rbp_request, structured_goal, run_dir)
        materialized["coordinate_space"] = "genomic"
        materialized["materialized_rows"] = rows
        materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(
            materialized.get("aso_overlap_requirement") or rbp_request.get("aso_overlap_requirement")
        )
        materialized["materialization_summary"] = summary
        materialized["row_count"] = len(rows)
        return materialized

    if source_type == "mirna_binding":
        mirna_request = materialized.get("mirna_binding") if isinstance(materialized.get("mirna_binding"), dict) else {}
        rows, cdna_rows, summary = _materialize_mirna_binding_rows(mirna_request, structured_goal, run_dir)
        materialized["coordinate_space"] = "genomic"
        materialized["materialized_rows"] = rows
        materialized["materialized_cdna_rows"] = cdna_rows
        materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(
            materialized.get("aso_overlap_requirement") or mirna_request.get("aso_overlap_requirement")
        ) or "any_overlap"
        materialized["materialization_summary"] = summary
        materialized["row_count"] = len(rows)
        return materialized

    if source_type == "exon":
        iso_label, transcript_entry = _select_exon_constraint_isoform(
            materialized,
            isoform_transcripts or {},
            iso_label_primary,
        )
        rows, cdna_rows, summary = _build_exon_constraint_rows(
            constraint=materialized,
            iso_label=str(iso_label or ""),
            transcript_entry=transcript_entry or {},
        )
        materialized["coordinate_space"] = "cdna"
        materialized["materialized_rows"] = rows
        materialized["materialized_cdna_rows"] = cdna_rows
        materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(
            materialized.get("aso_overlap_requirement")
        ) or "any_overlap"
        materialized["materialization_summary"] = summary
        if materialized.get("empty_explicit_rows_recovered_from_typed_exon"):
            materialized["materialization_summary"]["empty_explicit_rows_recovered_from_typed_exon"] = True
        materialized["row_count"] = len(cdna_rows) or len(rows)
        return materialized

    if source_type == "splice_relative_window":
        iso_label, transcript_entry = _select_exon_constraint_isoform(
            materialized,
            isoform_transcripts or {},
            iso_label_primary,
        )
        rows, summary = _build_splice_relative_window_rows(
            constraint=materialized,
            iso_label=str(iso_label or ""),
            transcript_entry=transcript_entry or {},
            structured_goal=structured_goal,
            isoform_transcripts=isoform_transcripts or {},
        )
        materialized["coordinate_space"] = "genomic"
        materialized["materialized_rows"] = rows
        materialized["materialized_cdna_rows"] = []
        materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(
            materialized.get("aso_overlap_requirement")
        ) or "full_containment"
        materialized["materialization_summary"] = summary
        materialized["row_count"] = len(rows)
        return materialized

    if source_type == "motif_tiling":
        motif_request = materialized.get("motif_tiling") if isinstance(materialized.get("motif_tiling"), dict) else {}
        target_level = overlap_rules._normalize_motif_target_level(motif_request.get("target_level"))
        goal_for_motif = deepcopy(structured_goal)
        goal_for_motif["motif_tiling"] = deepcopy(motif_request)
        materialized["materialization_summary"] = {
            "motifs": motif_request.get("motifs") or [],
            "motifs_input": motif_request.get("motifs_input") or motif_request.get("motifs") or [],
            "motif_input_alphabet": motif_request.get("motif_input_alphabet"),
            "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(
                materialized.get("aso_overlap_requirement") or motif_request.get("aso_overlap_requirement")
            ),
            "target_level": target_level,
            "status": "deferred",
        }
        if target_level == "mature_mrna" and isinstance(isoform_transcripts, dict) and isoform_transcripts:
            cdna_rows, cdna_summary = _build_motif_cdna_rows(goal_for_motif, isoform_transcripts, iso_label_primary)
            genomic_rows, _, genomic_summary = _build_mature_motif_projected_rows(goal_for_motif)
            materialized["materialized_cdna_rows"] = cdna_rows
            materialized["materialized_rows"] = genomic_rows
            materialized["coordinate_space"] = "cdna"
            materialized["materialization_summary"] = {
                "motifs": motif_request.get("motifs") or [],
                "motifs_input": motif_request.get("motifs_input") or motif_request.get("motifs") or [],
                "motif_input_alphabet": motif_request.get("motif_input_alphabet"),
                "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(
                    materialized.get("aso_overlap_requirement") or motif_request.get("aso_overlap_requirement")
                ),
                "target_level": target_level,
                "status": "materialized",
                "cdna_summary": cdna_summary,
                "genomic_projection_summary": genomic_summary,
            }
            materialized["row_count"] = len(cdna_rows) or len(genomic_rows)
            if motif_request == structured_goal.get("motif_tiling"):
                if cdna_rows:
                    structured_goal["motif_cdna_rows"] = cdna_rows
                    final_payload["motif_cdna_rows"] = deepcopy(cdna_rows)
                if cdna_summary:
                    structured_goal["motif_tiling_result_cdna"] = cdna_summary
                    final_payload["motif_tiling_result_cdna"] = deepcopy(cdna_summary)
                    structured_goal["motif_tiling_result"] = cdna_summary
                    final_payload["motif_tiling_result"] = deepcopy(cdna_summary)
            return materialized
        return materialized

    if source_type == "explicit_rows":
        rows = _normalize_constraint_rows_payload(
            materialized.get("rows"),
            coordinate_space=str(materialized.get("coordinate_space") or "genomic"),
            coordinate_convention=materialized.get("coordinate_convention"),
        )
        conversion_summary = {}
        if str(materialized.get("coordinate_space") or "genomic") == "genomic":
            from aso_agents.coordinate_conversion import convert_rows
            rows, conversion_summary = convert_rows(rows, materialized, structured_goal, run_dir)
        # Preserve source coordinates and their declared convention. All
        # executable materialized rows use BED0, including mature RNA.
        materialized["materialized_rows"] = rows
        materialized["materialized_coordinate_convention"] = "bed0_half_open"
        materialized["row_count"] = len(rows)
        materialized["materialization_summary"] = {
            "status": "materialized" if rows else "empty",
            "coordinate_space": str(materialized.get("coordinate_space") or "genomic"),
            **conversion_summary,
        }
        return materialized

    materialized["materialization_summary"] = {"status": "unsupported_source_type"}
    return materialized


def _select_constraint_primary_isoform(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Optional[str], Dict[str, Dict[str, Any]]]:
    isoforms = isoform_transcripts if isinstance(isoform_transcripts, dict) else structured_goal.get("isoform_transcripts")
    if not isinstance(isoforms, dict):
        isoforms = {}
    iso_label_primary = None
    if isoforms:
        try:
            _tx_id, iso_label_primary = _select_primary_transcript(
                {"isoform_transcripts": isoforms, "transcript_lock": structured_goal.get("transcript_lock")},
            )
        except Exception:
            iso_label_primary = next(iter(isoforms.keys()), None)
        if not iso_label_primary or iso_label_primary not in isoforms:
            iso_label_primary = next(iter(isoforms.keys()), None)
    return iso_label_primary, isoforms


def _materialize_region_constraints(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    run_dir: str,
) -> Dict[str, Any]:
    if not isinstance(structured_goal, dict):
        return {"constraint_count": 0, "status": "skipped"}
    audit = final_payload.get("request_obligation_audit") if isinstance(final_payload, dict) else None
    if (isinstance(audit, dict) and audit.get("status") == "accepted"
            and _normalize_target_region((audit.get("target_feature") or {}).get("feature")) == "translation_start"
            and isinstance(audit.get("target_window"), dict)
            and _normalize_target_region(structured_goal.get("target_region")) == "translation_start"):
        # Scoped intake or a later planning revision can reintroduce inferred
        # exon/absolute windows after the first quoted-obligation audit. Apply
        # the same provenance rule immediately before physical materialization.
        request_file = Path(run_dir) / "request.txt"
        source_text = request_file.read_text(encoding="utf-8", errors="replace") if request_file.is_file() else ""
        if source_text:
            goal_intake._remove_unattested_absolute_start_windows(structured_goal, source_text)
            goal_intake._remove_unattested_splice_windows_for_start(structured_goal, source_text)
            for field in ("region_constraints", "design_programs"):
                if field in structured_goal:
                    final_payload[field] = deepcopy(structured_goal[field])
                else:
                    final_payload.pop(field, None)
    goal_constraints = _goal_region_constraints(structured_goal)
    programs = program_rules._iter_design_programs(structured_goal)
    program_constraints_present = any(_program_region_constraints(program) for program in programs)
    # A typed target identity needs verification even when there are no
    # additional region predicates (for example a whole-transcript gapmer).
    _ensure_isoform_transcripts_for_target_region(structured_goal, final_payload)
    if not goal_constraints and not program_constraints_present:
        structured_goal.pop("materialized_region_constraints", None)
        final_payload.pop("materialized_region_constraints", None)
        return {"constraint_count": 0, "status": "skipped"}

    iso_label_primary, isoform_transcripts = _select_constraint_primary_isoform(structured_goal)
    materialized: Dict[str, Any] = {
        "version": 1,
        "global": [],
        "by_program": {},
    }

    for constraint in goal_constraints:
        materialized_entry = _materialize_region_constraint_entry(
            structured_goal=structured_goal,
            final_payload=final_payload,
            run_dir=run_dir,
            constraint=constraint,
            isoform_transcripts=isoform_transcripts,
            iso_label_primary=iso_label_primary,
        )
        if str(materialized_entry.get("source_type") or "").strip() == "rbp_binding":
            rbp_rows = materialized_entry.get("materialized_rows")
            rbp_summary = materialized_entry.get("materialization_summary")
            if isinstance(rbp_rows, list) and rbp_rows:
                structured_goal["rbp_bed_rows"] = deepcopy(rbp_rows)
                final_payload["rbp_bed_rows"] = deepcopy(rbp_rows)
            if isinstance(rbp_summary, dict):
                structured_goal["rbp_binding_result"] = deepcopy(rbp_summary)
                final_payload["rbp_binding_result"] = deepcopy(rbp_summary)
        elif str(materialized_entry.get("source_type") or "").strip() == "mirna_binding":
            mirna_rows = materialized_entry.get("materialized_rows")
            mirna_cdna_rows = materialized_entry.get("materialized_cdna_rows")
            mirna_summary = materialized_entry.get("materialization_summary")
            if isinstance(mirna_rows, list) and mirna_rows:
                structured_goal["mirna_bed_rows"] = deepcopy(mirna_rows)
                final_payload["mirna_bed_rows"] = deepcopy(mirna_rows)
            if isinstance(mirna_cdna_rows, list) and mirna_cdna_rows:
                structured_goal["mirna_cdna_rows"] = deepcopy(mirna_cdna_rows)
                final_payload["mirna_cdna_rows"] = deepcopy(mirna_cdna_rows)
            if isinstance(mirna_summary, dict):
                structured_goal["mirna_binding_result"] = deepcopy(mirna_summary)
                final_payload["mirna_binding_result"] = deepcopy(mirna_summary)
        elif str(materialized_entry.get("source_type") or "").strip() == "motif_tiling":
            motif_summary = materialized_entry.get("materialization_summary")
            motif_rows = materialized_entry.get("materialized_rows")
            motif_cdna_rows = materialized_entry.get("materialized_cdna_rows")
            if isinstance(motif_rows, list) and motif_rows:
                structured_goal["motif_bed_rows"] = deepcopy(motif_rows)
                final_payload["motif_bed_rows"] = deepcopy(motif_rows)
            if isinstance(motif_cdna_rows, list) and motif_cdna_rows:
                structured_goal["motif_cdna_rows"] = deepcopy(motif_cdna_rows)
                final_payload["motif_cdna_rows"] = deepcopy(motif_cdna_rows)
            if isinstance(motif_summary, dict):
                structured_goal["motif_tiling_result"] = deepcopy(motif_summary)
                final_payload["motif_tiling_result"] = deepcopy(motif_summary)
        materialized["global"].append(materialized_entry)

    for program in programs:
        program_id = str(program.get("program_id") or "").strip()
        if not program_id:
            continue
        program_constraints = _program_region_constraints(program)
        if not program_constraints:
            continue
        materialized_entries: List[Dict[str, Any]] = []
        goal_for_constraint_program = _design_program_goal_copy(structured_goal, program)
        # The scoped goal copy intentionally omits sibling programs. Keep its
        # own typed program available to constraint materialization: an empty
        # model-emitted explicit interval placeholder can then be reconciled
        # with the same program's independently typed exon target.
        goal_for_constraint_program["design_programs"] = [deepcopy(program)]
        for constraint in program_constraints:
            materialized_entries.append(
                _materialize_region_constraint_entry(
                    structured_goal=goal_for_constraint_program,
                    final_payload=final_payload,
                    run_dir=run_dir,
                    constraint=constraint,
                    isoform_transcripts=isoform_transcripts,
                    iso_label_primary=iso_label_primary,
                )
            )
        if materialized_entries:
            materialized["by_program"][program_id] = materialized_entries

    if structured_goal.get("rbp_bed_rows") and not structured_goal.get("rbp_binding_result"):
        structured_goal["rbp_binding_result"] = {"status": "materialized", "peak_count": len(structured_goal.get("rbp_bed_rows") or [])}
    if structured_goal.get("mirna_bed_rows") and not structured_goal.get("mirna_binding_result"):
        structured_goal["mirna_binding_result"] = {
            "status": "materialized",
            "site_count": len(structured_goal.get("mirna_bed_rows") or []),
        }

    summary = {
        "status": "materialized",
        "constraint_count": len(materialized["global"]) + sum(len(items) for items in materialized["by_program"].values()),
        "global_constraint_count": len(materialized["global"]),
        "program_constraint_counts": {
            program_id: len(items) for program_id, items in materialized["by_program"].items()
        },
    }
    materialized["summary"] = summary
    structured_goal["materialized_region_constraints"] = deepcopy(materialized)
    final_payload["materialized_region_constraints"] = deepcopy(materialized)
    from aso_agents.region_source_exports import export_region_sources
    source_exports = export_region_sources(structured_goal, run_dir)
    structured_goal["region_source_exports"] = source_exports
    final_payload["region_source_exports"] = deepcopy(source_exports)
    return summary


def _constraint_entries_for_scope(
    structured_goal: Dict[str, Any],
    program: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    inherit_global = False
    if isinstance(program, dict):
        inherit_global = _coerce_bool(
            program.get("inherit_global_region_constraints")
            or program.get("include_global_region_constraints")
            or program.get("apply_global_region_constraints")
        ) is True

    def _program_is_splice_site_route_scope(program_value: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(program_value, dict):
            return False
        constraints = _program_region_constraints(program_value)
        if any(
            isinstance(constraint, dict)
            and str(constraint.get("source_type") or "").strip() == "splice_relative_window"
            for constraint in constraints
        ):
            return True
        site_kind = _normalize_design_program_site_kind(
            program_value.get("site_kind") or program_value.get("site")
        )
        target_region = _normalize_target_region(program_value.get("target_region"))
        site_context = str(program_value.get("site_context") or "").strip().lower().replace("-", "_").replace(" ", "_")
        text = program_rules._design_program_text(program_value).lower()
        has_site_signal = site_kind in {"acceptor", "donor", "both"} or any(
            token in text
            for token in ("acceptor", "donor", "splice site", "splice-site", "junction", "route")
        )
        has_splice_signal = (
            target_region == "splice"
            or site_context in {"site_window", "splice_window", "junction_window"}
            or _coerce_bool(program_value.get("run_splice_eval")) is True
            or _coerce_bool(program_value.get("run_splice_router")) is True
            or "splice" in text
        )
        return bool(has_site_signal and has_splice_signal)

    def _is_exon_focus_constraint(constraint: Dict[str, Any]) -> bool:
        return str(constraint.get("source_type") or "").strip() == "exon"

    def _filter_global_entries_for_program(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if inherit_global or not _program_is_splice_site_route_scope(program):
            return entries
        return [
            entry
            for entry in entries
            if not (isinstance(entry, dict) and _is_exon_focus_constraint(entry))
        ]

    materialized = structured_goal.get("materialized_region_constraints")
    if isinstance(materialized, dict):
        global_entries: List[Dict[str, Any]] = []
        if isinstance(materialized.get("global"), list):
            global_entries.extend(deepcopy(materialized.get("global") or []))
        program_entries: List[Dict[str, Any]] = []
        program_id = str(program.get("program_id") or "").strip() if isinstance(program, dict) else ""
        parent_program_id = str(program.get("parent_program_id") or "").strip() if isinstance(program, dict) else ""
        by_program = materialized.get("by_program") if isinstance(materialized.get("by_program"), dict) else {}
        if program_id and isinstance(by_program.get(program_id), list):
            program_entries.extend(deepcopy(by_program.get(program_id) or []))
        elif parent_program_id and isinstance(by_program.get(parent_program_id), list):
            program_entries.extend(deepcopy(by_program.get(parent_program_id) or []))
        if isinstance(program, dict) and program_entries and not inherit_global:
            return program_entries
        if isinstance(program, dict):
            global_entries = _filter_global_entries_for_program(global_entries)
        return global_entries + program_entries

    entries = _goal_region_constraints(structured_goal)
    if isinstance(program, dict):
        program_entries = _program_region_constraints(program)
        if program_entries and not inherit_global:
            return program_entries
        entries = _filter_global_entries_for_program(entries)
        entries.extend(program_entries)
    return entries


def _constraint_rows_in_output_space(
    *,
    structured_goal: Dict[str, Any],
    constraint: Dict[str, Any],
    output_space: str,
    base_rows: List[List[Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> List[List[Any]]:
    source_type = str(constraint.get("source_type") or "").strip()
    output_space_norm = _normalize_region_coordinate_space(output_space) or "genomic"
    if source_type == "transcript_feature":
        from aso_agents.transcript_features import materialize_feature
        resolved = materialize_feature(constraint, isoform_transcripts, iso_label_primary)
        key = "materialized_cdna_rows" if output_space_norm == "cdna" else "materialized_genomic_rows"
        return deepcopy(resolved[key])
    if source_type == "rbp_binding":
        genomic_rows = _normalize_region_rows(constraint.get("materialized_rows"))
        if output_space_norm == "genomic":
            return genomic_rows
        if iso_label_primary and iso_label_primary in isoform_transcripts:
            return _map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
        return []

    if source_type == "mirna_binding":
        genomic_rows = _normalize_region_rows(constraint.get("materialized_rows"))
        if output_space_norm == "genomic":
            return genomic_rows
        if iso_label_primary and iso_label_primary in isoform_transcripts:
            return _map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
        return []

    if source_type == "exon":
        cdna_rows = _normalize_region_rows(constraint.get("materialized_cdna_rows"))
        genomic_rows = _normalize_region_rows(constraint.get("materialized_rows"))
        if not cdna_rows and not genomic_rows and isoform_transcripts:
            iso_label, transcript_entry = _select_exon_constraint_isoform(
                constraint,
                isoform_transcripts,
                iso_label_primary,
            )
            built_genomic_rows, built_cdna_rows, _summary = _build_exon_constraint_rows(
                constraint=constraint,
                iso_label=str(iso_label or ""),
                transcript_entry=transcript_entry or {},
            )
            cdna_rows = _normalize_region_rows(built_cdna_rows)
            genomic_rows = _normalize_region_rows(built_genomic_rows)
        if output_space_norm == "cdna":
            if cdna_rows:
                return cdna_rows
            if iso_label_primary and iso_label_primary in isoform_transcripts:
                return _map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
            return []
        if genomic_rows:
            return genomic_rows
        if iso_label_primary and iso_label_primary in isoform_transcripts:
            return _map_cdna_bed_rows_to_genomic(cdna_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
        return []

    if source_type == "splice_relative_window":
        genomic_rows = _normalize_region_rows(constraint.get("materialized_rows"))
        if output_space_norm == "genomic":
            return genomic_rows
        if iso_label_primary and iso_label_primary in isoform_transcripts:
            return _map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
        return []

    if source_type == "motif_tiling":
        motif_request = constraint.get("motif_tiling") if isinstance(constraint.get("motif_tiling"), dict) else {}
        target_level = overlap_rules._normalize_motif_target_level(motif_request.get("target_level"))
        if target_level == "mature_mrna":
            if output_space_norm == "cdna":
                return _normalize_region_rows(constraint.get("materialized_cdna_rows"))
            return _normalize_region_rows(constraint.get("materialized_rows"))

        if target_level == "pre_mrna":
            goal_for_motif = deepcopy(structured_goal)
            goal_for_motif["motif_tiling"] = deepcopy(motif_request)
            if output_space_norm == "genomic":
                motif_rows, _summary = _build_motif_bed_rows(goal_for_motif, base_rows)
                return _normalize_region_rows(motif_rows)
            if output_space_norm == "cdna" and iso_label_primary and iso_label_primary in isoform_transcripts:
                genomic_base = _map_cdna_bed_rows_to_genomic(base_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
                motif_rows, _summary = _build_motif_bed_rows(goal_for_motif, genomic_base)
                return _map_genomic_bed_rows_to_cdna(motif_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
        return []

    if source_type == "explicit_rows":
        source_space = _normalize_region_coordinate_space(constraint.get("coordinate_space")) or "genomic"
        rows = _normalize_region_rows(constraint.get("materialized_rows") if "materialized_rows" in constraint else constraint.get("rows"))
        if source_space == output_space_norm:
            return rows
        if source_space == "genomic" and output_space_norm == "cdna":
            if iso_label_primary and iso_label_primary in isoform_transcripts:
                return _map_genomic_bed_rows_to_cdna(rows, isoform_transcripts[iso_label_primary], iso_label_primary)
            return []
        if source_space == "cdna" and output_space_norm == "genomic":
            from aso_agents.region_projection import genomic_sources
            sources = genomic_sources(
                {"isoform_transcripts": isoform_transcripts},
                {**constraint, "materialized_rows": rows})
            return [row for source in sources for row in source["genomic_rows"]]
    return []


def _constraint_scope_overlap_requirement(constraint_entries: List[Dict[str, Any]]) -> Optional[str]:
    requirements: Set[str] = set()
    for constraint in constraint_entries:
        if not isinstance(constraint, dict):
            continue
        overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            constraint.get("aso_overlap_requirement")
        )
        if overlap_requirement:
            requirements.add(overlap_requirement)
    if not requirements:
        return None
    if len(requirements) > 1:
        return "mixed"
    return next(iter(requirements))


def _iter_target_feature_constraints(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    materialized = structured_goal.get("materialized_region_constraints")
    if isinstance(materialized, dict):
        global_entries = materialized.get("global")
        if isinstance(global_entries, list):
            entries.extend(entry for entry in global_entries if isinstance(entry, dict))
        by_program = materialized.get("by_program")
        if isinstance(by_program, dict):
            for value in by_program.values():
                if isinstance(value, list):
                    entries.extend(entry for entry in value if isinstance(entry, dict))

    if not entries:
        rbp_rows = structured_goal.get("rbp_bed_rows")
        if isinstance(rbp_rows, list) and rbp_rows:
            entries.append(
                {
                    "source_type": "rbp_binding",
                    "materialized_rows": deepcopy(rbp_rows),
                    "rbp_binding": deepcopy(structured_goal.get("rbp_binding"))
                    if isinstance(structured_goal.get("rbp_binding"), dict)
                    else {},
                    "materialization_summary": deepcopy(structured_goal.get("rbp_binding_result"))
                    if isinstance(structured_goal.get("rbp_binding_result"), dict)
                    else {},
                }
            )
        motif_rows = structured_goal.get("motif_bed_rows")
        if isinstance(motif_rows, list) and motif_rows:
            entries.append(
                {
                    "source_type": "motif_tiling",
                    "materialized_rows": deepcopy(motif_rows),
                    "materialized_cdna_rows": deepcopy(structured_goal.get("motif_cdna_rows"))
                    if isinstance(structured_goal.get("motif_cdna_rows"), list)
                    else [],
                    "motif_tiling": deepcopy(structured_goal.get("motif_tiling"))
                    if isinstance(structured_goal.get("motif_tiling"), dict)
                    else {},
                    "materialization_summary": deepcopy(structured_goal.get("motif_tiling_result"))
                    if isinstance(structured_goal.get("motif_tiling_result"), dict)
                    else {},
                }
            )
        mirna_rows = structured_goal.get("mirna_bed_rows")
        if isinstance(mirna_rows, list) and mirna_rows:
            entries.append(
                {
                    "source_type": "mirna_binding",
                    "materialized_rows": deepcopy(mirna_rows),
                    "materialized_cdna_rows": deepcopy(structured_goal.get("mirna_cdna_rows"))
                    if isinstance(structured_goal.get("mirna_cdna_rows"), list)
                    else [],
                    "mirna_binding": deepcopy(structured_goal.get("mirna_binding"))
                    if isinstance(structured_goal.get("mirna_binding"), dict)
                    else {},
                    "materialization_summary": deepcopy(structured_goal.get("mirna_binding_result"))
                    if isinstance(structured_goal.get("mirna_binding_result"), dict)
                    else {},
                }
            )

    feature_entries: List[Dict[str, Any]] = []
    for entry in entries:
        source_type = str(entry.get("source_type") or "").strip()
        if source_type in {"rbp_binding", "motif_tiling", "mirna_binding", "exon", "explicit_rows", "splice_relative_window", "transcript_feature"}:
            feature_entries.append(entry)
    return feature_entries


def _normalize_overlap_chromosome(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    chrom_short, chrom_pref = _normalize_chromosome_label(text)
    return str(chrom_pref or chrom_short or text)


def _merge_overlap_intervals(
    intervals: List[Tuple[str, int, int]], *, coordinate_space: str = "genomic",
) -> List[Tuple[str, int, int]]:
    grouped: Dict[str, List[Tuple[int, int]]] = {}
    for chrom_raw, start_raw, end_raw in intervals:
        chrom = str(chrom_raw or "").strip() if coordinate_space == "cdna" else _normalize_overlap_chromosome(chrom_raw)
        if not chrom:
            continue
        try:
            start0 = int(start_raw)
            end0 = int(end_raw)
        except Exception:
            continue
        if end0 <= start0:
            continue
        grouped.setdefault(chrom, []).append((start0, end0))

    merged: List[Tuple[str, int, int]] = []
    for chrom, spans in grouped.items():
        spans.sort(key=lambda item: (item[0], item[1]))
        current_start, current_end = spans[0]
        for start0, end0 in spans[1:]:
            if start0 <= current_end:
                current_end = max(current_end, end0)
                continue
            merged.append((chrom, current_start, current_end))
            current_start, current_end = start0, end0
        merged.append((chrom, current_start, current_end))
    merged.sort(key=lambda item: (item[0], item[1], item[2]))
    return merged


def _overlap_interval_total_bp(intervals: List[Tuple[str, int, int]]) -> int:
    total = 0
    for _chrom, start0, end0 in intervals:
        if end0 > start0:
            total += end0 - start0
    return total


def _overlap_interval_bp(
    left_intervals: List[Tuple[str, int, int]],
    right_intervals: List[Tuple[str, int, int]],
) -> int:
    left_by_chrom: Dict[str, List[Tuple[int, int]]] = {}
    right_by_chrom: Dict[str, List[Tuple[int, int]]] = {}
    for chrom, start0, end0 in left_intervals:
        left_by_chrom.setdefault(chrom, []).append((start0, end0))
    for chrom, start0, end0 in right_intervals:
        right_by_chrom.setdefault(chrom, []).append((start0, end0))

    overlap_bp = 0
    for chrom in set(left_by_chrom.keys()) & set(right_by_chrom.keys()):
        left_spans = sorted(left_by_chrom.get(chrom) or [])
        right_spans = sorted(right_by_chrom.get(chrom) or [])
        left_idx = 0
        right_idx = 0
        while left_idx < len(left_spans) and right_idx < len(right_spans):
            left_start, left_end = left_spans[left_idx]
            right_start, right_end = right_spans[right_idx]
            overlap_start = max(left_start, right_start)
            overlap_end = min(left_end, right_end)
            if overlap_end > overlap_start:
                overlap_bp += overlap_end - overlap_start
            if left_end <= right_end:
                left_idx += 1
            else:
                right_idx += 1
    return overlap_bp


def _constraint_feature_name(constraint: Dict[str, Any], row_label: Any) -> str:
    source_type = str(constraint.get("source_type") or "").strip()
    label = str(constraint.get("label") or "").strip()
    row_text = str(row_label or "").strip()
    if source_type == "rbp_binding":
        request = constraint.get("rbp_binding") if isinstance(constraint.get("rbp_binding"), dict) else {}
        summary = (
            constraint.get("materialization_summary")
            if isinstance(constraint.get("materialization_summary"), dict)
            else {}
        )
        rbp_name = str(request.get("rbp") or summary.get("rbp") or "").strip()
        if row_text and rbp_name and row_text.lower().startswith(f"rbp_{rbp_name.lower()}_"):
            row_text = ""
        if rbp_name and row_text and row_text.lower() != rbp_name.lower():
            return f"{rbp_name}:{row_text}"
        return rbp_name or label or row_text or "rbp_binding"

    if source_type == "motif_tiling":
        request = constraint.get("motif_tiling") if isinstance(constraint.get("motif_tiling"), dict) else {}
        motifs = request.get("motifs_input") or request.get("motifs") or []
        if row_text.lower().startswith("motif_"):
            motif_label = row_text[len("motif_") :].strip()
            if motif_label:
                return motif_label
        if len(motifs) == 1:
            motif_text = str(motifs[0] or "").strip()
            if motif_text:
                return motif_text
        if row_text:
            return row_text
        if motifs:
            motif_text = ";".join(str(item).strip() for item in motifs if str(item).strip())
            if motif_text:
                return motif_text
        return label or "motif"

    if source_type == "mirna_binding":
        request = constraint.get("mirna_binding") if isinstance(constraint.get("mirna_binding"), dict) else {}
        summary = (
            constraint.get("materialization_summary")
            if isinstance(constraint.get("materialization_summary"), dict)
            else {}
        )
        mirnas = request.get("mirnas") if isinstance(request.get("mirnas"), list) else []
        families = summary.get("resolved_families") if isinstance(summary.get("resolved_families"), list) else []
        if row_text.lower().startswith("targetscan_"):
            row_text = row_text[len("targetscan_") :].strip()
        if len(families) == 1:
            return str(families[0])
        if len(mirnas) == 1:
            return str(mirnas[0])
        if row_text:
            return row_text
        if families:
            return ";".join(str(item).strip() for item in families if str(item).strip())
        if mirnas:
            return ";".join(str(item).strip() for item in mirnas if str(item).strip())
        return label or "miRNA_binding"

    if source_type == "exon":
        exon_label = constraint.get("exon_label")
        if row_text:
            return row_text
        if exon_label not in (None, "", [], {}):
            return f"exon_{exon_label}"
        return label or "exon_region"

    if source_type == "splice_relative_window":
        request = constraint.get("splice_relative_window") if isinstance(constraint.get("splice_relative_window"), dict) else {}
        feature_name = str(request.get("feature_name") or "").strip()
        if row_text:
            return row_text
        if feature_name:
            return feature_name
        site = _normalize_splice_anchor_site(request.get("anchor_site"))
        exon_label = request.get("exon_label") or constraint.get("exon_label")
        if site and exon_label not in (None, "", [], {}):
            return f"{site}_exon_{exon_label}_relative_window"
        return label or "splice_relative_window"

    if source_type == "explicit_rows":
        return row_text or label or "target_interval"

    return label or row_text or source_type or "target_feature"


def _target_feature_interval_index(
    structured_goal: Dict[str, Any],
    *,
    output_space: str = "genomic",
) -> Dict[str, List[Tuple[str, int, int]]]:
    output_space_norm = _normalize_region_coordinate_space(output_space) or "genomic"
    features: Dict[str, List[Tuple[str, int, int]]] = {}
    for constraint in _iter_target_feature_constraints(structured_goal):
        source_type = str(constraint.get("source_type") or "").strip()
        if source_type not in {"rbp_binding", "motif_tiling", "mirna_binding", "exon", "explicit_rows", "splice_relative_window", "transcript_feature"}:
            continue
        if output_space_norm == "cdna":
            if source_type == "motif_tiling":
                rows = _normalize_region_rows(
                    constraint.get("materialized_cdna_rows") or constraint.get("materialized_rows")
                )
            elif source_type == "mirna_binding":
                rows = _normalize_region_rows(constraint.get("materialized_cdna_rows"))
            elif source_type in {"exon", "transcript_feature"}:
                rows = _normalize_region_rows(constraint.get("materialized_cdna_rows"))
            elif source_type == "splice_relative_window":
                rows = _normalize_region_rows(constraint.get("materialized_cdna_rows"))
            elif source_type == "explicit_rows":
                source_space = _normalize_region_coordinate_space(constraint.get("coordinate_space")) or "genomic"
                rows = (
                    _normalize_region_rows(constraint.get("materialized_rows") if "materialized_rows" in constraint else constraint.get("rows"))
                    if source_space == "cdna"
                    else _normalize_region_rows(constraint.get("materialized_cdna_rows"))
                )
            else:
                rows = []
        else:
            if source_type == "transcript_feature":
                rows = _normalize_region_rows(constraint.get("materialized_genomic_rows"))
            elif source_type == "explicit_rows":
                source_space = _normalize_region_coordinate_space(constraint.get("coordinate_space")) or "genomic"
                rows = (
                    _normalize_region_rows(constraint.get("materialized_rows") if "materialized_rows" in constraint else constraint.get("rows"))
                    if source_space == "genomic"
                    else []
                )
            elif source_type == "splice_relative_window":
                rows = _normalize_region_rows(constraint.get("materialized_rows"))
            else:
                rows = _normalize_region_rows(constraint.get("materialized_rows"))
        if not rows:
            continue
        for row in rows:
            if not isinstance(row, list) or len(row) < 3:
                continue
            try:
                start0 = int(row[1])
                end0 = int(row[2])
            except Exception:
                continue
            if end0 <= start0:
                continue
            chrom = str(row[0] or "").strip() if output_space_norm == "cdna" else _normalize_overlap_chromosome(row[0])
            if not chrom:
                continue
            feature_name = _constraint_feature_name(constraint, row[3] if len(row) > 3 else None)
            features.setdefault(feature_name, []).append((chrom, start0, end0))
    return {
        feature_name: _merge_overlap_intervals(intervals, coordinate_space=output_space_norm)
        for feature_name, intervals in features.items()
        if intervals
    }


def _tile_row_overlap_intervals(
    row: Dict[str, Any],
    *,
    output_space: str = "genomic",
) -> List[Tuple[str, int, int]]:
    intervals: List[Tuple[str, int, int]] = []
    seen: Set[Tuple[str, int, int]] = set()
    output_space_norm = _normalize_region_coordinate_space(output_space) or "genomic"

    def _append_interval(chrom_value: Any, start_value: Any, end_value: Any, *, one_based: bool = True) -> None:
        chrom = str(chrom_value or "").strip() if output_space_norm == "cdna" else _normalize_overlap_chromosome(chrom_value)
        if not chrom or start_value is None or end_value is None:
            return
        try:
            start_bp = int(start_value)
            end_bp = int(end_value)
        except Exception:
            return
        start0 = max(0, start_bp - int(one_based))
        end0 = int(end_bp)
        if end0 <= start0:
            return
        key = (chrom, start0, end0)
        if key in seen:
            return
        seen.add(key)
        intervals.append(key)

    if output_space_norm == "genomic":
        segments_raw = row.get("Genomic_segments")
        if isinstance(segments_raw, str) and segments_raw.strip():
            try:
                segments = json.loads(segments_raw)
            except Exception:
                segments = []
            if isinstance(segments, list):
                for segment in segments:
                    if not isinstance(segment, dict):
                        continue
                    _append_interval(segment.get("chrom"), segment.get("start"), segment.get("end"))
        _append_interval(row.get("Genomic_chrom"), row.get("Genomic_start"), row.get("Genomic_end"))
        _append_interval(row.get("Genomic_chrom_2"), row.get("Genomic_start_2"), row.get("Genomic_end_2"))
        if not intervals:
            _append_interval(
                row.get("Chrom") if row.get("Chrom") is not None else row.get("chrom"),
                row.get("Start") if row.get("Start") is not None else row.get("start"),
                row.get("End") if row.get("End") is not None else row.get("end"),
                one_based=(row.get("coordinate_system") == "1based_inclusive" or row.get("source") in {"gapmer_cdna", "junction_gapmer"}),
            )
    else:
        _append_interval(
            row.get("Chrom") if row.get("Chrom") is not None else row.get("chrom"),
            row.get("Start") if row.get("Start") is not None else row.get("start"),
            row.get("End") if row.get("End") is not None else row.get("end"),
            one_based=(row.get("coordinate_system") == "1based_inclusive" or row.get("source") in {"gapmer_cdna", "junction_gapmer"}),
        )

    return _merge_overlap_intervals(intervals, coordinate_space=output_space_norm)


def _annotate_tiles_target_feature_overlaps(
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
    *,
    output_space: str = "genomic",
) -> Optional[Dict[str, Any]]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    if not isinstance(structured_goal, dict):
        return {"applied": False, "reason": "structured_goal_missing"}

    feature_index = _target_feature_interval_index(structured_goal, output_space=output_space)
    if not feature_index:
        return {
            "applied": False,
            "reason": "target_feature_constraints_missing",
            "output_space": _normalize_region_coordinate_space(output_space) or output_space,
        }

    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:
        return {"applied": False, "error": f"tiles_json_load_failed: {exc}"}

    rows = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        return {"applied": False, "reason": "tiles_json_empty"}

    annotated_rows = 0
    overlapping_rows = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_intervals = _tile_row_overlap_intervals(row, output_space=output_space)
        row_span_bp = _overlap_interval_total_bp(row_intervals)
        best_overlap_bp = 0
        best_features: List[str] = []
        if row_span_bp > 0:
            for feature_name, feature_intervals in feature_index.items():
                overlap_bp = _overlap_interval_bp(row_intervals, feature_intervals)
                if overlap_bp <= 0:
                    continue
                if overlap_bp > best_overlap_bp:
                    best_overlap_bp = overlap_bp
                    best_features = [feature_name]
                elif overlap_bp == best_overlap_bp and feature_name not in best_features:
                    best_features.append(feature_name)
        overlap_percent = (
            round((best_overlap_bp / float(row_span_bp)) * 100.0, 2)
            if row_span_bp > 0 and best_overlap_bp > 0
            else 0.0
        )
        row["Overlap_feature"] = "; ".join(sorted(best_features))
        row["Overlap_percent"] = overlap_percent
        from aso_agents.binding_region_reports import memberships
        row["binding_site_membership"] = memberships(row, structured_goal, _tile_row_overlap_intervals)
        row["target_region_label"] = "; ".join(str(item.get("label") or item.get("constraint_id")) for item in row["binding_site_membership"])
        row["region_label_scope"] = "Physical binding memberships apply their own overlap rules; a splice-response route labels the scored junction instead."
        annotated_rows += 1
        if best_overlap_bp > 0:
            overlapping_rows += 1

    schema = payload.get("schema") if isinstance(payload.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns["Overlap_feature"] = "string"
    columns["Overlap_percent"] = "number"
    schema["columns"] = columns
    payload["schema"] = schema
    payload["rows"] = rows

    try:
        with open(tiles_json_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
    except Exception as exc:
        return {"applied": False, "error": f"tiles_json_write_failed: {exc}"}

    return {
        "applied": True,
        "path": tiles_json_path,
        "output_space": _normalize_region_coordinate_space(output_space) or output_space,
        "feature_count": len(feature_index),
        "annotated_rows": annotated_rows,
        "overlapping_rows": overlapping_rows,
    }


def _constraints_can_seed_without_base(constraint_entries: List[Dict[str, Any]]) -> bool:
    """Allow explicit or materialized binding regions to define a search space.

    This is used only when no base interval exists; an existing base remains a
    hard bound in _apply_region_constraints_to_rows.
    """
    usable = False
    for constraint in constraint_entries:
        if not isinstance(constraint, dict):
            continue
        source_type = str(constraint.get("source_type") or "").strip()
        summary = constraint.get("materialization_summary") if isinstance(constraint.get("materialization_summary"), dict) else {}
        source = str(constraint.get("source") or summary.get("source") or "").strip().lower()
        if source_type in {"explicit_rows", "splice_relative_window"} or source == "user_provided_intervals":
            usable = True
            continue
        if source_type in {"rbp_binding", "mirna_binding", "transcript_feature"} and constraint.get("materialized_rows"):
            usable = True
            continue
        return False
    return usable


def _apply_region_constraints_to_rows(
    structured_goal: Dict[str, Any],
    base_rows: List[List[Any]],
    *,
    output_space: str,
    program: Optional[Dict[str, Any]] = None,
    expand_for_tile_overlap: bool = True,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    from aso_agents.region_overlap import normalize_constraint_operator
    normalized_base = _normalize_region_rows(base_rows)
    constraint_entries = _constraint_entries_for_scope(structured_goal, program=program)
    # A parsed explicit-row constraint without a single supplied or
    # materialized interval has no physical interval to intersect. When an
    # independent typed target region has already produced base rows, retain
    # those rows rather than treating the empty placeholder as an empty BED.
    # Other empty constraints still fail closed, and actual explicit intervals
    # remain authoritative.
    typed_region = _normalize_target_region(
        (program or {}).get("target_region") if isinstance(program, dict) else None
    ) or _normalize_target_region(structured_goal.get("target_region"))
    ignored_empty_explicit = 0
    if typed_region and normalized_base:
        retained_entries = []
        for entry in constraint_entries:
            if (isinstance(entry, dict)
                    and entry.get("source_type") == "explicit_rows"
                    and normalize_constraint_operator(entry.get("operator")) != "exclude"
                    and entry.get("rows") in (None, [])
                    and entry.get("intervals_bed0_half_open") in (None, [])
                    and entry.get("materialized_rows") in (None, [])
                    and entry.get("materialized_cdna_rows") in (None, [])):
                ignored_empty_explicit += 1
            else:
                retained_entries.append(entry)
        constraint_entries = retained_entries
    if not constraint_entries:
        return normalized_base, {"constraint_count": 0, "applied_constraints": [],
                                 "ignored_empty_explicit_constraints": ignored_empty_explicit}
    first_constraint = next((entry for entry in constraint_entries if isinstance(entry, dict)), {})
    if not normalized_base and normalize_constraint_operator(first_constraint.get("operator")) == "exclude":
        return [], {
            "error": "region_constraints_missing_base_for_leading_exclusion",
            "constraint_count": len(constraint_entries),
            "explanation": "An initial exclusion needs a resolved base region; its excluded interval cannot define the search domain.",
        }

    iso_label_primary, isoform_transcripts = _select_constraint_primary_isoform(structured_goal)
    scope_overlap_requirement = _constraint_scope_overlap_requirement(constraint_entries) or "any_overlap"
    current_rows: Optional[List[List[Any]]] = None
    filter_rows_current: Optional[List[List[Any]]] = None
    goal_for_constraints = structured_goal
    if isinstance(program, dict):
        try:
            goal_for_constraints = _design_program_goal_copy(structured_goal, program)
        except Exception:
            goal_for_constraints = structured_goal
    if not isinstance(goal_for_constraints, dict):
        goal_for_constraints = structured_goal
    tile_len = _derive_tile_length_from_goal(goal_for_constraints, goal_for_constraints.get("chemistry"))
    applied_constraints: List[Dict[str, Any]] = []
    tile_constraint_filters: List[Dict[str, Any]] = []
    for constraint in constraint_entries:
        if not isinstance(constraint, dict):
            continue
        operator = normalize_constraint_operator(constraint.get("operator")) or "union"
        overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            constraint.get("aso_overlap_requirement")
        ) or scope_overlap_requirement
        source_rows = _constraint_rows_in_output_space(
            structured_goal=structured_goal,
            constraint=constraint,
            output_space=output_space,
            base_rows=normalized_base,
            isoform_transcripts=isoform_transcripts,
            iso_label_primary=iso_label_primary,
        )
        if operator == "exclude" and not source_rows:
            return [], {
                "error": "region_exclusion_unresolved",
                "constraint_count": len(constraint_entries),
                "constraint_id": constraint.get("constraint_id"),
                "explanation": "The exclusion has no resolved intervals in the output coordinate space; it cannot be treated as an empty forbidden region.",
            }
        combine_rows = source_rows
        if (
            expand_for_tile_overlap
            and source_rows
            and overlap_requirement in {"any_overlap", "contains_feature"}
        ):
            combine_rows = _expand_bed_rows_for_tile_overlap(source_rows, tile_len)
        if operator == "exclude":
            # Exclusion is a predicate on an entire ASO, including its minimum
            # overlap. Subtracting feature bases here could discard ASOs that
            # legally overlap fewer than that minimum. A leading exclusion
            # searches the independent base; later exclusions retain the
            # preceding candidate domain and are applied after tiling.
            if current_rows is None:
                current_rows = _dedupe_region_rows(normalized_base)
                filter_rows_current = _dedupe_region_rows(normalized_base)
                applied_operator = "seed_base_for_exclusion"
            else:
                applied_operator = "exclude_at_candidate_filter"
        elif current_rows is None:
            current_rows = _dedupe_region_rows(combine_rows)
            applied_operator = "seed"
        else:
            current_rows = _combine_bed_rows(current_rows, combine_rows, operator)
            current_rows = _dedupe_region_rows(current_rows)
            applied_operator = operator
        if operator == "exclude":
            pass
        elif filter_rows_current is None:
            filter_rows_current = _dedupe_region_rows(source_rows)
        else:
            filter_rows_current = _combine_bed_rows(filter_rows_current, source_rows, operator)
            filter_rows_current = _dedupe_region_rows(filter_rows_current)
        applied_constraints.append(
            {
                "constraint_id": constraint.get("constraint_id"),
                "label": constraint.get("label"),
                "source_type": constraint.get("source_type"),
                "operator": operator,
                "applied_operator": applied_operator,
                "aso_overlap_requirement": overlap_requirement,
                "source_row_count": len(source_rows),
                "candidate_row_count": len(current_rows or []),
            }
        )
        tile_constraint_filters.append({
            "rows": source_rows, "operator": operator,
            "aso_overlap_requirement": overlap_requirement,
            "minimum_overlap_bp": constraint.get("minimum_overlap_bp") or 1,
        })

    candidate_rows = _dedupe_region_rows(current_rows or [])
    filter_rows = _dedupe_region_rows(filter_rows_current or [])
    has_exclusion = any(rule["operator"] == "exclude" for rule in tile_constraint_filters)
    if has_exclusion:
        # The coarse gate must not require an ASO to match the excluded site.
        # Exact Boolean eligibility remains in tile_constraint_filters.
        filter_rows = candidate_rows
    if not normalized_base and _constraints_can_seed_without_base(constraint_entries):
        constrained_rows = candidate_rows
        tile_filter_rows = filter_rows
    else:
        constrained_rows = (
            _dedupe_region_rows(_intersect_bed_rows(normalized_base, candidate_rows))
            if candidate_rows
            else []
        )
        tile_filter_rows = (
            _dedupe_region_rows(_intersect_bed_rows(normalized_base, filter_rows))
            if filter_rows
            else []
        )
    return constrained_rows, {
        "constraint_count": len(applied_constraints),
        "ignored_empty_explicit_constraints": ignored_empty_explicit,
        "applied_constraints": applied_constraints,
        "output_space": _normalize_region_coordinate_space(output_space) or output_space,
        "base_row_count": len(normalized_base),
        "candidate_row_count": len(candidate_rows),
        "constrained_row_count": len(constrained_rows),
        "tile_filter_rows": tile_filter_rows,
        "tile_overlap_requirement": "any_overlap" if has_exclusion else scope_overlap_requirement,
        "tile_constraint_filters": tile_constraint_filters,
    }


def _pick_canonical_transcript_id(
    gene_symbol: str,
    species: str,
    gene_id: Optional[str] = None,
) -> Optional[str]:
    try:
        listing = list_transcripts(symbol=gene_symbol, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception:
        return None
    txs = listing.get("transcripts") if isinstance(listing, dict) else None
    if not txs:
        return None
    for tx in txs:
        if tx.get("is_canonical"):
            tid = tx.get("id")
            if tid:
                return tid
    # fallback: longest transcript
    best = None
    best_len = -1
    for tx in txs:
        tid = tx.get("id")
        try:
            tlen = int(tx.get("length", 0))
        except Exception:
            tlen = 0
        if tid and tlen > best_len:
            best = tid
            best_len = tlen
    return best


def _find_snapgene_isoform_label(
    structured_goal: Dict[str, Any],
    snapgene_path: str,
) -> Optional[str]:
    """Use an explicit file binding; filenames cannot choose an isoform."""
    if not snapgene_path:
        return None
    path = Path(snapgene_path).expanduser().resolve()
    labels = {
        objective["isoform_label"]
        for objective in structured_goal.get("splice_isoform_objectives") or []
        if isinstance(objective, dict) and objective.get("isoform_label")
        and any(isinstance(objective.get(key), str) and objective[key]
                and Path(objective[key]).expanduser().resolve() == path
                for key in ("snapgene_path", "artifact_ref_path"))
    }
    return next(iter(labels)) if len(labels) == 1 else None


def _build_snapgene_transcript_entry(annotation: Dict[str, Any], isoform_label: str) -> Optional[Dict[str, Any]]:
    exons = annotation.get("exons") or []
    if not exons:
        return None

    sorted_exons = sorted(exons, key=lambda exon: int(exon.get("order") or 0))
    utr_info = annotation.get("utr_features") or {}
    has_utrs = bool(utr_info.get("has_utrs"))
    utr5_entry = utr_info.get("utr5") if isinstance(utr_info, dict) else None
    utr3_entry = utr_info.get("utr3") if isinstance(utr_info, dict) else None
    utr5_order = utr5_entry.get("exon_order") if isinstance(utr5_entry, dict) else None
    utr3_order = utr3_entry.get("exon_order") if isinstance(utr3_entry, dict) else None
    preferred = annotation.get("preferred_context") or {}
    chrom = preferred.get("chrom")
    strand = preferred.get("strand")

    if not strand:
        for exon in sorted_exons:
            strand = exon.get("strand")
            if strand in {"+", "-"}:
                break
    if strand not in {"+", "-"}:
        strand = "+"

    if not chrom:
        for exon in sorted_exons:
            chrom = exon.get("chrom")
            if chrom:
                break
    chrom_short, chrom_norm = _normalize_chromosome_label(chrom or "chr?")
    if not chrom_short:
        chrom_short = chrom or "?"
    if not chrom_norm:
        chrom_norm = chrom or "?"

    cdna_pos = 1
    exons_tx: List[Dict[str, Any]] = []
    sites: List[Dict[str, Any]] = []

    total_exons = len(sorted_exons)
    for idx, exon in enumerate(sorted_exons):
        start = exon.get("genomic_start")
        end = exon.get("genomic_end")
        if start is None or end is None:
            continue
        start = int(start)
        end = int(end)
        exon_index = int(exon.get("order") or len(exons_tx) + 1)
        exon_length = int(exon.get("length") or abs(end - start) + 1)
        exon_start_gen = min(start, end)
        exon_end_gen = max(start, end)

        contains_coding = bool(exon.get("contains_coding"))
        coding_start_gen = exon.get("coding_start_genomic")
        coding_end_gen = exon.get("coding_end_genomic")
        if contains_coding:
            try:
                coding_start_gen = int(coding_start_gen)
                coding_end_gen = int(coding_end_gen)
            except Exception:
                coding_start_gen = None
                coding_end_gen = None
                contains_coding = False
        if not contains_coding or coding_start_gen is None or coding_end_gen is None:
            coding_start_gen = None
            coding_end_gen = None
            contains_coding = False

        if strand == "-":
            acceptor = end
            donor = start
        else:
            acceptor = start
            donor = end

        cdna_start = cdna_pos
        cdna_end = cdna_pos + exon_length - 1

        coding_start_cdna: Optional[int]
        coding_end_cdna: Optional[int]
        if contains_coding and coding_start_gen is not None and coding_end_gen is not None:
            if strand == "+":
                coding_start_cdna = cdna_start + max(0, coding_start_gen - exon_start_gen)
                coding_end_cdna = cdna_start + max(0, coding_end_gen - exon_start_gen)
            else:
                coding_start_cdna = cdna_start + max(0, exon_end_gen - coding_start_gen)
                coding_end_cdna = cdna_start + max(0, exon_end_gen - coding_end_gen)
            coding_start_cdna = max(cdna_start, min(cdna_end, coding_start_cdna))
            coding_end_cdna = max(cdna_start, min(cdna_end, coding_end_cdna))
            if coding_start_cdna > coding_end_cdna:
                coding_start_cdna = coding_end_cdna = None
                contains_coding = False
        else:
            coding_start_cdna = None
            coding_end_cdna = None

        exons_tx.append(
            {
                "index": exon_index,
                "start": exon_start_gen,
                "end": exon_end_gen,
                "seq_region_name": chrom_short,
                "phase": None,
                "end_phase": None,
                "cdna_start": cdna_start,
                "cdna_end": cdna_end,
                "coding_start": coding_start_cdna,
                "coding_end": coding_end_cdna,
                "coding_start_genomic": coding_start_gen,
                "coding_end_genomic": coding_end_gen,
                "contains_coding": contains_coding,
            }
        )
        sites.append(
            {
                "exon_index": exon_index,
                "chrom": chrom_norm,
                "strand": strand,
                "acceptor": acceptor,
                "donor": donor,
                "acceptor_plan_ok": True,
                "donor_plan_ok": True,
                "coding": contains_coding,
                "utr5_adjacent": bool(utr5_order is not None and exon_index == utr5_order),
                "utr3_adjacent": bool(utr3_order is not None and exon_index == utr3_order),
            }
        )
        cdna_pos += exon_length

    if not exons_tx:
        return None

    terminal_info = {
        "has_utrs": has_utrs,
        "five_prime_exon_order": utr5_order,
        "three_prime_exon_order": utr3_order,
    }

    transcript_id = f"SNAPGENE::{Path(annotation.get('snapgene_path', isoform_label)).stem}"
    metadata = {
        "source": "snapgene",
        "snapgene_path": annotation.get("snapgene_path"),
        "input_file_sha256": annotation.get("input_file_sha256"),
        "sequence_sha256": annotation.get("sequence_sha256"),
        "declared_reference": annotation.get("declared_reference"),
        "bowtie_index": annotation.get("bowtie_index"),
        "warnings": annotation.get("warnings"),
    }

    return {
        "transcript_id": transcript_id,
        "metadata": metadata,
        "sites": sites,
        "exons_tx": exons_tx,
        "chrom": chrom_short,
        "strand": strand,
        "snapgene_terminal_info": terminal_info,
    }


def _collect_expected_chroms(structured_goal: Dict[str, Any]) -> List[str]:
    chroms: Set[str] = set()
    iso_transcripts = structured_goal.get("isoform_transcripts") or {}
    for entry in iso_transcripts.values():
        chrom = entry.get("chrom")
        if not chrom:
            chrom = entry.get("metadata", {}).get("seq_region_name") if isinstance(entry.get("metadata"), dict) else None
        if chrom:
            chroms.add(str(chrom))
            if not str(chrom).startswith("chr"):
                chroms.add(f"chr{chrom}")
    return list(chroms)


def _collect_expected_strand(structured_goal: Dict[str, Any]) -> Optional[str]:
    iso_transcripts = structured_goal.get("isoform_transcripts") or {}
    for entry in iso_transcripts.values():
        strand = entry.get("strand")
        if strand is None and isinstance(entry.get("metadata"), dict):
            strand = entry["metadata"].get("strand")
        if strand in ("+", 1):
            return "+"
        if strand in ("-", -1):
            return "-"
    return None


def _resolve_patient_reference_fasta(structured_goal: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(structured_goal, dict):
        return None
    patient_ref = structured_goal.get("patient_reference")
    if not isinstance(patient_ref, dict):
        return None
    fasta_path = patient_ref.get("fasta_path")
    if fasta_path and os.path.exists(str(fasta_path)):
        return str(fasta_path)
    return None


def _build_isoform_cdna_sequences(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    species: str,
    reference_fasta: Optional[str] = None,
) -> Dict[str, str]:
    """Stitch each transcript using its own reference-attested genome."""
    from aso_agents.transcript_reference import transcript_reference
    groups = {}
    sequences = {}
    for label, entry in isoform_transcripts.items():
        try:
            binding = transcript_reference(entry, species, reference_fasta, config_getter=get_species_config)
        except (OSError, ValueError) as exc:
            entry['sequence_resolution_error'] = str(exc)
            continue
        entry['reference_binding'] = binding
        key = (binding['species'], binding['genome_fasta'], binding['patient_reference_applied'])
        groups.setdefault(key, {})[label] = entry
    for (organism, fasta_path, custom), catalog in groups.items():
        sequences.update(_build_reference_isoform_cdna_sequences(
            catalog, organism, fasta_path, allow_reference_cdna_fallback=not custom))
    return sequences


def _build_reference_isoform_cdna_sequences(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    species: str,
    reference_fasta: str,
    *,
    allow_reference_cdna_fallback: bool = False,
) -> Dict[str, str]:
    """Assemble a group already bound to one genome, preserving provenance."""
    if not isoform_transcripts:
        return {}
    fasta_path = os.fspath(reference_fasta)
    try:
        fasta = Fasta(fasta_path)
    except Exception:
        # A provided/patient reference must never fall back to a wildtype sequence.
        if not allow_reference_cdna_fallback:
            for entry in isoform_transcripts.values():
                entry['sequence_resolution_error'] = 'provided_reference_genome_unavailable'
            return {}
        from aso_agents.transcript_sequence import reference_cdna
        sequences = {}
        for label, entry in isoform_transcripts.items():
            transcript_id = entry.get("transcript_id") or entry.get("id")
            exons = entry.get("exons_tx") or []
            if not transcript_id or not exons:
                continue
            try:
                expected_length = sum(abs(int(exon["end"]) - int(exon["start"])) + 1 for exon in exons)
                sequence, evidence = reference_cdna(transcript_id, expected_length)
                sequences[label] = sequence
                entry["sequence_evidence"] = evidence
            except Exception as exc:
                entry["sequence_resolution_error"] = str(exc)
        return sequences

    cdna_map: Dict[str, str] = {}
    def _strand_char(val: Any, default: str = "+") -> str:
        if isinstance(val, (int, float)):
            try:
                return "+" if int(val) >= 1 else "-"
            except Exception:
                return default
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return default
            if s in {"+", "+1", "plus", "1"}:
                return "+"
            if s in {"-", "-1", "minus"}:
                return "-"
            try:
                return "+" if int(s) >= 1 else "-"
            except Exception:
                if s.startswith("-"):
                    return "-"
                if s.startswith("+"):
                    return "+"
        return default

    for iso_label, entry in isoform_transcripts.items():
        chrom = entry.get("chrom") or entry.get("metadata", {}).get("seq_region_name")
        strand_val = entry.get("strand")
        if strand_val is None and isinstance(entry.get("metadata"), dict):
            strand_val = entry["metadata"].get("strand")
        strand_char = _strand_char(strand_val, "+")
        exons_tx = entry.get("exons_tx") or []
        if not chrom or not exons_tx:
            continue
        chrom_key = str(chrom).strip()
        chrom_candidates: List[str] = []
        if chrom_key:
            if chrom_key.lower().startswith("chr"):
                chrom_candidates = [chrom_key, chrom_key[3:]]
            else:
                chrom_candidates = [chrom_key, f"chr{chrom_key}"]
        chrom_candidates = [c for c in chrom_candidates if c]
        # Sort by exon index to preserve transcript order
        try:
            exons_sorted = sorted(
                exons_tx,
                key=lambda ex: int(ex.get("index") or 0),
            )
        except Exception:
            exons_sorted = exons_tx

        seq_parts: List[str] = []
        for ex in exons_sorted:
            try:
                start = int(ex.get("start"))
                end = int(ex.get("end"))
            except Exception:
                continue
            left = min(start, end)
            right = max(start, end)
            try:
                ex_seq = None
                for cname in chrom_candidates or [str(chrom)]:
                    try:
                        ex_seq = fasta.get_seq(str(cname), left, right).seq.upper()
                        chrom = cname
                        break
                    except Exception:
                        continue
                if ex_seq is None:
                    continue
            except Exception:
                continue
            if strand_char == "-":
                ex_seq = str(Seq(ex_seq).reverse_complement())
            seq_parts.append(ex_seq)
        if seq_parts:
            sequence = "".join(seq_parts)
            expected_length = sum(abs(int(exon["end"]) - int(exon["start"])) + 1 for exon in exons_sorted)
            if len(seq_parts) != len(exons_sorted) or len(sequence) != expected_length:
                entry["sequence_resolution_error"] = "incomplete_reference_exon_sequence"
                continue
            cdna_map[iso_label] = sequence
            metadata = entry.get("metadata") or {}
            entry["sequence_evidence"] = {
                **(entry.get('reference_binding') or {}),
                "method": "reference_genome_exon_assembly",
                "transcript_id": entry.get("transcript_id") or entry.get("id") or iso_label,
                "versioned_id": entry.get("versioned_id") or metadata.get("versioned_id"),
                "reference_source": entry.get("reference_source") or metadata.get("reference_source"),
                "reference_annotation": entry.get("reference_annotation") or metadata.get("reference_annotation"),
                "genome_fasta": fasta_path, "chrom": chrom, "strand": strand_char,
                "exons_tx": [{"start": int(exon["start"]), "end": int(exon["end"])} for exon in exons_sorted],
                "sequence_length": len(sequence),
                "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            }
    fasta.close()
    return cdna_map


_GTF_EXON_BIN_SIZE = 10000
_GTF_EXON_CACHE_VERSION = 1
_GTF_TRANSCRIPT_CACHE_VERSION = 2


def _parse_gtf_attributes(attr_text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for chunk in (attr_text or "").strip().split(";"):
        item = chunk.strip()
        if not item:
            continue
        if " " not in item:
            key = item
            val = ""
        else:
            key, val = item.split(" ", 1)
            val = val.strip().strip('"')
        if key:
            out[key] = val
    return out


def _gtf_cache_dir() -> Path:
    from aso_agents.paths import cache_root
    cache_dir = cache_root() / "annotation"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _build_gtf_exon_bins(
    gtf_path: Path,
    bin_size: int = _GTF_EXON_BIN_SIZE,
) -> Dict[str, Any]:
    chrom_bins: Dict[str, Dict[int, List[Tuple[int, int, str, str, str, str]]]] = {}
    transcript_gene_map: Dict[str, Dict[str, str]] = {}
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    with opener(gtf_path, "rt", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            feature = parts[2]
            if feature != "exon":
                continue
            chrom = parts[0]
            try:
                start = int(parts[3])
                end = int(parts[4])
            except Exception:
                continue
            strand = parts[6] if len(parts) > 6 else "."
            attrs = _parse_gtf_attributes(parts[8])
            transcript_id_raw = attrs.get("transcript_id")
            gene_id_raw = attrs.get("gene_id")
            if not transcript_id_raw or not gene_id_raw:
                continue
            transcript_id = _strip_ensembl_version(transcript_id_raw)
            gene_id = _strip_ensembl_version(gene_id_raw)
            gene_name = attrs.get("gene_name") or attrs.get("gene") or gene_id
            if not transcript_id or not gene_id:
                continue
            transcript_gene_map.setdefault(
                transcript_id,
                {
                    "gene_id": gene_id,
                    "gene_name": gene_name,
                    "strand": strand,
                },
            )
            start0 = max(0, start - 1)
            end0 = max(start0 + 1, end)
            bin_start = start0 // bin_size
            bin_end = (end0 - 1) // bin_size
            chrom_bins.setdefault(chrom, {})
            exon_tuple = (start0, end0, transcript_id, gene_id, gene_name, strand)
            for b in range(bin_start, bin_end + 1):
                chrom_bins[chrom].setdefault(b, []).append(exon_tuple)
    return {
        "bin_size": bin_size,
        "chrom_bins": chrom_bins,
        "transcript_gene_map": transcript_gene_map,
    }


def _build_gtf_transcript_exons(gtf_path: Path) -> Dict[str, Any]:
    transcripts: Dict[str, Dict[str, Any]] = {}
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    with opener(gtf_path, "rt", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            feature = parts[2]
            if feature != "exon":
                continue
            chrom = parts[0]
            try:
                start = int(parts[3])
                end = int(parts[4])
            except Exception:
                continue
            strand = parts[6] if len(parts) > 6 else "."
            attrs = _parse_gtf_attributes(parts[8])
            transcript_id_raw = attrs.get("transcript_id")
            gene_id_raw = attrs.get("gene_id")
            if not transcript_id_raw or not gene_id_raw:
                continue
            transcript_id = _strip_ensembl_version(transcript_id_raw)
            gene_id = _strip_ensembl_version(gene_id_raw)
            gene_name = attrs.get("gene_name") or attrs.get("gene") or gene_id
            if not transcript_id or not gene_id:
                continue
            entry = transcripts.setdefault(
                transcript_id,
                {
                    "chrom": chrom,
                    "strand": strand,
                    "gene_id": gene_id,
                    "gene_name": gene_name,
                    "transcript_id_version": transcript_id_raw,
                    "gene_id_version": gene_id_raw,
                    "exons": [],
                },
            )
            if not entry.get("chrom"):
                entry["chrom"] = chrom
            if not entry.get("strand"):
                entry["strand"] = strand
            start0 = max(0, start - 1)
            end0 = max(start0 + 1, end)
            entry["exons"].append((start0, end0))
    return {"transcripts": transcripts}


def _load_gtf_transcript_exons(species_key: str) -> Optional[Dict[str, Any]]:
    species_cfg = get_species_config(species_key)
    gtf_path = Path(species_cfg.gtf_path)
    if not gtf_path.exists():
        return None
    cache_path = _gtf_cache_dir() / f"gtf_transcripts_{species_key}.pkl"
    gtf_mtime = gtf_path.stat().st_mtime
    if cache_path.exists():
        try:
            with open(cache_path, "rb") as handle:
                cached = pickle.load(handle)
            if (
                isinstance(cached, dict)
                and cached.get("gtf_mtime") == gtf_mtime
                and cached.get("version") == _GTF_TRANSCRIPT_CACHE_VERSION
                and isinstance(cached.get("payload"), dict)
            ):
                return cached["payload"]
        except Exception:
            pass
    payload = _build_gtf_transcript_exons(gtf_path)
    try:
        with open(cache_path, "wb") as handle:
            pickle.dump(
                {
                    "version": _GTF_TRANSCRIPT_CACHE_VERSION,
                    "gtf_mtime": gtf_mtime,
                    "payload": payload,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
    except Exception:
        pass
    return payload


def _load_gtf_exon_bins(species_key: str) -> Optional[Dict[str, Any]]:
    species_cfg = get_species_config(species_key)
    gtf_path = Path(species_cfg.gtf_path)
    if not gtf_path.exists():
        return None
    cache_path = _gtf_cache_dir() / f"gtf_exon_bins_{species_key}.pkl"
    gtf_mtime = gtf_path.stat().st_mtime
    if cache_path.exists():
        try:
            with open(cache_path, "rb") as handle:
                cached = pickle.load(handle)
            if (
                isinstance(cached, dict)
                and cached.get("gtf_mtime") == gtf_mtime
                and cached.get("version") == _GTF_EXON_CACHE_VERSION
                and isinstance(cached.get("payload"), dict)
            ):
                return cached["payload"]
        except Exception:
            pass
    payload = _build_gtf_exon_bins(gtf_path, bin_size=_GTF_EXON_BIN_SIZE)
    try:
        with open(cache_path, "wb") as handle:
            pickle.dump(
                {
                    "version": _GTF_EXON_CACHE_VERSION,
                    "gtf_mtime": gtf_mtime,
                    "payload": payload,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
    except Exception:
        pass
    return payload


def _build_gapmer_kmer_index_by_len(cdna_map: Dict[str, str], lengths: List[int]) -> Dict[int, Dict[str, Set[str]]]:
    """Index kmers across isoforms, keyed by k-mer length."""
    out: Dict[int, Dict[str, Set[str]]] = {}
    lengths_unique = sorted({l for l in lengths if isinstance(l, int) and l > 0})
    if not lengths_unique:
        return out
    for iso_label, seq in cdna_map.items():
        if not seq:
            continue
        for k in lengths_unique:
            if len(seq) < k:
                continue
            index = out.setdefault(k, {})
            for i in range(len(seq) - k + 1):
                kmer = seq[i : i + k]
                if not kmer:
                    continue
                index.setdefault(kmer, set()).add(iso_label)
    return out


def _resolve_chrom_bins(
    chrom_bins: Dict[str, Dict[int, List[Tuple[int, int, str, str, str, str]]]],
    chrom: str,
) -> Optional[Dict[int, List[Tuple[int, int, str, str, str, str]]]]:
    if chrom in chrom_bins:
        return chrom_bins[chrom]
    if chrom.startswith("chr"):
        alt = chrom[3:]
    else:
        alt = f"chr{chrom}"
    return chrom_bins.get(alt)


def _fetch_genome_slice(
    genome: Fasta,
    chrom: str,
    start0: int,
    end0: int,
) -> Optional[str]:
    if start0 < 0 or end0 <= start0:
        return None
    try:
        return str(genome[chrom][start0:end0]).upper()
    except Exception:
        pass
    short, pref = _normalize_chromosome_label(chrom)
    for alt in (pref, short):
        if not alt:
            continue
        try:
            return str(genome[alt][start0:end0]).upper()
        except Exception:
            continue
    return None


def _collect_junction_off_targets(
    sequences: List[str],
    species_key: str,
    target_gene_id: Optional[str],
    max_mismatches: int = 0,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    from aso_agents.mismatch_screening import MismatchQueryIndex, empty_hits, add_hit
    from aso_agents.reference_gap_recovery import load_transcript_sequences, recover_exons
    unique_seqs = sorted({seq.upper() for seq in sequences if isinstance(seq, str) and seq})
    lengths = sorted({len(seq) for seq in unique_seqs if len(seq) > 1})
    summary: Dict[str, Any] = {
        "queries": len(unique_seqs), "lengths": lengths, "mismatch_budget": max_mismatches,
        "junctions_scanned": 0, "matched_queries": 0, "matched_transcripts": 0,
        "recovered_exon_windows": 0,
    }
    if not unique_seqs or not lengths:
        return {}, {**summary, "error": "junction_no_sequences"}
    query_index = MismatchQueryIndex(unique_seqs, max_mismatches)
    genome = _load_genome_fasta(species_key)
    if not genome:
        return {}, {**summary, "error": "junction_genome_missing"}
    hits = {seq: empty_hits(max_mismatches) for seq in unique_seqs}
    coverage = {seq: {"version": 1, "query": seq, "mismatch_budget": max_mismatches,
                      "checked": False, "unresolved_possible_matches": 0, "unresolved_genes": []}
                for seq in unique_seqs}

    @lru_cache(maxsize=65536)
    def exon_sequence(chrom, start, end, strand):
        sequence = _fetch_genome_slice(genome, chrom, start, end) or ""
        if len(sequence) != end - start:
            return ""
        return str(Seq(sequence).reverse_complement()) if strand in {"-", "-1"} else sequence

    @lru_cache(maxsize=65536)
    def matches(sequence):
        return query_index.matches(sequence)

    @lru_cache(maxsize=1024)
    def possible_matches(sequence):
        return query_index.possible_matches(sequence)

    def screen_window(sequence, tx_id, entry):
        gene_id = _strip_ensembl_version(entry["gene_id"])
        gene_name = entry.get("gene_name") or gene_id
        if sequence.strip("ACGT"):
            summary["skipped_ambiguous_windows"] = summary.get("skipped_ambiguous_windows", 0) + 1
            for query, _ in possible_matches(sequence):
                evidence = coverage[query]
                evidence["unresolved_possible_matches"] += 1
                if gene_id not in evidence["unresolved_genes"] and len(evidence["unresolved_genes"]) < 20:
                    evidence["unresolved_genes"].append(gene_id)
            return
        for query, mismatches in matches(sequence):
            add_hit(hits[query], tx_id, gene_id, str(gene_name), mismatches)
            summary["matched_transcripts"] += 1

    def screen_junctions(exon_sequences, tx_id, entry):
        for left, right in zip(exon_sequences, exon_sequences[1:]):
            summary["junctions_scanned"] += 1
            for length in lengths:
                for k in range(max(1, length - len(right)), min(len(left), length - 1) + 1):
                    screen_window(left[-k:] + right[:length - k], tx_id, entry)

    try:
        payload = _load_gtf_transcript_exons(species_key)
        transcripts = payload.get("transcripts") if isinstance(payload, dict) else None
        if not transcripts:
            return {}, {**summary, "error": "junction_gtf_missing"}
        deferred = {}
        for tx_id, entry in transcripts.items():
            if not isinstance(entry, dict) or not entry.get("exons"):
                continue
            gene_id = _strip_ensembl_version(entry.get("gene_id") or "")
            if target_gene_id and gene_id == target_gene_id:
                continue
            if not gene_id or not entry.get("chrom"):
                summary["error"] = "transcript_annotation_incomplete"
                continue
            strand = str(entry.get("strand"))
            if strand not in {"+", "-", "1", "-1"}:
                summary["skipped_unresolved_strand"] = summary.get("skipped_unresolved_strand", 0) + 1
                continue
            exons = sorted(entry["exons"], key=lambda exon: exon[0], reverse=strand in {"-", "-1"})
            exon_sequences = [exon_sequence(entry["chrom"], int(start), int(end), strand) for start, end in exons]
            if any(not sequence or sequence.strip("ACGT") for sequence in exon_sequences):
                deferred[tx_id] = (entry, exons, exon_sequences)
            else:
                screen_junctions(exon_sequences, tx_id, entry)

        if deferred:
            summary["transcripts_with_reference_gaps"] = len(deferred)
            try:
                recovered, reference = load_transcript_sequences(species_key, {tx: data[0] for tx, data in deferred.items()})
                summary["supplemental_transcript_reference"] = reference
            except Exception as exc:
                recovered = {}
                summary["transcript_recovery_error"] = str(exc)[:500]
            recovery_failures = []
            for tx_id, (entry, exons, originals) in deferred.items():
                exon_lengths = [end - start for start, end in exons]
                try:
                    repaired = recover_exons(recovered.get(tx_id, ""), originals, exon_lengths)
                    summary["recovered_transcripts"] = summary.get("recovered_transcripts", 0) + 1
                except ValueError as exc:
                    repaired = [sequence or "N" * length for sequence, length in zip(originals, exon_lengths)]
                    if len(recovery_failures) < 10:
                        recovery_failures.append({"transcript": tx_id, "reason": str(exc)})
                # Bowtie cannot report windows across masked genomic bases.
                # Re-screen those exon windows as well as the exon junctions.
                for original, sequence in zip(originals, repaired):
                    if original and not original.strip("ACGT"):
                        continue
                    for length in lengths:
                        for start in range(max(0, len(sequence) - length + 1)):
                            if not original or original[start:start + length].strip("ACGT"):
                                window = sequence[start:start + length]
                                if not window.strip("ACGT"):
                                    summary["recovered_exon_windows"] += 1
                                screen_window(window, tx_id, entry)
                screen_junctions(repaired, tx_id, entry)
            if recovery_failures:
                summary["transcript_recovery_failures"] = recovery_failures
        for query, evidence in coverage.items():
            evidence["checked"] = True
            hits[query]["reference_coverage"] = evidence
        summary["matched_queries"] = sum(bool(hit["gene_ids"]) for hit in hits.values())
        summary["queries_with_unresolved_reference"] = sum(
            bool(evidence["unresolved_possible_matches"]) for evidence in coverage.values())
        return hits, summary
    finally:
        if callable(getattr(genome, "close", None)):
            genome.close()


def _annotate_gapmer_off_targets(
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
    parameter_constraints: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    from aso_agents.mismatch_screening import (
        MismatchQueryIndex, empty_hits, add_hit, sam_substitution_count,
        annotate_mismatch_bins, reference_incomplete_reasons, GENOMIC_TRANSCRIPT_STRAND_POLICY,
    )
    from aso_agents.tiling_agent import _resolve_num_mismatches
    mismatch_goal = dict(structured_goal)
    if not isinstance(mismatch_goal.get("constraints"), dict) and isinstance(parameter_constraints, dict):
        mismatch_goal["constraints"] = parameter_constraints
    mismatch_budget = _resolve_num_mismatches(mismatch_goal, default=2)
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception:
        return None

    rows = tiles.get("rows") or []
    if not isinstance(rows, list) or not rows:
        return None

    species_key = normalize_species(structured_goal.get("species"))
    exon_index = _load_gtf_exon_bins(species_key)
    if not exon_index:
        return {"error": "gtf_exon_index_missing"}
    chrom_bins = exon_index.get("chrom_bins") or {}
    bin_size = _coerce_positive_int(exon_index.get("bin_size")) or _GTF_EXON_BIN_SIZE

    target_gene_id = _strip_ensembl_version(structured_goal.get("gene_id") or "")

    sequences: List[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        seq = str(
            row.get("Sequence")
            or row.get("sequence")
            or row.get("Seq")
            or row.get("seq")
            or ""
        ).upper()
        if seq:
            sequences.append(seq)
    if not sequences:
        return {"error": "off_target_no_sequences"}

    unique_seqs = sorted({seq for seq in sequences if seq})
    MismatchQueryIndex(unique_seqs, mismatch_budget)  # Validate before launching a search.
    qname_to_seq: Dict[str, str] = {}
    artifact_stem = Path(tiles_json_path).stem
    fasta_path = os.path.join(os.path.dirname(tiles_json_path), artifact_stem + ".offtarget_queries.fasta")
    try:
        with open(fasta_path, "w", encoding="utf-8") as handle:
            for idx, seq in enumerate(unique_seqs, 1):
                qname = f"q{idx}"
                qname_to_seq[qname] = seq
                handle.write(f">{qname}\n{seq}\n")
    except Exception as exc:
        return {"error": f"off_target_fasta_write_failed: {exc}"}

    min_len = min((len(seq) for seq in unique_seqs), default=0)
    seed_len = min_len if min_len > 0 else None
    requested_limit = report_exports._extract_requested_binding_limit(structured_goal)
    if requested_limit is None and isinstance(parameter_constraints, dict):
        requested_limit = _word_to_int(
            parameter_constraints.get("max_binding_sites")
            or (parameter_constraints.get("binding_sites") or {}).get("max")
        )
    # Bowtie -m suppresses every alignment for a query above the threshold.
    # The user constraint therefore cannot be used as this mapper cap: doing
    # so would make highly mapped queries appear to have zero off-targets.
    mapper_alignment_cap = 2000
    overmapped_path = os.path.join(os.path.dirname(tiles_json_path), artifact_stem + ".offtarget_overmapped.fasta")
    try:
        # Some Bowtie versions open --max only when a query exceeds the cap.
        # A repeated search must not inherit an older search's overflow list.
        with open(overmapped_path, "w", encoding="utf-8"):
            pass
    except OSError as exc:
        return {"error": f"off_target_overflow_receipt_init_failed: {exc}"}

    species_config = get_species_config(species_key)
    bowtie_index = os.fspath(species_config.bowtie_prefix)
    cmd = [
        "bowtie",
        "-a",
        "-f",
        "-v",
        str(mismatch_budget),
        "-y",
        "-m",
        str(mapper_alignment_cap),
        "--max",
        overmapped_path,
    ]
    if seed_len:
        cmd += ["-l", str(seed_len)]
    cmd += ["--sam", "--sam-nohead", "--no-unal", "--seed", "1", bowtie_index, fasta_path]

    seq_hits: Dict[str, Dict[str, Set[str]]] = {
        seq: empty_hits(mismatch_budget) for seq in unique_seqs
    }
    total_alignments = 0
    unclassified_queries: Set[str] = set()
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except Exception as exc:
        return {"error": f"bowtie_launch_failed: {exc}"}

    assert process.stdout is not None
    for line in process.stdout:
        if not line or line.startswith("@"):
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 11:
            continue
        qname = parts[0]
        rname = parts[2]
        if rname == "*" or not rname:
            continue
        try:
            pos = int(parts[3])
        except Exception:
            continue
        if pos <= 0:
            continue
        seq = qname_to_seq.get(qname)
        if not seq:
            continue
        try:
            flag = int(parts[1])
            if not 0 <= flag <= 65535:
                raise ValueError("SAM FLAG outside its unsigned 16-bit range")
        except ValueError:
            unclassified_queries.add(seq)
            continue
        if flag & 4:  # Unmapped records can still carry a reference position.
            continue
        alignment_strand = "-" if flag & 16 else "+"
        mismatches = sam_substitution_count(parts, mismatch_budget) if mismatch_budget else 0
        if mismatches is None:
            unclassified_queries.add(seq)
            continue
        chrom_bucket = _resolve_chrom_bins(chrom_bins, rname)
        if not chrom_bucket:
            continue
        start0 = pos - 1
        end0 = start0 + len(seq)
        if end0 <= start0:
            continue
        bin_start = start0 // bin_size
        bin_end = (end0 - 1) // bin_size
        for b in range(bin_start, bin_end + 1):
            for exon in chrom_bucket.get(b, []):
                exon_start, exon_end, tid, gid, gname, exon_strand = exon
                if exon_start <= start0 and exon_end >= end0:
                    if target_gene_id and gid == target_gene_id:
                        continue
                    if exon_strand not in {"+", "-"}:
                        unclassified_queries.add(seq)
                        continue
                    # Sequence is the target RNA, not the physical antisense
                    # oligo. A genomic overlap on the other strand is not a
                    # match in that exon’s transcript-oriented sequence.
                    if alignment_strand != exon_strand:
                        continue
                    add_hit(seq_hits[seq], tid, gid, gname, mismatches)
        total_alignments += 1

    stderr = process.stderr.read() if process.stderr else ""
    retcode = process.wait()
    if retcode != 0:
        return {"error": f"bowtie_failed: {stderr.strip()}"}

    overmapped_sequences: Set[str] = set()
    if os.path.exists(overmapped_path):
        try:
            with open(overmapped_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.startswith(">"):
                        continue
                    qname = line[1:].strip().split()[0]
                    seq = qname_to_seq.get(qname)
                    if seq:
                        overmapped_sequences.add(seq)
        except OSError as exc:
            return {"error": f"off_target_overflow_receipt_read_failed: {exc}"}

    junction_hits, junction_summary = _collect_junction_off_targets(
        unique_seqs,
        species_key,
        target_gene_id,
        **({"max_mismatches": mismatch_budget} if mismatch_budget else {}),
    )
    if junction_hits:
        for seq, hits in junction_hits.items():
            if not hits:
                continue
            seq_bucket = seq_hits.setdefault(
                seq, {"transcripts": set(), "gene_ids": set(), "gene_names": set()}
            )
            seq_bucket["transcripts"].update(hits.get("transcripts", set()))
            seq_bucket["gene_ids"].update(hits.get("gene_ids", set()))
            seq_bucket["gene_names"].update(hits.get("gene_names", set()))
            if mismatch_budget:
                for mm, bucket in (hits.get("by_mismatch") or {}).items():
                    for kind in ("transcripts", "gene_ids", "gene_names"):
                        seq_bucket["by_mismatch"][mm][kind].update(bucket.get(kind, set()))

    columns = (tiles.get("schema") or {}).get("columns") or {}
    updated_rows: List[Dict[str, Any]] = []
    rows_with_hits = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        seq = str(
            row.get("Sequence")
            or row.get("sequence")
            or row.get("Seq")
            or row.get("seq")
            or ""
        ).upper()
        hits = seq_hits.get(seq)
        if not hits:
            updated_rows.append(row)
            continue
        # Every search replaces older identities, whose strand/mismatch scope
        # may differ. Empty current lists must also replace legacy aliases.
        gene_ids, gene_names, transcripts = [sorted(hits[k]) for k in ("gene_ids", "gene_names", "transcripts")]
        bins = hits.get("by_mismatch") or {"0": hits}
        row["off_target_observed_gene_ids_by_mismatch"] = {
            f"{mm}mm": sorted(bucket["gene_ids"]) for mm, bucket in bins.items()}
        row["off_target_observed_genes_by_mismatch"] = {
            f"{mm}mm": sorted(bucket["gene_names"]) for mm, bucket in bins.items()}
        row["off_target_unclassified_alignments"] = seq in unclassified_queries
        row["Off_target_transcript_ids"] = transcripts
        row["Off_target_gene_ids"] = gene_ids
        row["Off_target_genes"] = gene_names
        for alias, values in (("off_target_transcript_ids", transcripts),
                              ("off_target_gene_ids", gene_ids), ("off_target_genes", gene_names)):
            if alias in row:
                row[alias] = list(values)
        row["off_target_transcript_count"] = len(transcripts)
        row["off_target_gene_count"] = len(gene_ids)
        row["Times_mapped_off_target_genes"] = len(gene_ids)
        row["off_target_mapping_capped"] = seq in overmapped_sequences
        row["off_target_mapping_count_lower_bound"] = None
        if seq in overmapped_sequences:
            row["off_target_mapping_count_lower_bound"] = mapper_alignment_cap + 1
            row["off_target_mapping_capped"] = True
        row["off_target_reference_coverage"] = (junction_hits.get(seq) or {}).get("reference_coverage")
        reasons = reference_incomplete_reasons(junction_summary, seq, row["off_target_reference_coverage"])
        if seq in overmapped_sequences:
            reasons.append("alignment_limit_exceeded")
        if seq in unclassified_queries:
            reasons.append("alignment_assignment_incomplete")
        row["off_target_incomplete_reasons"] = reasons
        row["off_target_query_sequence"] = seq
        annotate_mismatch_bins(row, mismatch_budget, bool(reasons))
        if transcripts or gene_ids or gene_names:
            rows_with_hits += 1
        updated_rows.append(row)

    columns.setdefault("Off_target_transcript_ids", "string")
    columns.setdefault("Off_target_gene_ids", "string")
    columns.setdefault("Off_target_genes", "string")
    columns.setdefault("off_target_transcript_count", "number")
    columns.setdefault("off_target_gene_count", "number")
    columns.setdefault("Times_mapped_off_target_genes", "number")
    columns.setdefault("off_target_mapping_count_lower_bound", "number")
    columns.setdefault("off_target_mapping_capped", "boolean")
    columns["off_target_observed_gene_ids_by_mismatch"] = "object"
    columns["off_target_observed_genes_by_mismatch"] = "object"
    columns["Off_target_mismatch_budget"] = "integer"
    columns["off_target_unclassified_alignments"] = "boolean"
    columns["off_target_count_status"] = "string"
    columns["off_target_search_status"] = "string"
    columns["off_target_reference_coverage"] = "object"
    columns["off_target_incomplete_reasons"] = "array"
    columns["off_target_observed_gene_count"] = "number"
    for mm in (0, 1, 2, 3):
        columns[f"Off_target_{'exact' if mm == 0 else str(mm) + 'mm'}_count"] = "number"
    columns["Off_target_gene_ids_by_mismatch"] = "object"
    columns["Off_target_genes_by_mismatch"] = "object"
    tiles["rows"] = updated_rows
    tiles.setdefault("schema", {})["columns"] = columns

    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"off_target_json_write_failed: {exc}"}

    return {
        "queries": len(unique_seqs),
        "alignments": total_alignments,
        "rows": len(updated_rows),
        "rows_with_hits": rows_with_hits,
        "requested_max_binding_sites": requested_limit,
        "mapper_alignment_cap": mapper_alignment_cap,
        "overmapped_queries": len(overmapped_sequences),
        "mismatch_budget": mismatch_budget,
        "unclassified_query_count": len(unclassified_queries),
        "junction_mapping": junction_summary,
        "search_provenance": {
            "species": species_key,
            "assembly": species_config.ensembl_assembly,
            "genomic_index": bowtie_index,
            "exon_annotation": os.fspath(species_config.gtf_path),
            "genomic_search": f"Bowtie ungapped alignments with up to {mismatch_budget} substitutions, all reported alignments up to mapper cap",
            "genomic_strand_policy": GENOMIC_TRANSCRIPT_STRAND_POLICY,
            "junction_search": (
                "annotated transcript exon junctions from genome FASTA and GTF"
                if not junction_summary.get("error") else "unavailable"
            ),
            "junction_reference_fasta": (
                os.fspath(species_config.genome_fasta)
                if not junction_summary.get("error") else None
            ),
            "supplemental_transcript_reference": junction_summary.get("supplemental_transcript_reference"),
            "target_gene_excluded_from_off_target_counts": bool(target_gene_id),
        },
    }


def _select_design_program_isoform_label(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    program: Optional[Dict[str, Any]],
    iso_label_primary: Optional[str],
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return None
    if iso_label_primary and iso_label_primary in isoform_transcripts:
        default_label = iso_label_primary
    else:
        default_label = next(iter(isoform_transcripts.keys()), None)
    if not isinstance(program, dict):
        return default_label

    from aso_agents.gapmer_selectivity import resolve_catalog_label
    reference = str(program.get('transcript_id') or '').strip()
    if reference:
        return resolve_catalog_label(reference, isoform_transcripts, isoform_transcripts)
    cohort = program.get('transcript_ids')
    if isinstance(cohort, list) and cohort:
        labels = []
        goal = structured_goal or {}
        primary_species = normalize_species(goal.get('species')) if goal.get('species') else None
        for value in cohort:
            label = resolve_catalog_label(value, isoform_transcripts, isoform_transcripts)
            if label is not None:
                labels.append(label)
                continue
            # A resolved reference in another declared species is enforced by
            # cross-species sequence matching, not looked up in the anchor
            # species' transcript catalog. Unknown/same-species references
            # remain unresolved; accession prefixes are not species evidence.
            secondary = []
            for species, target in (goal.get('cross_species_targets') or {}).items():
                if not isinstance(target, dict) or target.get('status') != 'resolved':
                    continue
                if not primary_species or normalize_species(species) == primary_species:
                    continue
                evidence = target.get('reference_evidence') or []
                if value in (target.get('transcript_ids') or []) and any(
                        value in {record.get('id'), record.get('versioned_id')}
                        and normalize_species(record.get('species') or species) == normalize_species(species)
                        for record in evidence if isinstance(record, dict)):
                    secondary.append(species)
            if len(secondary) != 1:
                return None
        return default_label if default_label in labels else labels[0] if labels else None

    explicit_label = str(program.get("isoform_label") or "").strip()
    if explicit_label and explicit_label in isoform_transcripts:
        return explicit_label

    text = program_rules._design_program_text(program)
    if not text:
        return default_label

    def _match_any(needles: Tuple[str, ...]) -> Optional[str]:
        for label in isoform_transcripts.keys():
            label_text = str(label).strip().lower()
            if any(needle in label_text for needle in needles):
                return str(label)
        return None

    if any(token in text for token in ("skipped", "exon-skipped", "delta", "δ", "excluded")):
        matched = _match_any(("skipped", "delta", "Δ", "excluded"))
        if matched:
            return matched
    if any(token in text for token in ("included", "inclusion", "full-length")):
        matched = _match_any(("included", "full-length", "canonical"))
        if matched:
            return matched
    return default_label


def _design_program_cdna_span(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label: Optional[str],
) -> Optional[Tuple[str, int, str]]:
    if not isinstance(isoform_transcripts, dict) or not iso_label:
        return None
    entry = isoform_transcripts.get(iso_label)
    if not isinstance(entry, dict):
        return None
    exons_tx = _ensure_cdna_positions(entry.get("exons_tx") or [])
    if not exons_tx:
        return None
    cdna_end = 0
    for exon in exons_tx:
        if not isinstance(exon, dict):
            continue
        try:
            exon_end = int(exon.get("cdna_end") or 0)
        except Exception:
            exon_end = 0
        if exon_end > cdna_end:
            cdna_end = exon_end
    if cdna_end <= 0:
        return None
    chrom = str(entry.get("transcript_id") or entry.get("id") or iso_label).strip() or str(iso_label)
    strand = "+" if str(entry.get("strand") or "").strip() not in {"-", "-1"} else "-"
    return chrom, int(cdna_end), strand


def _design_program_goal_copy(
    structured_goal: Dict[str, Any],
    program: Dict[str, Any],
) -> Dict[str, Any]:
    goal_for_program = deepcopy(structured_goal)
    profiles = structured_goal.get("chemistry_profiles")
    if (isinstance(profiles, dict) and "goal_chemistry_input" in profiles
            and structured_goal.get("chemistry") == profiles.get("goal_chemistry_summary")):
        if profiles["goal_chemistry_input"] is None:
            goal_for_program.pop("chemistry", None)
        else:
            goal_for_program["chemistry"] = deepcopy(profiles["goal_chemistry_input"])
    if program.get("chemistry_policy") == "leave_unspecified":
        goal_for_program.pop("chemistry", None)
    elif "chemistry" in program:
        goal_for_program.pop("chemistry_policy", None)
    for key in (
        "program_id",
        "label",
        "modality",
        "objective",
        "notes",
        "target_context",
        "oligoai_evaluation",
        "target_region",
        "intent",
        "desired_delta",
        "desired_effect",
        "length",
        "isoform_label",
        "transcript_id",
        "exon_label",
        "site_kind",
        "site_context",
        "focus_exons_only",
        "run_splice_eval",
        "run_splice_router",
        "chemistry",
        "chemistry_policy",
    ):
        if key in program:
            if key == "oligoai_evaluation":
                from aso_agents.oligoai import condition_options
                goal_for_program[key] = condition_options(structured_goal, program)
            else:
                goal_for_program[key] = deepcopy(program.get(key))
    flanks = program.get("flanks")
    if isinstance(flanks, dict) and flanks:
        goal_for_program["flanks"] = deepcopy(flanks)
    explicit_targets = program.get("explicit_splice_targets")
    if isinstance(explicit_targets, list) and explicit_targets:
        goal_for_program["explicit_splice_targets"] = deepcopy(explicit_targets)
    goal_for_program.pop("design_programs", None)
    return goal_for_program


def _build_program_target_region_rows(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    program: Dict[str, Any],
    *,
    output_level: str,
    iso_label_primary: Optional[str] = None,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    # A target feature can be stated once for a whole panel while individual
    # design programs vary length or chemistry. Keep an explicit per-program
    # feature authoritative, but inherit the panel feature when it is absent.
    target_region = (
        _normalize_target_region(program.get("target_region"))
        or _normalize_target_region(structured_goal.get("target_region"))
    )
    if not target_region and isinstance(program.get("flanks"), dict):
        # A named feature with an explicit flank window is a typed region,
        # even if intake omitted the redundant target_region field. Keep
        # multiple or conflicting feature scopes unresolved.
        features = {constraint.get("feature_name") for constraint in
                    _program_region_constraints(program)
                    if constraint.get("source_type") == "transcript_feature"
                    and constraint.get("operator") != "exclude"}
        if features in ({"start_codon"}, {"translation_start"}):
            target_region = "translation_start"
    if not target_region:
        return [], meta

    goal_for_program = _design_program_goal_copy(structured_goal, program)
    goal_for_program["target_region"] = target_region
    goal_for_program["isoform_transcripts"] = isoform_transcripts
    goal_for_program.pop("junction_gapmers", None)
    explicit_window = None
    if program.get('coordinate_space') == 'cdna' and ('start' in program or 'end' in program):
        convention = program.get('coordinate_convention')
        start, end = program.get('start'), program.get('end')
        if convention not in {'bed0_half_open', 'one_based_inclusive'} or type(start) is not int or type(end) is not int:
            return [], {'error': 'explicit_transcript_window_contract_incomplete'}
        start0 = start - (convention == 'one_based_inclusive')
        iso_label = _select_design_program_isoform_label(isoform_transcripts, program, iso_label_primary, structured_goal)
        entry = isoform_transcripts.get(iso_label) or {}
        length = sum(int(exon['end']) - int(exon['start']) + 1 for exon in entry.get('exons_tx') or [])
        if not (0 <= start0 < end <= length):
            return [], {'error': 'explicit_transcript_window_outside_resolved_reference'}
        explicit_window = _map_cdna_bed_rows_to_genomic([
            [entry.get('transcript_id') or iso_label, start0, end, program.get('label') or 'requested_window', 0,
             _strand_char(entry.get('strand'))]], entry, iso_label)
        # An absolute interval names a feature; its typed overlap policy decides
        # whether the oligo must fit inside it or may extend into flanking RNA.
        # Match by resolved geometry, never by label or request prose.
        def geometry(rows):
            return sorted((str(row[0]).removeprefix('chr'), int(row[1]), int(row[2])) for row in rows)
        matching_rules = []
        for constraint in _constraint_entries_for_scope(structured_goal, program=program):
            rows = _constraint_rows_in_output_space(structured_goal=structured_goal,
                constraint=constraint, output_space='genomic', base_rows=explicit_window,
                isoform_transcripts=isoform_transcripts, iso_label_primary=iso_label)
            if rows and geometry(rows) == geometry(explicit_window) and constraint.get('operator') != 'exclude':
                matching_rules.append(constraint)
        if matching_rules and all(rule.get('aso_overlap_requirement') in {'any_overlap','contains_feature'}
                                  for rule in matching_rules):
            tile_length = _coerce_positive_int(program.get('length')) or _derive_tile_length_from_goal(goal_for_program, goal_for_program.get('chemistry')) or 0
            padding = min(max(0, tile_length - (int(rule.get('minimum_overlap_bp') or 1)
                          if rule.get('aso_overlap_requirement') == 'any_overlap' else end-start0))
                          for rule in matching_rules)
            explicit_window = _map_cdna_bed_rows_to_genomic([
                [entry.get('transcript_id') or iso_label, max(0,start0-padding), min(length,end+padding),
                 program.get('label') or 'requested_window', 0, _strand_char(entry.get('strand'))]], entry, iso_label)
    recovered_window = None
    if target_region == "translation_start":
        flanks = goal_for_program.get("flanks")
        length = _coerce_positive_int(program.get("length"))
        up = _coerce_nonnegative_int(flanks.get("up")) if isinstance(flanks, dict) else None
        down = _coerce_nonnegative_int(flanks.get("down")) if isinstance(flanks, dict) else None
        # A model-supplied anchor narrower than the oligo cannot be tiled.
        # When no user-attested window or explicit region constraint exists,
        # apply the established translation-start default around the anchor.
        if (length and up is not None and down is not None and up + down + 1 < length
                and not structured_goal.get("target_window") and not program.get("target_window")
                and not structured_goal.get("region_constraints") and not program.get("region_constraints")):
            recovered_window = {"reason": "unattested_window_shorter_than_oligo",
                                "original_flanks": {"up": up, "down": down},
                                "minimum_oligo_length": length,
                                "effective_window": "translation_start_default"}
            goal_for_program.pop("flanks", None)
    genomic_rows: List[List[Any]] = []
    if target_region == "cds":
        genomic_rows = _build_cds_bed_rows(goal_for_program)
    elif target_region == "translation_start":
        genomic_rows = explicit_window if explicit_window is not None else _build_translation_start_bed_rows(goal_for_program)
    elif target_region == "utrs":
        genomic_rows = _build_utr_bed_rows(goal_for_program, "utr5") + _build_utr_bed_rows(goal_for_program, "utr3")
    elif target_region in {"utr3", "utr5"}:
        genomic_rows = _build_utr_bed_rows(goal_for_program, target_region)

    if explicit_window is not None and target_region != 'translation_start':
        genomic_rows = [[row[0], max(row[1], window[1]), min(row[2], window[2]), *row[3:]]
                        for row in genomic_rows for window in explicit_window
                        if str(row[0]).removeprefix('chr') == str(window[0]).removeprefix('chr')
                        and max(row[1], window[1]) < min(row[2], window[2])]

    if not genomic_rows:
        return [], meta

    meta = {
        "sources": ["program_target_region"],
        "target_region": target_region,
    }
    if explicit_window is not None:
        meta['explicit_transcript_window'] = {key:program[key] for key in ('coordinate_space', 'coordinate_convention', 'start', 'end')}
        meta['tile_overlap_requirement'] = 'full_containment'
    if recovered_window:
        meta["window_recovery"] = recovered_window
    if target_region in {"cds", "utr3", "utr5", "utrs"}:
        # A site restricted to an annotated transcript feature must fit in
        # that feature; merely touching its boundary is not sufficient.
        meta["tile_overlap_requirement"] = "full_containment"
    label = str(program.get("label") or program.get("objective") or program.get("program_id") or "program_target").strip()
    genomic_rows = program_rules._relabel_region_rows(genomic_rows, label)
    if output_level == "genomic":
        return genomic_rows, meta

    iso_label = _select_design_program_isoform_label(isoform_transcripts, program, iso_label_primary, structured_goal)
    if not iso_label or iso_label not in isoform_transcripts:
        return [], meta
    cdna_rows = _map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label], iso_label)
    if cdna_rows:
        meta["isoform_label"] = iso_label
        return program_rules._relabel_region_rows(cdna_rows, label), meta
    return [], meta


def _design_program_window_flanks(program: Dict[str, Any], structured_goal: Dict[str, Any], default_bp: int = 200) -> Tuple[int, int]:
    for source in (program.get("flanks"), structured_goal.get("flanks")):
        if not isinstance(source, dict):
            continue
        up_val = _coerce_positive_int(source.get("up"))
        down_val = _coerce_positive_int(source.get("down"))
        if up_val is not None or down_val is not None:
            up_bp = up_val if up_val is not None else default_bp
            down_bp = down_val if down_val is not None else default_bp
            return max(1, up_bp), max(1, down_bp)
    return default_bp, default_bp


def _collect_program_splice_plan_entries(
    structured_goal: Dict[str, Any],
    program: Dict[str, Any],
) -> List[Dict[str, Any]]:
    splice_plan = structured_goal.get("splice_site_plan")
    if not isinstance(splice_plan, list):
        return []
    from aso_agents.intron_events import program_intron_sites
    intron_sites = program_intron_sites(program, structured_goal.get("isoform_transcripts") or {}, splice_plan)
    if intron_sites is not None:
        return intron_sites

    desired_site_kind = _normalize_design_program_site_kind(program.get("site_kind")) or "both"
    desired_exon = program.get("exon_label")
    if not isinstance(desired_exon, int) and isinstance(structured_goal.get("exon_label"), int):
        desired_exon = int(structured_goal.get("exon_label"))

    isoforms = structured_goal.get("isoform_transcripts") or {}
    references = [program.get("transcript_id"), program.get("isoform_label")]
    if not any(references):
        lock = structured_goal.get("transcript_lock") or {}
        if lock.get("kind") == "explicit_id":
            references = [lock.get("value")]
    has_reference = any(references)
    reference_labels = _declared_reference_isoform_labels(isoforms, *references)
    if has_reference and len(reference_labels) != 1:
        return []  # A missing or ambiguous reference cannot select another exon.
    from aso_agents.design_event_consistency import program_event_bindings
    bindings = program_event_bindings(structured_goal, program)
    if bindings:
        expected = {}
        for binding in bindings:
            for event in binding["candidates"]:
                if event["resolved_transcript_ordinal"] != binding["resolved_transcript_ordinal"]:
                    continue
                for kind in ("acceptor", "donor"):
                    if desired_site_kind != "both" and kind != desired_site_kind:
                        continue
                    key = (event["chrom"], event["strand"], kind, event[kind + "_1based"])
                    expected.setdefault(key, []).append(binding)
        result = []
        for entry in splice_plan:
            key = (entry.get("chrom"), _strand_char(entry.get("strand"), default="+"),
                   entry.get("site"), entry.get("position"))
            if key in expected:
                matched = expected[key]
                result.append({**entry, "requested_exon_label": matched[0]["requested_exon_label"],
                    "resolved_exon_ordinals": {b["catalog_label"]: b["resolved_transcript_ordinal"] for b in matched}})
        return result
    if not has_reference and len(isoforms) == 1:
        reference_labels = set(isoforms)
    resolved_exons = {
        label: _resolve_authoritative_transcript_exon_ordinal(isoforms[label], desired_exon, structured_goal)
        for label in reference_labels
    } if isinstance(desired_exon, int) else {}

    site_matches: List[Dict[str, Any]] = []
    exon_matches: List[Dict[str, Any]] = []
    direct_route_matches: List[Dict[str, Any]] = []
    for entry in splice_plan:
        if not isinstance(entry, dict):
            continue
        site_kind = str(entry.get("site") or "").strip().lower()
        if desired_site_kind != "both" and site_kind != desired_site_kind:
            continue
        entry_copy = dict(entry)
        site_matches.append(entry_copy)
        delta_direction = str(entry.get("delta_direction") or "").strip().lower()
        is_direct_route = (
            desired_site_kind in {"acceptor", "donor"}
            and delta_direction in {"increase", "decrease"}
            and not bool(entry.get("covers_all_isoforms"))
        )
        if is_direct_route:
            direct_route_matches.append(entry_copy)
        if isinstance(desired_exon, int):
            exon_indices = entry.get("exon_indices") if isinstance(entry.get("exon_indices"), dict) else {}
            if resolved_exons:
                if not any(exon_indices.get(label) == ordinal for label, ordinal in resolved_exons.items()):
                    continue
                entry_copy["requested_exon_label"] = desired_exon
                entry_copy["resolved_exon_ordinals"] = dict(resolved_exons)
                exon_matches.append(entry_copy)
                continue
            exon_values = [value for value in exon_indices.values() if isinstance(value, int)]
            entry_exon = entry.get("exon_index")
            if isinstance(entry_exon, int):
                exon_values.append(entry_exon)
            if desired_exon not in exon_values:
                continue
        exon_matches.append(entry_copy)
    if direct_route_matches:
        direct_exon_matches = [entry for entry in direct_route_matches if entry in exon_matches]
        if direct_exon_matches:
            return direct_exon_matches
        if desired_site_kind in {"acceptor", "donor"} and not resolved_exons:
            return direct_route_matches
    if isinstance(desired_exon, int):
        return exon_matches
    return site_matches


def _build_steric_program_site_window_rows(
    structured_goal: Dict[str, Any],
    program: Dict[str, Any],
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    plan_entries = _collect_program_splice_plan_entries(structured_goal, program)
    if not plan_entries:
        return [], {}

    label = str(program.get("label") or program.get("objective") or program.get("program_id") or "steric_program").strip()
    site_context = _normalize_design_program_site_context(program.get("site_context"))
    if not site_context:
        site_context = "site_window"

    site_kind = _normalize_design_program_site_kind(program.get("site_kind"))
    if not site_kind:
        site_kind = "both"

    up_bp, down_bp = _design_program_window_flanks(program, structured_goal)

    def _window_for_entry(entry: Dict[str, Any]) -> Optional[Tuple[int, int]]:
        from aso_agents.splice_site_geometry import splice_site_window
        return splice_site_window(
            entry.get("position"), _strand_char(entry.get("strand"), default="+"),
            str(entry.get("site") or "").strip().lower(), site_context, up_bp, down_bp,
        )

    rows: List[List[Any]] = []
    seen: Set[Tuple[str, int, int, str]] = set()
    site_labels: Set[str] = set()
    for entry in plan_entries:
        site_kind_entry = str(entry.get("site") or "").strip().lower()
        if site_kind != "both" and site_kind_entry != site_kind:
            continue
        chrom_raw = entry.get("chrom")
        chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
        chrom = chrom_norm or chrom_short or chrom_raw
        span = _window_for_entry(entry)
        if not chrom or span is None:
            continue
        span_start, span_end = span
        strand = _strand_char(entry.get("strand"), default="+")
        key = (str(chrom), span_start, span_end, site_kind_entry)
        if key in seen:
            continue
        seen.add(key)
        site_labels.add(site_kind_entry or "site")
        rows.append([str(chrom), span_start - 1, span_end, label, 0, strand])

    meta: Dict[str, Any] = {
        "sources": ["splice_site_window"],
        "site_context": site_context,
        "site_kind": site_kind,
    }
    if site_labels:
        meta["matched_sites"] = sorted(site_labels)
    if any(entry.get("resolved_exon_ordinals") for entry in plan_entries):
        meta["resolved_site_targets"] = [
            {key: deepcopy(entry[key]) for key in (
                "chrom", "position", "site", "strand", "requested_exon_label", "resolved_exon_ordinals",
            ) if key in entry}
            for entry in plan_entries
        ]
    if rows:
        return rows, meta
    return [], {}


def _build_steric_program_region_rows(
    structured_goal: Dict[str, Any],
    program: Dict[str, Any],
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    meta: Dict[str, Any] = {
        "program_id": str(program.get("program_id") or "").strip() or None,
        "label": str(program.get("label") or program.get("objective") or "steric_program").strip(),
        "sources": [],
    }
    if not isinstance(structured_goal, dict) or not isinstance(program, dict):
        return [], meta

    isoform_transcripts = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    if not isinstance(isoform_transcripts, dict):
        isoform_transcripts = {}
    target_rows, target_meta = _build_program_target_region_rows(
        structured_goal, isoform_transcripts, program, output_level='genomic')
    if target_rows or target_meta.get('error'):
        return target_rows, {**meta, **target_meta}

    program_goal = _design_program_goal_copy(structured_goal, program)
    if isinstance(program_goal.get("explicit_splice_targets"), list) and program_goal.get("explicit_splice_targets"):
        explicit_rows = _make_steric_bed_rows(program_goal)
        if explicit_rows:
            meta["sources"] = ["explicit_splice_targets"]
            return program_rules._relabel_region_rows(explicit_rows, meta["label"]), meta

    program_constraints = _program_region_constraints(program)
    if (
        program_constraints
        and _constraints_can_seed_without_base(program_constraints)
        and not program.get("target_region")
        and not program.get("region_rows")
    ):
        meta["sources"] = ["direct_region_constraints"]
        meta["direct_region_constraints_seed"] = True
        return [], meta

    splice_rows, splice_meta = _build_steric_program_site_window_rows(structured_goal, program)
    if splice_rows:
        meta.update(splice_meta)
        return program_rules._relabel_region_rows(splice_rows, meta["label"]), meta

    return [], meta


def _build_gapmer_program_region_rows(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
    program: Dict[str, Any],
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    meta: Dict[str, Any] = {
        "program_id": str(program.get("program_id") or "").strip() or None,
        "label": str(program.get("label") or program.get("objective") or "gapmer_program").strip(),
        "sources": [],
    }
    if not isinstance(structured_goal, dict) or not isinstance(program, dict) or not isoform_transcripts:
        return [], meta

    label = str(program.get("label") or program.get("objective") or program.get("program_id") or "gapmer_program").strip()
    iso_label = _select_design_program_isoform_label(isoform_transcripts, program, iso_label_primary, structured_goal)
    if iso_label:
        meta["isoform_label"] = iso_label

    from aso_agents.gapmer_selectivity import explicit_junction_region, exon_label_is_outcome_context
    junction = explicit_junction_region(structured_goal, program, isoform_transcripts, iso_label)
    if junction is not None:
        meta.update({key: value for key, value in junction.items() if key != "rows"})
        return junction.get("rows") or [], meta

    text = program_rules._design_program_text(program)
    exon_focus: Optional[int] = None
    for source in (
        program.get("exon_label"),
        program.get("target_exon"),
        program.get("exon_labels"),
        structured_goal.get("exon_label"),
        structured_goal.get("target_exon"),
        structured_goal.get("exon_labels"),
    ):
        values = source if isinstance(source, list) else [source]
        for value in values:
            exon_focus = _coerce_standard_exon_constraint_label(value)
            if exon_focus is not None:
                break
        if exon_focus is not None:
            break
    outcome_context = exon_label_is_outcome_context(structured_goal, program, isoform_transcripts, iso_label)
    if exon_focus is not None and outcome_context:
        meta['exon_scope'] = {'requested_exon_label': exon_focus, 'role': 'isoform_outcome_context',
            'interpretation': 'The outcome exon label does not restrict physical binding. '
                'Explicit junctions, features and region constraints retain their own scope.'}
    if (exon_focus is not None and not outcome_context and "junction" not in text
            and iso_label and iso_label in isoform_transcripts):
        _genomic_rows, cdna_rows, exon_summary = _build_exon_constraint_rows(
            constraint={"exon_label": exon_focus, "label": label},
            iso_label=iso_label,
            transcript_entry=isoform_transcripts.get(iso_label) or {},
        )
        if cdna_rows:
            meta["sources"] = ["program_exon"]
            meta["match_mode"] = "exon_overlap"
            meta["tile_overlap_requirement"] = "full_containment"
            meta["exon_label"] = exon_focus
            meta["exon_materialization"] = exon_summary
            return program_rules._relabel_region_rows(cdna_rows, label), meta

    target_region_rows, target_region_meta = _build_program_target_region_rows(
        structured_goal,
        isoform_transcripts,
        program,
        output_level="cdna",
        iso_label_primary=iso_label_primary,
    )
    if target_region_rows:
        meta.update(target_region_meta)
        return program_rules._relabel_region_rows(target_region_rows, label), meta

    if "junction" in text and not outcome_context:
        if not iso_label or iso_label not in isoform_transcripts:
            return [], meta
        entry = isoform_transcripts.get(iso_label) or {}
        exons_tx = _ensure_cdna_positions(entry.get("exons_tx") or [])
        exon_map: Dict[int, Dict[str, Any]] = {}
        for exon in exons_tx:
            if not isinstance(exon, dict):
                continue
            idx_raw = exon.get("index")
            try:
                idx_val = int(idx_raw)
            except Exception:
                continue
            exon_map[idx_val] = exon
        exon_focus = program.get("exon_label")
        if not isinstance(exon_focus, int) and isinstance(structured_goal.get("exon_label"), int):
            exon_focus = int(structured_goal.get("exon_label"))
        boundaries: List[int] = []
        if isinstance(exon_focus, int):
            if any(token in text for token in ("skipped", "exon-skipped", "delta", "δ", "excluded")):
                left_exon = exon_map.get(exon_focus - 1)
                right_exon = exon_map.get(exon_focus + 1)
                if isinstance(left_exon, dict) and isinstance(right_exon, dict):
                    boundary = left_exon.get("cdna_end")
                    if isinstance(boundary, int):
                        boundaries.append(boundary)
            if not boundaries:
                for left_idx, right_idx in ((exon_focus - 1, exon_focus), (exon_focus, exon_focus + 1)):
                    left_exon = exon_map.get(left_idx)
                    right_exon = exon_map.get(right_idx)
                    if not isinstance(left_exon, dict) or not isinstance(right_exon, dict):
                        continue
                    boundary = left_exon.get("cdna_end")
                    if isinstance(boundary, int):
                        boundaries.append(boundary)
        if boundaries:
            chrom = entry.get("transcript_id") or entry.get("id") or iso_label
            strand = "+" if str(entry.get("strand") or "").strip() not in {"-", "-1"} else "-"
            rows: List[List[Any]] = []
            seen: Set[Tuple[str, int, int]] = set()
            for boundary in boundaries:
                start0 = max(0, int(boundary) - 1)
                end_bp = int(boundary) + 1
                key = (str(chrom), start0, end_bp)
                if key in seen:
                    continue
                seen.add(key)
                rows.append([str(chrom), start0, end_bp, label, 0, strand])
            if rows:
                meta["sources"] = ["junction_overlap"]
                meta["match_mode"] = "boundary_overlap"
                return rows, meta

    cdna_span = _design_program_cdna_span(isoform_transcripts, iso_label)
    if cdna_span is not None:
        chrom, cdna_end, strand = cdna_span
        full_transcript_rows = [[str(chrom), 0, int(cdna_end), label, 0, strand]]
        meta["sources"] = ["full_transcript"]
        meta["match_mode"] = "full_transcript"
        return full_transcript_rows, meta

    return [], meta


def _ensure_cdna_positions(exons_tx: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not exons_tx:
        return []
    try:
        sorted_exons = sorted(exons_tx, key=lambda ex: int(ex.get("index") or 0))
    except Exception:
        sorted_exons = list(exons_tx)
    cdna_cursor = 1
    out: List[Dict[str, Any]] = []
    for exon in sorted_exons:
        if not isinstance(exon, dict):
            continue
        ex_copy = dict(exon)
        try:
            cdna_start = int(ex_copy.get("cdna_start")) if ex_copy.get("cdna_start") is not None else None
        except Exception:
            cdna_start = None
        try:
            cdna_end = int(ex_copy.get("cdna_end")) if ex_copy.get("cdna_end") is not None else None
        except Exception:
            cdna_end = None
        if cdna_start is None or cdna_end is None or cdna_start <= 0 or cdna_end < cdna_start:
            length = None
            try:
                start = int(ex_copy.get("start"))
                end = int(ex_copy.get("end"))
                length = abs(end - start) + 1
            except Exception:
                length = None
            if length is None:
                try:
                    length = int(ex_copy.get("length"))
                except Exception:
                    length = None
            if length is None or length <= 0:
                length = 0
            cdna_start = cdna_cursor
            cdna_end = cdna_start + length - 1 if length else cdna_start - 1
        ex_copy["cdna_start"] = cdna_start
        ex_copy["cdna_end"] = cdna_end
        if cdna_end and cdna_end >= cdna_cursor:
            cdna_cursor = cdna_end + 1
        out.append(ex_copy)
    return out


def _resolve_homopolymer_per_base_limits(structured_goal: Optional[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    if not isinstance(structured_goal, dict):
        return None
    if _allows_homopolymer_runs(structured_goal):
        return None

    # Priority: normalized parameter constraints, then raw constraints, then top-level hints.
    for key in ("parameter_constraints", "constraints"):
        block = structured_goal.get(key)
        if isinstance(block, dict):
            limits = get_homopolymer_per_base_limits(
                block,
                fallback_default=DEFAULT_HOMOPOLYMER_LIMIT,
            )
            if limits:
                return limits

    top_limits = get_homopolymer_per_base_limits(
        {
            "homopolymer_max_run": structured_goal.get("homopolymer_max_run"),
            "homopolymers": structured_goal.get("homopolymers"),
        },
        fallback_default=DEFAULT_HOMOPOLYMER_LIMIT,
    )
    return top_limits or None


def _map_cdna_range_to_genomic_segments(
    cdna_start: int,
    cdna_end: int,
    transcript_entry: Dict[str, Any],
) -> List[Tuple[str, int, int]]:
    if cdna_start > cdna_end:
        cdna_start, cdna_end = cdna_end, cdna_start
    exons_tx = _ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    if not exons_tx:
        return []
    chrom_raw = transcript_entry.get("chrom") or transcript_entry.get("metadata", {}).get("seq_region_name")
    if not chrom_raw and exons_tx:
        chrom_raw = exons_tx[0].get("seq_region_name")
    chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
    chrom = chrom_norm or chrom_short or chrom_raw
    if not chrom:
        return []
    strand_raw = transcript_entry.get("strand")
    strand_char = _strand_char(strand_raw, "+")

    segments: List[Tuple[str, int, int]] = []
    for exon in sorted(exons_tx, key=lambda ex: int(ex.get("cdna_start") or 0)):
        try:
            ex_cdna_start = int(exon.get("cdna_start"))
            ex_cdna_end = int(exon.get("cdna_end"))
            ex_gen_start = int(exon.get("start"))
            ex_gen_end = int(exon.get("end"))
        except Exception:
            continue
        overlap_start = max(cdna_start, ex_cdna_start)
        overlap_end = min(cdna_end, ex_cdna_end)
        if overlap_start > overlap_end:
            continue
        overlap_len = overlap_end - overlap_start + 1
        gen_lo = min(ex_gen_start, ex_gen_end)
        gen_hi = max(ex_gen_start, ex_gen_end)
        if strand_char == "+":
            g_start = gen_lo + (overlap_start - ex_cdna_start)
            g_end = g_start + overlap_len - 1
        else:
            g_end = gen_hi - (overlap_start - ex_cdna_start)
            g_start = g_end - overlap_len + 1
        if g_start > g_end:
            g_start, g_end = g_end, g_start
        segments.append((str(chrom), int(g_start), int(g_end)))
    return segments


def _continuous_genomic_span_from_segments(
    segments: List[Tuple[str, int, int]],
) -> Optional[Tuple[Optional[str], int, int, int]]:
    if not segments:
        return None
    chroms = [str(chrom) for chrom, _, _ in segments if str(chrom).strip()]
    span_chrom = chroms[0] if chroms and len(set(chroms)) == 1 else None
    starts = [int(start) for _, start, _ in segments]
    ends = [int(end) for _, _, end in segments]
    if not starts or not ends:
        return None
    span_start = min(starts)
    span_end = max(ends)
    if span_end < span_start:
        span_start, span_end = span_end, span_start
    span_length = (span_end - span_start) + 1
    return span_chrom, span_start, span_end, span_length


def _avg_bigwig_over_segments(
    bw: Any,
    segments: List[Tuple[str, int, int]],
) -> Optional[float]:
    """Mean annotated bases across 1-based inclusive transcript-aligned blocks."""
    total = 0.0
    count = 0
    for chrom, start, end in segments:
        if end < start:
            continue
        start0 = max(0, int(start) - 1)
        end0 = int(end)
        values = None

        def _fetch(cname: str) -> Optional[List[Any]]:
            try:
                return bw.values(cname, start0, end0)
            except Exception:
                return None

        values = _fetch(chrom)
        if values is None:
            if chrom.startswith("chr"):
                values = _fetch(chrom[3:])
            else:
                values = _fetch(f"chr{chrom}")
        if not values:
            continue
        for val in values:
            if val is None:
                continue
            try:
                num = float(val)
            except Exception:
                continue
            if math.isnan(num):
                continue
            total += num
            count += 1
    if count == 0:
        return None
    return total / float(count)


def _annotate_gapmer_conservation(
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Optional[Dict[str, Any]]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    try:
        import pyBigWig  # type: ignore
    except Exception as exc:
        return {"error": f"pybigwig_not_available: {exc}"}

    species_key = normalize_species(structured_goal.get("species"))
    species_cfg = get_species_config(species_key)
    if str(getattr(species_cfg, "conservation_mode", "available") or "available") == "disabled":
        return {
            "status": "disabled",
            "reason": "species_conservation_tracks_unavailable",
            "species": species_key,
        }
    phast_path = os.fspath(species_cfg.phastcons_path)
    phylop_path = os.fspath(species_cfg.phylop_path)
    if not os.path.exists(phast_path) or not os.path.exists(phylop_path):
        return {"error": "bigwig_missing", "phastcons": phast_path, "phylop": phylop_path}

    entry = None
    if iso_label_primary and iso_label_primary in isoform_transcripts:
        entry = isoform_transcripts.get(iso_label_primary)
    if entry is None:
        # fall back to first transcript or match by transcript_id
        id_map: Dict[str, Dict[str, Any]] = {}
        for label, payload in isoform_transcripts.items():
            tid = payload.get("transcript_id") or payload.get("id")
            if tid:
                id_map[str(tid)] = payload
        entry = isoform_transcripts.get(next(iter(isoform_transcripts.keys()), ""), None)

    if not isinstance(entry, dict):
        return {"error": "isoform_entry_missing"}

    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_load_failed: {exc}"}

    rows = tiles.get("rows") or []
    if not isinstance(rows, list) or not rows:
        return {"error": "tiles_json_empty"}

    try:
        phast_bw = pyBigWig.open(phast_path)
        phylop_bw = pyBigWig.open(phylop_path)
    except Exception as exc:
        return {"error": f"bigwig_open_failed: {exc}"}

    updated = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            cdna_start = int(row.get("Start"))
            cdna_end = int(row.get("End"))
        except Exception:
            continue
        segments = _map_cdna_range_to_genomic_segments(cdna_start, cdna_end, entry)
        if not segments:
            continue
        phast_avg = _avg_bigwig_over_segments(phast_bw, segments)
        phylop_avg = _avg_bigwig_over_segments(phylop_bw, segments)
        if phast_avg is not None:
            row["Phastcon"] = round(phast_avg, 4)
        if phylop_avg is not None:
            row["PhyloP"] = round(phylop_avg, 4)
        updated += 1

    phast_bw.close()
    phylop_bw.close()

    if updated == 0:
        return {"error": "no_rows_annotated"}

    schema = tiles.get("schema") or {}
    columns = schema.get("columns") or {}
    if "Phastcon" not in columns:
        columns["Phastcon"] = "number"
    if "PhyloP" not in columns:
        columns["PhyloP"] = "number"
    schema["columns"] = columns
    tiles["schema"] = schema

    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"tiles_json_write_failed: {exc}"}

    return {"annotated": updated, "phastcons": phast_path, "phylop": phylop_path}


def _cross_species_requested_species(structured_goal: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(structured_goal, dict):
        return []
    values: List[Any] = []
    raw_species = structured_goal.get("species")
    if isinstance(raw_species, list):
        values.extend(raw_species)
    elif raw_species not in (None, ""):
        values.append(raw_species)
    values.extend(item.get("species") for item in structured_goal.get("species_targets") or [] if isinstance(item, dict))
    constraints = structured_goal.get("constraints") if isinstance(structured_goal.get("constraints"), dict) else {}
    for source in (structured_goal, constraints):
        for field in (
            "cross_species_requirement",
            "cross_species_conservation",
            "cross_species_exact_match",
        ):
            cross = source.get(field)
            if isinstance(cross, dict):
                for key in (
                    "species",
                    "species_pair",
                    "species_set",
                    "organisms",
                    "reference_species",
                    "match_species",
                    "target_species",
                    "species_required_match",
                ):
                    value = cross.get(key)
                    if isinstance(value, list):
                        values.extend(value)
                    elif value not in (None, ""):
                        values.append(value)
            elif isinstance(cross, list):
                values.extend(cross)
        filters = source.get("filters") if isinstance(source.get("filters"), list) else []
        for filter_entry in filters:
            if not isinstance(filter_entry, dict):
                continue
            kind = str(filter_entry.get("kind") or "").strip().lower()
            if not kind.startswith("cross_species"):
                continue
            for key in (
                "species",
                "species_pair",
                "reference_species",
                "match_species",
                "target_species",
                "species_required_match",
            ):
                value = filter_entry.get(key)
                if isinstance(value, list):
                    values.extend(value)
                elif value not in (None, ""):
                    values.append(value)
    normalized: List[str] = []
    for value in values:
        species_key = normalize_requested_species(value)
        if species_key and species_key not in normalized:
            normalized.append(species_key)
    return normalized


def _resolve_cross_species_cdna_sequences(
    gene_symbol: str,
    species_key: str,
    *,
    gene_id: Optional[str] = None,
    canonical_only: bool = True,
    max_transcripts: int = 12,
    reference_records: Optional[Dict[str, Any]] = None,
    transcript_records: Optional[Dict[str, Dict[str, Any]]] = None,
    transcript_ids: Optional[List[str]] = None,
) -> Tuple[Dict[str, str], Optional[str]]:
    gene = str(gene_symbol or "").strip()
    if not gene:
        return {}, "gene_symbol_missing"
    try:
        listing = ({"transcripts": [{"id": tid} for tid in transcript_ids]} if transcript_ids else
                   list_transcripts(symbol=gene, species=species_key, gene_id=gene_id))
    except Exception as exc:
        return {}, f"list_transcripts_failed:{exc}"
    transcripts = listing.get("transcripts") if isinstance(listing, dict) else []
    if not isinstance(transcripts, list) or not transcripts:
        return {}, "no_transcripts_found"

    def _rank_transcript(entry: Dict[str, Any]) -> Tuple[int, int]:
        is_primary = bool(entry.get("is_mane_select") or entry.get("mane_select") or entry.get("is_canonical"))
        try:
            length = int(entry.get("length") or 0)
        except Exception:
            length = 0
        return (0 if is_primary else 1, -length)

    selected = sorted([entry for entry in transcripts if isinstance(entry, dict) and entry.get("id")], key=_rank_transcript)
    isoforms: Dict[str, Dict[str, Any]] = {}
    selected_entries = selected if transcript_ids else selected[:1] if canonical_only else selected[:max_transcripts]
    for entry in selected_entries:
        transcript_id = str(entry.get("id") or "").strip()
        if not transcript_id:
            continue
        try:
            structure = _fetch_transcript_structure(transcript_id)
        except Exception as exc:
            if transcript_ids:
                return {}, f"explicit_transcript_structure_unavailable:{exc}"
            continue
        if transcript_ids:
            from aso_agents.species_targets import reference_identity_error
            error = reference_identity_error(structure, transcript_id, species_key, gene_id)
            if error:
                return {}, error
        exons_tx = structure.get("exons_tx") if isinstance(structure, dict) else None
        if not exons_tx:
            if transcript_ids:
                return {}, "explicit_transcript_exons_unavailable"
            continue
        isoforms[transcript_id] = {
            "transcript_id": transcript_id,
            "metadata": resolved_transcript_metadata(structure, entry),
            "exons_tx": exons_tx,
            "chrom": structure.get("seq_region_name"),
            "strand": "+" if int(structure.get("strand", 1) or 1) == 1 else "-",
        }
    if not isoforms:
        return {}, "transcript_structures_unavailable"
    cdna_map = _build_isoform_cdna_sequences(isoforms, species_key)
    if transcript_ids and set(cdna_map) != set(transcript_ids):
        return {}, "explicit_transcript_sequence_scope_incomplete"
    if reference_records is not None:
        reference_records.update({key: deepcopy(isoforms[key].get("sequence_evidence") or {}) for key in cdna_map})
    if transcript_records is not None:
        transcript_records.update({key: deepcopy(isoforms[key]) for key in cdna_map})
    if not cdna_map:
        return {}, "cdna_sequence_build_failed"
    return cdna_map, None


def _normalize_cross_species_ortholog_candidates(raw: Any) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return candidates
    seen: Set[str] = set()
    for idx, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        gene_id = str(item.get("gene_id") or item.get("target_gene_id") or "").split(".", 1)[0].strip()
        if not gene_id or gene_id in seen:
            continue
        seen.add(gene_id)
        candidate = {
            "rank": item.get("rank") or idx,
            "species": item.get("species") or item.get("target_species"),
            "ensembl_species": item.get("ensembl_species"),
            "gene_id": gene_id,
            "gene_symbol": item.get("gene_symbol") or item.get("target_gene_symbol") or gene_id,
            "description": item.get("description"),
            "homology_type": item.get("homology_type"),
            "percent_identity": item.get("percent_identity"),
            "source_percent_identity": item.get("source_percent_identity"),
            "source_gene_id": item.get("source_gene_id"),
            "source_gene_symbol": item.get("source_gene_symbol"),
            "target_protein_id": item.get("target_protein_id"),
            "source_protein_id": item.get("source_protein_id"),
            "resolution_source": item.get("resolution_source") or "ensembl_homology",
        }
        candidates.append({key: value for key, value in candidate.items() if value not in (None, "", [])})
    return candidates


def _pending_cross_species_ortholog_confirmations_from_targets(
    targets: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    pending: List[Dict[str, Any]] = []
    for species_key, target in targets.items():
        if not isinstance(target, dict):
            continue
        if str(target.get("status") or "").strip().lower() != "ambiguous":
            continue
        candidates = _normalize_cross_species_ortholog_candidates(
            target.get("ortholog_candidates") or target.get("candidates")
        )
        pending.append(
            {
                "species": species_key,
                "source_gene_id": target.get("source_gene_id"),
                "source_gene_symbol": target.get("source_gene_symbol"),
                "selected_candidate": deepcopy(target.get("selected_candidate") or {}),
                "candidates": candidates,
                "ambiguity_reasons": [
                    str(item).strip()
                    for item in target.get("ambiguity_reasons") or []
                    if str(item).strip()
                ],
            }
        )
    return pending


def _resolve_cross_species_gene_targets(
    structured_goal: Dict[str, Any],
    species_keys: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Resolve species-specific target genes from structured cross-species scope."""
    from aso_agents.species_targets import explicit_targets, resolve_explicit_target
    existing = (
        structured_goal.get("cross_species_targets")
        if isinstance(structured_goal.get("cross_species_targets"), dict)
        else {}
    )
    if existing and not any(explicit_targets(structured_goal, key) for key in species_keys) and all(
        isinstance(existing.get(species_key), dict)
        and str((existing.get(species_key) or {}).get("status") or "").strip().lower()
        in {"resolved", "no_ortholog"}
        for species_key in species_keys
    ):
        return deepcopy(existing)
    raw_primary_species = structured_goal.get("species")
    if isinstance(raw_primary_species, list):
        raw_primary_species = next((item for item in raw_primary_species if item not in (None, "")), None)
    primary_species = normalize_species(raw_primary_species)
    primary_gene_id = str(structured_goal.get("gene_id") or "").split(".", 1)[0].strip()
    primary_symbol = str(structured_goal.get("gene_symbol") or "").strip()
    targets: Dict[str, Dict[str, Any]] = {}

    primary_explicit = resolve_explicit_target(
        structured_goal, primary_species, _fetch_transcript_structure, lookup_gene_by_id)
    if primary_explicit and primary_explicit.get("status") == "resolved":
        if primary_gene_id and primary_gene_id != primary_explicit.get("gene_id"):
            primary_explicit.update(status="error", error="explicit_primary_transcript_gene_conflicts_with_goal_gene")
        else:
            primary_gene_id = primary_explicit["gene_id"]
            primary_symbol = primary_explicit.get("gene_symbol") or primary_symbol
    if not primary_gene_id and primary_symbol and primary_explicit is None:
        resolved_primary = lookup_gene_id(primary_symbol, primary_species)
        if not resolved_primary.get("error"):
            primary_gene_id = str(resolved_primary.get("gene_id") or "").split(".", 1)[0].strip()

    for species_key in species_keys:
        existing_target = existing.get(species_key) if isinstance(existing.get(species_key), dict) else {}
        existing_status = str(existing_target.get("status") or "").strip().lower()
        requested = explicit_targets(structured_goal, species_key)
        if requested:
            if species_key == primary_species and primary_explicit is not None:
                targets[species_key] = deepcopy(primary_explicit)
                continue
            if (existing_target.get("resolution_source") == "explicit_species_reference"
                    and existing_target.get("requested_references") == requested
                    and existing_status == "resolved"):
                targets[species_key] = deepcopy(existing_target)
            else:
                targets[species_key] = resolve_explicit_target(
                    structured_goal, species_key, _fetch_transcript_structure, lookup_gene_by_id)
            continue

        if existing_status in {"resolved", "no_ortholog"} and (
            existing_target.get("user_confirmed")
            or existing_target.get("user_declined")
            or existing_target.get("resolution_source") == "user_clarification"
        ):
            targets[species_key] = deepcopy(existing_target)
            continue
        if species_key == primary_species:
            if not primary_gene_id:
                targets[species_key] = {
                    "status": "error",
                    "error": "primary_gene_id_unavailable",
                    "species": species_key,
                }
                continue
            metadata = lookup_gene_by_id(primary_gene_id)
            if metadata.get("error"):
                targets[species_key] = {
                    "status": "error",
                    "error": f"primary_gene_metadata_unavailable:{metadata.get('error')}",
                    "species": species_key,
                    "gene_id": primary_gene_id,
                }
                continue
            targets[species_key] = {
                "status": "resolved",
                "species": species_key,
                "gene_id": primary_gene_id,
                "gene_symbol": metadata.get("display_name") or primary_symbol,
                "resolution_source": "primary_goal_gene",
            }
            continue

        ortholog = resolve_ortholog_gene(primary_gene_id, species_key)
        status = str(ortholog.get("status") or "error").strip().lower()
        if status == "resolved":
            target_payload = {
                "status": "resolved",
                "species": species_key,
                "source_gene_id": ortholog.get("source_gene_id") or primary_gene_id,
                "source_gene_symbol": ortholog.get("source_gene_symbol") or primary_symbol,
                "gene_id": ortholog.get("target_gene_id"),
                "gene_symbol": ortholog.get("target_gene_symbol"),
                "homology_type": ortholog.get("homology_type"),
                "percent_identity": ortholog.get("percent_identity"),
                "source_percent_identity": ortholog.get("source_percent_identity"),
                "resolution_source": ortholog.get("resolution_source") or "ensembl_homology",
                "ortholog_candidates": _normalize_cross_species_ortholog_candidates(
                    ortholog.get("ortholog_candidates")
                ),
                "selected_candidate": deepcopy(ortholog.get("selected_candidate") or {}),
            }
            if ortholog.get("requires_clarification") or ortholog.get("ambiguous"):
                target_payload["status"] = "ambiguous"
                target_payload["ambiguity_reasons"] = [
                    str(item).strip()
                    for item in ortholog.get("ambiguity_reasons") or []
                    if str(item).strip()
                ]
                target_payload["requires_clarification"] = True
            targets[species_key] = {key: value for key, value in target_payload.items() if value not in (None, "", [])}
        elif status == "no_ortholog":
            targets[species_key] = {
                "status": "no_ortholog",
                "species": species_key,
                "resolution_source": ortholog.get("resolution_source") or "ensembl_homology",
            }
        else:
            # A homology-service outage need not prevent a request that names
            # the same gene in each requested species. Resolve the target gene
            # independently from that species' authoritative annotation. This
            # establishes gene identity for sequence comparison, but does not
            # claim that an unqueried homology relationship was verified.
            fallback = None
            error = str(ortholog.get("error") or "ortholog_resolution_failed")
            if primary_symbol and error.startswith("ortholog_lookup_failed:"):
                try:
                    candidate = lookup_gene_id(primary_symbol, species_key)
                    target_config = get_species_config(species_key)
                    assembly = str(candidate.get("assembly") or "").strip().lower()
                    accepted_assemblies = {
                        str(target_config.ensembl_assembly or "").lower(),
                        str(target_config.ucsc_build or "").lower(),
                    }
                    if (not candidate.get("error")
                            and str(candidate.get("display_name") or "").strip().casefold()
                            == primary_symbol.casefold()
                            and candidate.get("gene_id")
                            and str(candidate.get("ensembl_species") or "").strip().lower()
                            == target_config.ensembl_species.lower()
                            and assembly in accepted_assemblies):
                        fallback = {
                            "status": "resolved",
                            "species": species_key,
                            "source_gene_id": primary_gene_id,
                            "source_gene_symbol": primary_symbol,
                            "gene_id": candidate["gene_id"],
                            "gene_symbol": candidate["display_name"],
                            "assembly": candidate["assembly"],
                            "resolution_source": "independent_species_gene_annotation",
                            "gene_reference_source": candidate.get("resolution_source"),
                            "homology_status": "unverified_service_unavailable",
                            "homology_lookup_error": error,
                        }
                except Exception:
                    fallback = None
            targets[species_key] = fallback or {
                "status": "error",
                "species": species_key,
                "error": error,
            }
    pending = _pending_cross_species_ortholog_confirmations_from_targets(targets)
    if pending:
        structured_goal["pending_cross_species_ortholog_confirmations"] = deepcopy(pending)
    else:
        structured_goal.pop("pending_cross_species_ortholog_confirmations", None)
    return targets


def _exact_reference_placements(sequence: str, references: Dict[str, str], scope: str) -> List[Dict[str, Any]]:
    """Record all exact positions in the retrieved sequences, without inferring genomic loci."""
    placements: List[Dict[str, Any]] = []
    if not sequence:
        return placements
    for reference_id, reference_sequence in references.items():
        offset = reference_sequence.find(sequence)
        while offset >= 0:
            placements.append({
                "reference_id": reference_id,
                "start_1based": offset + 1,
                "end_1based": offset + len(sequence),
                "coordinate_scope": scope,
            })
            offset = reference_sequence.find(sequence, offset + 1)
    return placements


def _annotate_cdna_placement_genomic_context(
    placements: List[Dict[str, Any]],
    transcript_records: Dict[str, Dict[str, Any]],
    cdna_sequences: Dict[str, str],
) -> None:
    """Map an exact cDNA hit only through the exons of its searched reference."""
    for placement in placements:
        reference_id = placement.get("reference_id")
        entry = transcript_records.get(reference_id) or {}
        sequence = cdna_sequences.get(reference_id) or ""
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        exons = _ensure_cdna_positions(entry.get("exons_tx") or [])
        try:
            expected_length = sum(abs(int(exon["end"]) - int(exon["start"])) + 1 for exon in exons)
        except (KeyError, TypeError, ValueError):
            expected_length = 0
        if (not sequence or not exons or expected_length != len(sequence)
                or entry.get("strand") not in {"+", "-"}
                or not metadata.get("assembly_name")
                or (entry.get("sequence_evidence") or {}).get("method") != "reference_genome_exon_assembly"):
            placement["genomic_mapping_status"] = "reference_geometry_unavailable_or_inconsistent"
            continue
        start = int(placement["start_1based"])
        end = int(placement["end_1based"])
        segments = _map_cdna_range_to_genomic_segments(start, end, entry)
        if sum(segment_end - segment_start + 1 for _, segment_start, segment_end in segments) != end - start + 1:
            placement["genomic_mapping_status"] = "reference_geometry_unavailable_or_inconsistent"
            continue
        versioned_id = metadata.get("versioned_id") or entry.get("versioned_id")
        if not versioned_id and metadata.get("version") is not None:
            versioned_id = f"{str(reference_id).split('.', 1)[0]}.{metadata['version']}"
        placement.update({
            "genomic_mapping_status": "resolved_from_searched_transcript_exons",
            "transcript_versioned_id": versioned_id,
            "assembly": metadata.get("assembly_name"),
            "target_strand": entry.get("strand"),
            "exon_ordinals": [int(exon["index"]) for exon in exons
                               if exon.get("index") is not None
                               and max(start, int(exon["cdna_start"])) <= min(end, int(exon["cdna_end"]))],
            "genomic_segments_1based_inclusive": [
                {"chrom": chrom, "start": segment_start, "end": segment_end}
                for chrom, segment_start, segment_end in segments
            ],
            "reference_source": metadata.get("reference_source"),
            "sequence_source": (entry.get("sequence_evidence") or {}).get("method"),
        })


def _annotate_gapmer_cross_species_matches(
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    from aso_agents.pipeline_tools import _cross_species_required
    required = _cross_species_required(None, structured_goal)
    species_keys = _cross_species_requested_species(structured_goal)
    if len(species_keys) <= 1:
        return None
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return {"error": "tiles_json_missing"}
    gene = str(structured_goal.get("gene_symbol") or "").strip()
    if not gene:
        return {"error": "gene_symbol_missing", "requested_species": species_keys}
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_load_failed:{exc}", "requested_species": species_keys}
    rows = tiles.get("rows") if isinstance(tiles, dict) and isinstance(tiles.get("rows"), list) else []
    if not rows:
        return {"error": "tiles_json_empty", "requested_species": species_keys}

    targets = _resolve_cross_species_gene_targets(structured_goal, species_keys)
    structured_goal["cross_species_targets"] = deepcopy(targets)
    cdna_by_species: Dict[str, Dict[str, str]] = {}
    transcript_records_by_species: Dict[str, Dict[str, Dict[str, Any]]] = {}
    errors: Dict[str, str] = {}
    verified_no_ortholog: List[str] = []
    ambiguous_ortholog: List[str] = []
    try:
        sequence_resolution_attempts = max(
            1,
            min(5, int(os.environ.get("ASO_CROSS_SPECIES_SEQUENCE_RETRIES", "3"))),
        )
    except Exception:
        sequence_resolution_attempts = 3
    for species_key in species_keys:
        target = targets.get(species_key) if isinstance(targets.get(species_key), dict) else {}
        status = str(target.get("status") or "error").strip().lower()
        if status == "no_ortholog":
            verified_no_ortholog.append(species_key)
            continue
        if status == "ambiguous":
            ambiguous_ortholog.append(species_key)
            errors[species_key] = "cross_species_ortholog_selection_required"
            continue
        if status != "resolved":
            errors[species_key] = str(target.get("error") or "target_gene_resolution_failed")
            continue
        target_symbol = str(target.get("gene_symbol") or gene).strip()
        target_gene_id = str(target.get("gene_id") or "").strip() or None
        cdna_map: Dict[str, str] = {}
        error: Optional[str] = None
        for attempt in range(1, sequence_resolution_attempts + 1):
            transcript_records: Dict[str, Dict[str, Any]] = {}
            cdna_map, error = _resolve_cross_species_cdna_sequences(
                target_symbol,
                species_key,
                gene_id=target_gene_id,
                canonical_only=True,
                transcript_records=transcript_records,
                **({"transcript_ids": target["transcript_ids"]} if target.get("transcript_ids") else {}),
            )
            if cdna_map and not error:
                transcript_records_by_species[species_key] = transcript_records
                break
            if attempt < sequence_resolution_attempts:
                time.sleep(min(2.0, 0.5 * attempt))
        if error:
            errors[species_key] = error
        if cdna_map:
            cdna_by_species[species_key] = {label: seq.upper() for label, seq in cdna_map.items() if seq}
            target["resolved_transcript_ids"] = list(cdna_map)
            target["transcript_scope"] = "explicit_reference" if target.get("transcript_ids") else "canonical_or_most_supported"
            if not target.get("transcript_ids"):
                target["canonical_transcript_id"] = next(iter(cdna_map), None)
    structured_goal["cross_species_targets"] = deepcopy(targets)
    if not cdna_by_species and errors:
        return {
            "error": "no_cross_species_cdna_sequences",
            "requested_species": species_keys,
            "species_errors": errors,
            "species_status": {key: (targets.get(key) or {}).get("status") for key in species_keys},
            "verified_no_ortholog_species": verified_no_ortholog,
            "ambiguous_ortholog_species": ambiguous_ortholog,
        }

    annotated = 0
    passing = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        sequence = re.sub(
            r"[^ACGT]",
            "",
            str(row.get("Sequence") or row.get("sequence") or row.get("seq") or "").upper().replace("U", "T"),
        )
        if not sequence:
            continue
        species_matches: Dict[str, List[str]] = {}
        species_placements: Dict[str, List[Dict[str, Any]]] = {}
        missing_species: List[str] = []
        unavailable_species = [species_key for species_key in species_keys if species_key in errors]
        for species_key in species_keys:
            if species_key in errors or species_key in verified_no_ortholog:
                continue
            cdna_map = cdna_by_species.get(species_key) or {}
            hits = [label for label, cdna in cdna_map.items() if sequence in cdna]
            if hits:
                species_matches[species_key] = hits[:12]
                species_placements[species_key] = _exact_reference_placements(
                    sequence, {label: cdna_map[label] for label in hits[:12]}, "transcript_cdna"
                )
                _annotate_cdna_placement_genomic_context(
                    species_placements[species_key],
                    transcript_records_by_species.get(species_key) or {},
                    cdna_map,
                )
            else:
                missing_species.append(species_key)
        row["cross_species_required"] = required
        row["cross_species_method"] = "target_cdna_exact_sequence_search"
        row["cross_species_matches"] = species_matches
        row["cross_species_match_placements"] = species_placements
        if unavailable_species:
            row["cross_species_pass"] = None
            row["cross_species_unavailable_reason"] = "target_evidence_unavailable_in:" + ",".join(unavailable_species)
            row.pop("cross_species_missing_reason", None)
        elif verified_no_ortholog:
            row["cross_species_pass"] = False
            row["cross_species_missing_reason"] = "verified_no_ortholog_in:" + ",".join(verified_no_ortholog)
            row.pop("cross_species_unavailable_reason", None)
        else:
            row["cross_species_pass"] = not missing_species and all(
                species_key in species_matches for species_key in species_keys
            )
            row.pop("cross_species_unavailable_reason", None)
        if missing_species and not unavailable_species and not verified_no_ortholog:
            row["cross_species_missing_reason"] = "missing_exact_target_sequence_in:" + ",".join(missing_species)
        elif not unavailable_species and not verified_no_ortholog:
            row.pop("cross_species_missing_reason", None)
        if row.get("cross_species_pass") is True:
            passing += 1
        annotated += 1

    schema = tiles.get("schema") if isinstance(tiles.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns.setdefault("cross_species_required", "boolean")
    columns.setdefault("cross_species_method", "string")
    columns.setdefault("cross_species_matches", "object")
    columns.setdefault("cross_species_match_placements", "object")
    columns.setdefault("cross_species_pass", "boolean")
    columns.setdefault("cross_species_missing_reason", "string")
    columns.setdefault("cross_species_unavailable_reason", "string")
    schema["columns"] = columns
    tiles["schema"] = schema
    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {
            "error": f"tiles_json_write_failed:{exc}",
            "requested_species": species_keys,
            "annotated": annotated,
        }
    return {
        "requested_species": species_keys,
        "annotated": annotated,
        "passing": passing,
        "species_with_cdna": sorted(cdna_by_species.keys()),
        "species_errors": errors,
        "species_status": {key: (targets.get(key) or {}).get("status") for key in species_keys},
        "verified_no_ortholog_species": verified_no_ortholog,
        "ambiguous_ortholog_species": ambiguous_ortholog,
        "target_transcripts": {
            key: (targets.get(key) or {}).get("canonical_transcript_id")
            for key in species_keys
            if (targets.get(key) or {}).get("canonical_transcript_id")
        },
        "method": "target_cdna_exact_sequence_search",
    }


def _requested_cross_species_exon_labels(structured_goal: Dict[str, Any]) -> List[int]:
    """Collect explicit exon labels that bound a cross-species splice search."""
    labels: List[int] = []
    seen: Set[int] = set()

    def _add(value: Any) -> None:
        for label in _normalize_exon_label_collection(value):
            if label not in seen:
                seen.add(label)
                labels.append(label)

    for source in (
        structured_goal,
        structured_goal.get("constraints"),
    ):
        if not isinstance(source, dict):
            continue
        for key in ("exon_label", "exon_labels", "target_exon", "target_exons"):
            _add(source.get(key))
    for collection_key in (
        "design_programs",
        "splice_isoform_objectives",
        "explicit_splice_targets",
        "splice_site_plan",
    ):
        collection = structured_goal.get(collection_key)
        if not isinstance(collection, list):
            continue
        for entry in collection:
            if not isinstance(entry, dict):
                continue
            for key in (
                "exon_label",
                "exon_labels",
                "target_exon",
                "target_exons",
                "exon_index",
            ):
                _add(entry.get(key))
            exon_indices = entry.get("exon_indices")
            if isinstance(exon_indices, dict):
                _add(list(exon_indices.values()))
    return labels


def _cross_species_steric_window_flank(structured_goal: Dict[str, Any]) -> int:
    flank_values: List[int] = []
    sources: List[Any] = [structured_goal.get("flanks")]
    programs = structured_goal.get("design_programs")
    if isinstance(programs, list):
        sources.extend(entry.get("flanks") for entry in programs if isinstance(entry, dict))
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in ("up", "down", "upstream", "downstream"):
            value = _coerce_positive_int(source.get(key))
            if value is not None:
                flank_values.append(value)
    return max(flank_values) if flank_values else 200


def _resolve_cross_species_steric_sequences(
    gene_symbol: str,
    species_key: str,
    *,
    structured_goal: Dict[str, Any],
    gene_id: Optional[str] = None,
    transcript_ids: Optional[List[str]] = None,
) -> Tuple[Dict[str, str], Optional[str], Optional[str]]:
    """Resolve strand-oriented canonical gene or splice-window target sequences."""
    if transcript_ids and len(transcript_ids) > 1:
        combined = {}
        for tid in transcript_ids:
            sequences, error, method = _resolve_cross_species_steric_sequences(
                gene_symbol, species_key, structured_goal=structured_goal, gene_id=gene_id, transcript_ids=[tid])
            if error:
                return {}, error, None
            combined.update(sequences)
        return combined, None, method
    gene = str(gene_symbol or "").strip()
    if not gene:
        return {}, "gene_symbol_missing", None
    try:
        listing = ({"transcripts": [{"id": tid} for tid in transcript_ids]} if transcript_ids else
                   list_transcripts(symbol=gene, species=species_key, gene_id=gene_id))
    except Exception as exc:
        return {}, f"list_transcripts_failed:{exc}", None
    transcripts = listing.get("transcripts") if isinstance(listing, dict) else []
    if not isinstance(transcripts, list) or not transcripts:
        return {}, "no_transcripts_found", None

    def _rank_transcript(entry: Dict[str, Any]) -> Tuple[int, int]:
        is_primary = bool(entry.get("is_mane_select") or entry.get("mane_select") or entry.get("is_canonical"))
        try:
            length = int(entry.get("length") or 0)
        except Exception:
            length = 0
        return (0 if is_primary else 1, -length)

    selected = sorted(
        [entry for entry in transcripts if isinstance(entry, dict) and entry.get("id")],
        key=_rank_transcript,
    )
    if not selected:
        return {}, "canonical_transcript_unavailable", None
    transcript_id = str(selected[0].get("id") or "").strip()
    try:
        structure = _fetch_transcript_structure(transcript_id)
    except Exception as exc:
        return {}, f"transcript_structure_unavailable:{exc}", transcript_id
    if transcript_ids:
        from aso_agents.species_targets import reference_identity_error
        error = reference_identity_error(structure, transcript_id, species_key, gene_id)
        if error:
            return {}, error, transcript_id
    exons = structure.get("exons_tx") if isinstance(structure, dict) else []
    if not isinstance(exons, list) or not exons:
        return {}, "transcript_exons_unavailable", transcript_id

    chrom = str(structure.get("seq_region_name") or "").strip()
    if not chrom:
        chrom = str(next((exon.get("seq_region_name") for exon in exons if isinstance(exon, dict) and exon.get("seq_region_name")), "")).strip()
    if not chrom:
        return {}, "transcript_chromosome_unavailable", transcript_id
    strand = _strand_char(structure.get("strand"), "+")
    exon_labels = _requested_cross_species_exon_labels(structured_goal)
    splice_scoped = bool(exon_labels or _has_splice_objective_signal(structured_goal))
    flank = _cross_species_steric_window_flank(structured_goal)

    spans: List[Tuple[str, int, int]] = []
    if splice_scoped:
        requested = set(exon_labels)
        for exon in exons:
            if not isinstance(exon, dict):
                continue
            try:
                exon_index = int(exon.get("index"))
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                continue
            if requested and exon_index not in requested:
                continue
            spans.append((f"{transcript_id}:exon_{exon_index}_window", max(1, min(start, end) - flank), max(start, end) + flank))
        if requested and not spans:
            return {}, "requested_exon_not_found_in_canonical_transcript", transcript_id
    else:
        coordinates: List[int] = []
        for exon in exons:
            if not isinstance(exon, dict):
                continue
            try:
                coordinates.extend((int(exon.get("start")), int(exon.get("end"))))
            except Exception:
                continue
        if coordinates:
            spans.append((f"{transcript_id}:gene_locus", max(1, min(coordinates)), max(coordinates)))
    if not spans:
        return {}, "target_sequence_spans_unavailable", transcript_id

    from aso_agents.transcript_reference import transcript_reference
    try:
        binding = transcript_reference({"metadata": structure}, species_key)
    except ValueError as exc:
        return {}, str(exc), transcript_id
    fasta_path = Path(binding["genome_fasta"])
    if not fasta_path.exists():
        return {}, f"genome_reference_missing:{fasta_path}", transcript_id
    try:
        fasta = Fasta(os.fspath(fasta_path), rebuild=False)
    except Exception as exc:
        return {}, f"genome_reference_load_failed:{exc}", transcript_id
    chrom_candidates = [chrom, chrom[3:] if chrom.lower().startswith("chr") else f"chr{chrom}"]
    sequences: Dict[str, str] = {}
    for label, start, end in spans:
        raw_sequence: Optional[str] = None
        for chrom_name in dict.fromkeys(chrom_candidates):
            try:
                raw_sequence = str(fasta.get_seq(chrom_name, start, end).seq).upper()
                break
            except Exception:
                continue
        if not raw_sequence:
            continue
        if strand == "-":
            raw_sequence = str(Seq(raw_sequence).reverse_complement())
        sequences[label] = raw_sequence
    if not sequences:
        return {}, "target_sequence_fetch_failed", transcript_id
    method = "target_splice_window_exact_sequence_search" if splice_scoped else "target_gene_locus_exact_sequence_search"
    return sequences, None, method


def _annotate_steric_cross_species_matches(
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Annotate steric/splice candidates with exact matches in every target species."""
    from aso_agents.pipeline_tools import _cross_species_required
    required = _cross_species_required(None, structured_goal)
    species_keys = _cross_species_requested_species(structured_goal)
    if len(species_keys) <= 1:
        return None
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return {"error": "tiles_json_missing", "requested_species": species_keys}
    gene = str(structured_goal.get("gene_symbol") or "").strip()
    if not gene:
        return {"error": "gene_symbol_missing", "requested_species": species_keys}
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_load_failed:{exc}", "requested_species": species_keys}
    rows = tiles.get("rows") if isinstance(tiles, dict) and isinstance(tiles.get("rows"), list) else []

    targets = _resolve_cross_species_gene_targets(structured_goal, species_keys)
    sequences_by_species: Dict[str, Dict[str, str]] = {}
    errors: Dict[str, str] = {}
    methods: Set[str] = set()
    verified_no_ortholog: List[str] = []
    ambiguous_ortholog: List[str] = []
    for species_key in species_keys:
        target = targets.get(species_key) if isinstance(targets.get(species_key), dict) else {}
        status = str(target.get("status") or "error").strip().lower()
        if status == "no_ortholog":
            verified_no_ortholog.append(species_key)
            continue
        if status == "ambiguous":
            ambiguous_ortholog.append(species_key)
            errors[species_key] = "cross_species_ortholog_selection_required"
            continue
        if status != "resolved":
            errors[species_key] = str(target.get("error") or "target_gene_resolution_failed")
            continue
        target_sequences, error, method = _resolve_cross_species_steric_sequences(
            str(target.get("gene_symbol") or gene),
            species_key,
            structured_goal=structured_goal,
            gene_id=str(target.get("gene_id") or "").strip() or None,
            **({"transcript_ids": target["transcript_ids"]} if target.get("transcript_ids") else {}),
        )
        if error:
            errors[species_key] = error
        if target_sequences:
            sequences_by_species[species_key] = target_sequences
            target["resolved_transcript_ids"] = list(dict.fromkeys(label.split(":", 1)[0] for label in target_sequences))
            target["transcript_scope"] = "explicit_reference" if target.get("transcript_ids") else "canonical_or_most_supported"
            if not target.get("transcript_ids"):
                target["canonical_transcript_id"] = next(iter(target_sequences)).split(":", 1)[0]
        if method:
            methods.add(method)
    structured_goal["cross_species_targets"] = deepcopy(targets)

    method = sorted(methods)[0] if len(methods) == 1 else "target_genomic_context_exact_sequence_search"
    annotated = 0
    passing = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        sequence = re.sub(
            r"[^ACGT]",
            "",
            str(row.get("Sequence") or row.get("sequence") or row.get("seq") or "").upper().replace("U", "T"),
        )
        if not sequence:
            continue
        species_matches: Dict[str, List[str]] = {}
        species_placements: Dict[str, List[Dict[str, Any]]] = {}
        missing_species: List[str] = []
        unavailable_species = [species_key for species_key in species_keys if species_key in errors]
        for species_key in species_keys:
            if species_key in errors or species_key in verified_no_ortholog:
                continue
            hits = [
                label
                for label, target_sequence in (sequences_by_species.get(species_key) or {}).items()
                if sequence in target_sequence
            ]
            if hits:
                species_matches[species_key] = hits[:12]
                species_placements[species_key] = _exact_reference_placements(
                    sequence,
                    {label: (sequences_by_species.get(species_key) or {})[label] for label in hits[:12]},
                    "searched_steric_reference_sequence",
                )
            else:
                missing_species.append(species_key)
        row["cross_species_required"] = required
        row["cross_species_method"] = method
        row["cross_species_matches"] = species_matches
        row["cross_species_match_placements"] = species_placements
        if unavailable_species:
            row["cross_species_pass"] = None
            row["cross_species_unavailable_reason"] = "target_evidence_unavailable_in:" + ",".join(unavailable_species)
            row.pop("cross_species_missing_reason", None)
        elif verified_no_ortholog:
            row["cross_species_pass"] = False
            row["cross_species_missing_reason"] = "verified_no_ortholog_in:" + ",".join(verified_no_ortholog)
            row.pop("cross_species_unavailable_reason", None)
        else:
            row["cross_species_pass"] = not missing_species and all(
                species_key in species_matches for species_key in species_keys
            )
            row.pop("cross_species_unavailable_reason", None)
            if missing_species:
                row["cross_species_missing_reason"] = "missing_exact_target_sequence_in:" + ",".join(missing_species)
            else:
                row.pop("cross_species_missing_reason", None)
        if row.get("cross_species_pass") is True:
            passing += 1
        annotated += 1

    schema = tiles.get("schema") if isinstance(tiles.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns.update(
        {
            "cross_species_required": "boolean",
            "cross_species_method": "string",
            "cross_species_matches": "object",
            "cross_species_match_placements": "object",
            "cross_species_pass": "boolean",
            "cross_species_missing_reason": "string",
            "cross_species_unavailable_reason": "string",
        }
    )
    schema["columns"] = columns
    tiles["schema"] = schema
    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"tiles_json_write_failed:{exc}", "requested_species": species_keys}
    return {
        "requested_species": species_keys,
        "annotated": annotated,
        "passing": passing,
        "species_with_target_sequence": sorted(sequences_by_species),
        "species_errors": errors,
        "species_status": {key: (targets.get(key) or {}).get("status") for key in species_keys},
        "verified_no_ortholog_species": verified_no_ortholog,
        "ambiguous_ortholog_species": ambiguous_ortholog,
        "target_transcripts": {
            key: (targets.get(key) or {}).get("canonical_transcript_id")
            for key in species_keys
            if (targets.get(key) or {}).get("canonical_transcript_id")
        },
        "method": method,
    }


def _annotate_gapmer_genomic_coords(
    tiles_json_path: str,
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Optional[Dict[str, Any]]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return {"error": "isoform_transcripts_missing"}

    entry = None
    if iso_label_primary and iso_label_primary in isoform_transcripts:
        entry = isoform_transcripts.get(iso_label_primary)
    if entry is None:
        id_map: Dict[str, Dict[str, Any]] = {}
        for label, payload in isoform_transcripts.items():
            tid = payload.get("transcript_id") or payload.get("id")
            if tid:
                id_map[str(tid)] = payload
        entry = isoform_transcripts.get(next(iter(isoform_transcripts.keys()), ""), None)
    if not isinstance(entry, dict):
        return {"error": "isoform_entry_missing"}

    exons_tx = _ensure_cdna_positions(entry.get("exons_tx") or [])
    if not exons_tx:
        return {"error": "exons_tx_missing"}

    chrom_raw = entry.get("chrom") or entry.get("metadata", {}).get("seq_region_name")
    if not chrom_raw and exons_tx:
        chrom_raw = exons_tx[0].get("seq_region_name")
    chrom_short, chrom_norm = _normalize_chromosome_label(chrom_raw)
    chrom_default = chrom_norm or chrom_short or chrom_raw
    strand_char = _strand_char(entry.get("strand"), "+")

    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_load_failed: {exc}"}

    rows = tiles.get("rows") or []
    if not isinstance(rows, list) or not rows:
        return {"error": "tiles_json_empty"}

    try:
        exons_sorted = sorted(exons_tx, key=lambda ex: int(ex.get("cdna_start") or 0))
    except Exception:
        exons_sorted = list(exons_tx)

    def _segments_for_range(cdna_start: int, cdna_end: int) -> List[Tuple[str, int, int]]:
        if cdna_start > cdna_end:
            cdna_start, cdna_end = cdna_end, cdna_start
        segments: List[Tuple[str, int, int]] = []
        for exon in exons_sorted:
            if not isinstance(exon, dict):
                continue
            try:
                ex_cdna_start = int(exon.get("cdna_start"))
                ex_cdna_end = int(exon.get("cdna_end"))
                ex_gen_start = int(exon.get("start"))
                ex_gen_end = int(exon.get("end"))
            except Exception:
                continue
            overlap_start = max(cdna_start, ex_cdna_start)
            overlap_end = min(cdna_end, ex_cdna_end)
            if overlap_start > overlap_end:
                continue
            overlap_len = overlap_end - overlap_start + 1
            gen_lo = min(ex_gen_start, ex_gen_end)
            gen_hi = max(ex_gen_start, ex_gen_end)
            if strand_char == "+":
                g_start = gen_lo + (overlap_start - ex_cdna_start)
                g_end = g_start + overlap_len - 1
            else:
                g_end = gen_hi - (overlap_start - ex_cdna_start)
                g_start = g_end - overlap_len + 1
            if g_start > g_end:
                g_start, g_end = g_end, g_start
            exon_chrom_raw = exon.get("seq_region_name") or chrom_default
            exon_chrom_short, exon_chrom_norm = _normalize_chromosome_label(exon_chrom_raw)
            exon_chrom = exon_chrom_norm or exon_chrom_short or exon_chrom_raw or chrom_default
            if exon_chrom:
                segments.append((str(exon_chrom), int(g_start), int(g_end)))
        return segments

    updated = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            cdna_start = int(row.get("Start") or row.get("start"))
            cdna_end = int(row.get("End") or row.get("end"))
        except Exception:
            continue
        segments = _segments_for_range(cdna_start, cdna_end)
        if not segments:
            continue
        row["Genomic_chrom"] = segments[0][0]
        row["Genomic_start"] = segments[0][1]
        row["Genomic_end"] = segments[0][2]
        row["Genomic_strand"] = strand_char
        if len(segments) > 1:
            row["Genomic_chrom_2"] = segments[1][0]
            row["Genomic_start_2"] = segments[1][1]
            row["Genomic_end_2"] = segments[1][2]
        else:
            row["Genomic_chrom_2"] = None
            row["Genomic_start_2"] = None
            row["Genomic_end_2"] = None
        row["Genomic_segments"] = json.dumps(
            [{"chrom": c, "start": s, "end": e} for c, s, e in segments],
            ensure_ascii=True,
        )
        span = _continuous_genomic_span_from_segments(segments)
        if span is not None:
            span_chrom, span_start, span_end, span_length = span
            row["Genomic_span_chrom"] = span_chrom
            row["Genomic_span_start"] = span_start
            row["Genomic_span_end"] = span_end
            row["Genomic_span_length"] = span_length
        else:
            row["Genomic_span_chrom"] = None
            row["Genomic_span_start"] = None
            row["Genomic_span_end"] = None
            row["Genomic_span_length"] = None
        updated += 1

    if updated == 0:
        return {"error": "no_rows_annotated"}

    schema = tiles.get("schema") or {}
    columns = schema.get("columns") or {}
    columns.setdefault("Genomic_chrom", "string")
    columns.setdefault("Genomic_start", "integer")
    columns.setdefault("Genomic_end", "integer")
    columns.setdefault("Genomic_strand", "string")
    columns.setdefault("Genomic_chrom_2", "string")
    columns.setdefault("Genomic_start_2", "integer")
    columns.setdefault("Genomic_end_2", "integer")
    columns.setdefault("Genomic_segments", "string")
    columns.setdefault("Genomic_span_chrom", "string")
    columns.setdefault("Genomic_span_start", "integer")
    columns.setdefault("Genomic_span_end", "integer")
    columns.setdefault("Genomic_span_length", "integer")
    schema["columns"] = columns
    tiles["schema"] = schema

    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"tiles_json_write_failed: {exc}"}

    return {"annotated": updated}


def _strip_cdna_location_columns(tiles_json_path: str) -> Optional[Dict[str, Any]]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_load_failed: {exc}"}

    rows = tiles.get("rows") or []
    if not isinstance(rows, list) or not rows:
        return {"error": "tiles_json_empty"}

    removed = 0
    keys_to_drop = {"Chrom", "Start", "End", "Strand", "chrom", "start", "end", "strand"}
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in list(row.keys()):
            if key in keys_to_drop:
                row.pop(key, None)
                removed += 1

    schema = tiles.get("schema") or {}
    columns = schema.get("columns") or {}
    for key in list(columns.keys()):
        if key in keys_to_drop:
            columns.pop(key, None)
    schema["columns"] = columns
    tiles["schema"] = schema
    tiles["rows"] = rows

    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"tiles_json_write_failed: {exc}"}

    return {"removed": removed}


def _write_tiles_json_payload(
    rows: List[Dict[str, Any]],
    output_dir: str,
    table_name: str,
    notes: str,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    columns: Dict[str, str] = {}

    def _infer_type(value: Any) -> str:
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "number"
        return "string"

    for row in rows:
        if not isinstance(row, dict):
            continue
        for key, value in row.items():
            if key in columns:
                continue
            columns[key] = _infer_type(value)

    payload = {
        "schema": {
            "table": table_name,
            "primary_key": "id",
            "columns": columns,
            "notes": notes,
        },
        "rows": rows,
    }
    json_path = os.path.join(output_dir, "tiles.json")
    write_tile_table(json_path, payload)
    return {"json_path": json_path}


@lru_cache(maxsize=65536)
def _compute_rnafold_metrics(sequence: str) -> Tuple[Optional[bool], Optional[float], Optional[str]]:
    seq_text = str(sequence or "").strip().upper()
    if not seq_text:
        return None, None, None
    rna_seq = seq_text.replace("T", "U")
    if re.search(r"[^ACGUN]", rna_seq):
        return None, None, None

    structure: Optional[str] = None
    mfe_value: Optional[float] = None

    if _vienna_rna is not None:
        try:
            folded = _vienna_rna.fold_compound(rna_seq).mfe()
            if isinstance(folded, (list, tuple)) and len(folded) >= 2:
                structure = str(folded[0] or "").strip() or None
                if folded[1] is not None:
                    mfe_value = float(folded[1])
        except Exception:
            structure = None
            mfe_value = None

    if structure is None:
        try:
            proc = subprocess.run(
                ["RNAfold", "--noPS", "--noconv"],
                input=rna_seq + "\n",
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            output_lines = [line.strip() for line in str(proc.stdout or "").splitlines() if line.strip()]
            if len(output_lines) >= 2:
                match = re.match(r"^([().]+)(?:\s+\(([-+0-9.eE]+)\))?$", output_lines[-1])
                if match:
                    structure = match.group(1) or None
                    mfe_group = match.group(2)
                    if mfe_group is not None:
                        mfe_value = float(mfe_group)
        except Exception:
            structure = None
            mfe_value = None

    no_secondary_structure: Optional[bool] = None
    if structure is not None:
        no_secondary_structure = "(" not in structure and ")" not in structure
    if mfe_value is not None:
        mfe_value = round(float(mfe_value), 4)
    return no_secondary_structure, mfe_value, structure


def _annotate_tile_row_with_rnafold(row: Dict[str, Any]) -> bool:
    if not isinstance(row, dict):
        return False
    sequence = str(
        row.get("Sequence")
        or row.get("sequence")
        or row.get("Seq")
        or row.get("seq")
        or ""
    ).strip()
    if not sequence:
        return False

    existing_no_struct = row.get("No_secondary_structure")
    existing_mfe = row.get("RNAfold_MFE")
    existing_structure = row.get("RNAfold_structure_dot_bracket")
    if existing_no_struct is not None and existing_mfe not in (None, "") and existing_structure not in (None, ""):
        return False

    no_secondary_structure, mfe_value, structure = _compute_rnafold_metrics(sequence)
    changed = False
    if row.get("No_secondary_structure") != no_secondary_structure:
        row["No_secondary_structure"] = no_secondary_structure
        changed = True
    if row.get("RNAfold_MFE") != mfe_value:
        row["RNAfold_MFE"] = mfe_value
        changed = True
    if row.get("RNAfold_structure_dot_bracket") != structure:
        row["RNAfold_structure_dot_bracket"] = structure
        changed = True
    return changed


def _annotate_tile_rows_with_rnafold(rows: List[Dict[str, Any]]) -> int:
    annotated = 0
    for row in rows:
        if _annotate_tile_row_with_rnafold(row):
            annotated += 1
    return annotated


def _ensure_tiles_json_rnafold_annotations(tiles_json_path: str) -> Dict[str, Any]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return {"error": "tiles_json_missing"}
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_read_failed: {exc}"}

    rows = tiles.get("rows") or []
    if not isinstance(rows, list):
        return {"error": "tiles_json_rows_invalid"}

    annotated_rows = _annotate_tile_rows_with_rnafold([row for row in rows if isinstance(row, dict)])
    schema = tiles.get("schema") or {}
    columns = schema.get("columns") or {}
    if not isinstance(columns, dict):
        columns = {}
    columns["No_secondary_structure"] = "boolean"
    columns["RNAfold_MFE"] = "number"
    columns["RNAfold_structure_dot_bracket"] = "string"
    schema["columns"] = columns
    tiles["schema"] = schema
    tiles["rows"] = rows

    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"tiles_json_write_failed: {exc}"}

    return {
        "path": tiles_json_path,
        "row_count": len(rows),
        "annotated_rows": annotated_rows,
    }


def _patient_variant_cdna_projection(
    structured_goal: Dict[str, Any],
    transcript_entry: Dict[str, Any],
    iso_label: str,
    wildtype_cdna: str,
) -> Optional[Dict[str, Any]]:
    patient_variant = structured_goal.get("patient_variant")
    if not isinstance(patient_variant, dict):
        return None
    _normalize_patient_variant_allele_orientation(patient_variant)
    resolution = patient_variant.get("resolution")
    if not isinstance(resolution, dict) or resolution.get("status") != "resolved":
        return {"error": "patient_variant_not_resolved"}

    transcript_id = str(
        transcript_entry.get("transcript_id")
        or transcript_entry.get("id")
        or iso_label
        or ""
    ).strip().split(".", 1)[0]
    evidence_by_transcript = patient_variant.get("transcript_consequences")
    evidence_by_transcript = (
        evidence_by_transcript
        if isinstance(evidence_by_transcript, dict)
        else {}
    )
    evidence = evidence_by_transcript.get(transcript_id)
    if not isinstance(evidence, dict):
        evidence = {}
        for evidence_id, candidate in evidence_by_transcript.items():
            if (
                str(evidence_id or "").strip().split(".", 1)[0] == transcript_id
                and isinstance(candidate, dict)
            ):
                evidence = candidate
                break

    cdna_position = _coerce_positive_int(evidence.get("cdna_start"))
    if cdna_position is None:
        chrom = patient_variant.get("chr")
        genomic_position = _coerce_positive_int(patient_variant.get("pos"))
        if chrom and genomic_position is not None:
            mapped_rows = _map_genomic_bed_rows_to_cdna(
                [[chrom, genomic_position - 1, genomic_position, "patient_variant", 0, "+"]],
                transcript_entry,
                iso_label,
            )
            if mapped_rows:
                cdna_position = _coerce_positive_int(int(mapped_rows[0][1]) + 1)
    if cdna_position is None or cdna_position > len(wildtype_cdna):
        return {
            "error": "patient_variant_not_present_in_selected_transcript",
            "transcript_id": transcript_id,
        }

    ref = str(patient_variant.get("ref") or "").strip().upper()
    alt = str(patient_variant.get("alt") or "").strip().upper()
    notation_kind = _hgvs_coordinate_kind(patient_variant.get("notation"))
    allele_orientation = (
        "transcript"
        if notation_kind == "cdna"
        else "genomic"
        if notation_kind == "genomic"
        else str(patient_variant.get("allele_orientation") or "").strip().lower()
    )
    if allele_orientation == "genomic":
        strand_value = evidence.get("strand")
        if strand_value is None:
            strand_value = transcript_entry.get("strand")
        if str(strand_value).strip() in {"-", "-1"}:
            ref = str(Seq(ref).complement()) if ref else ""
            alt = str(Seq(alt).complement()) if alt else ""
    if len(ref) != 1 or len(alt) != 1:
        return {"error": "patient_variant_requires_single_nucleotide_alleles"}

    observed_ref = wildtype_cdna[cdna_position - 1 : cdna_position].upper()
    if observed_ref != ref:
        return {
            "error": "patient_variant_reference_mismatch_in_selected_transcript",
            "transcript_id": transcript_id,
            "cdna_position": cdna_position,
            "expected_reference_allele": ref,
            "observed_reference_allele": observed_ref,
        }

    mutant_cdna = (
        wildtype_cdna[: cdna_position - 1]
        + alt
        + wildtype_cdna[cdna_position:]
    )
    return {
        "status": "resolved",
        "transcript_id": transcript_id,
        "cdna_position": cdna_position,
        "wildtype_allele": ref,
        "mutant_allele": alt,
        "wildtype_cdna": wildtype_cdna,
        "mutant_cdna": mutant_cdna,
        "source": "ensembl_vep_validated_patient_variant",
    }


def _build_cdna_gapmer_tiles(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
    all_transcripts_full: Optional[Dict[str, Dict[str, Any]]],
    run_dir: str,
) -> Dict[str, Any]:
    """Generate sliding-window gapmer tiles across a spliced cDNA sequence."""
    if not isoform_transcripts:
        return {"error": "isoform_transcripts_missing"}

    iso_label = iso_label_primary
    if not iso_label or iso_label not in isoform_transcripts:
        iso_label = next(iter(isoform_transcripts.keys()), None)
    if not iso_label or iso_label not in isoform_transcripts:
        return {"error": "primary_isoform_missing"}

    entry = isoform_transcripts.get(iso_label) or {}
    species = structured_goal.get("species") or "human"
    patient_fasta = _resolve_patient_reference_fasta(structured_goal)
    cdna_map = _build_isoform_cdna_sequences({iso_label: entry}, species, reference_fasta=patient_fasta)
    wildtype_cdna = cdna_map.get(iso_label)
    if not wildtype_cdna:
        return {"error": "cdna_sequence_missing"}
    variant_projection = _patient_variant_cdna_projection(
        structured_goal,
        entry,
        iso_label,
        wildtype_cdna,
    )
    if isinstance(variant_projection, dict) and variant_projection.get("error"):
        return {"error": str(variant_projection.get("error")), "variant_projection": variant_projection}
    cdna_seq = (
        str(variant_projection.get("mutant_cdna"))
        if isinstance(variant_projection, dict)
        else wildtype_cdna
    )
    seq_len = len(cdna_seq)

    tile_len = _derive_tile_length_from_goal(structured_goal, structured_goal.get("chemistry")) or 20
    if tile_len <= 0:
        return {"error": "tile_len_missing"}
    if seq_len < tile_len:
        return {"error": f"cdna_too_short: {seq_len} < {tile_len}"}
    chemistry = _resolve_gapmer_chemistry(structured_goal, tile_len=tile_len)

    cdna_source = all_transcripts_full if isinstance(all_transcripts_full, dict) and all_transcripts_full else isoform_transcripts
    cdna_map_all = _build_isoform_cdna_sequences(cdna_source, species, reference_fasta=patient_fasta)
    if isinstance(variant_projection, dict):
        cdna_map_all[iso_label] = cdna_seq
    kmer_index_by_len = _build_gapmer_kmer_index_by_len(cdna_map_all, [tile_len])
    k_index = kmer_index_by_len.get(tile_len, {})

    homopolymer_limits = _resolve_homopolymer_per_base_limits(structured_goal)
    chrom_val = entry.get("transcript_id") or entry.get("id") or iso_label
    strand_val = entry.get("strand")
    strand_char = "+" if str(strand_val) not in {"-", "-1"} else "-"

    rows: List[Dict[str, Any]] = []
    tile_idx = 0
    for start in range(1, seq_len - tile_len + 2):
        end = start + tile_len - 1
        variant_cdna_position = (
            _coerce_positive_int(variant_projection.get("cdna_position"))
            if isinstance(variant_projection, dict)
            else None
        )
        variant_overlap = bool(
            variant_cdna_position is not None
            and start <= variant_cdna_position <= end
        )
        allele_specific = (
            structured_goal.get("constraints", {}).get("allele_specific")
            if isinstance(structured_goal.get("constraints"), dict)
            and isinstance(structured_goal.get("constraints", {}).get("allele_specific"), dict)
            else {}
        )
        if (
            isinstance(variant_projection, dict)
            and allele_specific.get("require_variant_overlap") is True
            and not variant_overlap
        ):
            continue
        seq = cdna_seq[start - 1 : end]
        if len(seq) != tile_len:
            continue
        tile_idx += 1
        gc_fraction = (seq.count("G") + seq.count("C")) / float(tile_len) if tile_len else 0.0
        homo_ok = True
        idt, synthesis, chem_warning = _format_idt_and_synthesis(seq, chemistry)
        if homopolymer_limits:
            homo_ok = sequence_passes_homopolymer_limits(synthesis, homopolymer_limits)
        iso_labels = set()
        if k_index:
            iso_labels.update(k_index.get(seq, set()))
            rc_seq = str(Seq(seq).reverse_complement())
            iso_labels.update(k_index.get(rc_seq, set()))
        times_mapped = len(iso_labels) if k_index else None
        row = {
            "id": f"tile_{tile_idx}",
            "Name": f"{iso_label}_cdna{start}-{end}",
            "Chrom": str(chrom_val),
            "Start": int(start),
            "End": int(end),
            "Strand": strand_char,
            "Sequence": seq,
            "IDT": idt,
            "Synthesis": synthesis,
            "GC": round(gc_fraction, 4),
            "No_homopolymer": bool(homo_ok),
            "isoform_hit_count": times_mapped,
            "Times_mapped": times_mapped,
            "source": "gapmer_cdna",
            "coordinate_system": "1based_inclusive",
        }
        if isinstance(variant_projection, dict) and variant_overlap and variant_cdna_position is not None:
            wildtype_sequence = wildtype_cdna[start - 1 : end]
            wildtype_synthesis = str(Seq(wildtype_sequence).reverse_complement())
            target_variant_position = int(variant_cdna_position - start + 1)
            aso_variant_position = int(tile_len - target_variant_position + 1)
            row.update(
                {
                    "allele_specific": True,
                    "variant_cdna_position": int(variant_cdna_position),
                    "variant_position_in_target": target_variant_position,
                    "variant_position_in_aso": aso_variant_position,
                    "mutant_target_allele": variant_projection.get("mutant_allele"),
                    "wildtype_target_allele": variant_projection.get("wildtype_allele"),
                    "mutant_target_sequence": seq,
                    "wildtype_target_sequence": wildtype_sequence,
                    "mutant_aso_sequence": synthesis,
                    "wildtype_aso_sequence": wildtype_synthesis,
                    "wildtype_mismatch_count": sum(
                        1
                        for mutant_base, wildtype_base in zip(seq, wildtype_sequence)
                        if mutant_base != wildtype_base
                    ),
                    "variant_in_gap": _variant_in_chemistry_gap(chemistry, aso_variant_position),
                    "allele_specificity_basis": "variant-overlapping ASO with an explicit mutant-versus-wild-type mismatch",
                }
            )
        if chem_warning:
            row["chemistry_warning"] = chem_warning
        rows.append(row)

    if not rows:
        return {"error": "gapmer_cdna_tiles_empty"}
    _annotate_tile_rows_with_rnafold(rows)

    output_dir = str(canonical_run_path(run_dir, "gapmer_tiling"))
    notes = f"cDNA gapmer tiles for {iso_label} (length={tile_len})."
    json_payload = _write_tiles_json_payload(rows, output_dir, "gapmer_cdna_tiles", notes)
    result = {
        "json_path": json_payload.get("json_path"),
        "output_dir": output_dir,
        "tile_len": tile_len,
        "row_count": len(rows),
        "mode": "gapmer_cdna",
        "transcript_id": str(chrom_val),
        "cdna_length": seq_len,
    }
    if isinstance(variant_projection, dict):
        result["variant_projection"] = {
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
    return result


def _map_genomic_bed_rows_to_cdna(
    genomic_rows: List[List[Any]],
    transcript_entry: Dict[str, Any],
    iso_label: str,
) -> List[List[Any]]:
    if not genomic_rows or not isinstance(transcript_entry, dict):
        return []

    exons_tx = _ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    if not exons_tx:
        return []

    tx_chrom = transcript_entry.get("chrom") or transcript_entry.get("metadata", {}).get("seq_region_name")
    if not tx_chrom:
        return []

    def _strand_char(val: Any, default: str = "+") -> str:
        if isinstance(val, (int, float)):
            try:
                return "+" if int(val) >= 1 else "-"
            except Exception:
                return default
        text = str(val).strip() if val is not None else ""
        if text in {"+", "+1", "plus", "1"}:
            return "+"
        if text in {"-", "-1", "minus"}:
            return "-"
        return default

    def _chrom_aliases(chrom: Any) -> Set[str]:
        aliases: Set[str] = set()
        if chrom is None:
            return aliases
        chrom_str = str(chrom)
        aliases.add(chrom_str)
        short, pref = _normalize_chromosome_label(chrom_str)
        if short:
            aliases.add(str(short))
        if pref:
            aliases.add(str(pref))
        return aliases

    tx_aliases = _chrom_aliases(tx_chrom)
    strand_char = _strand_char(transcript_entry.get("strand") or transcript_entry.get("metadata", {}).get("strand"), "+")
    chrom_label = transcript_entry.get("transcript_id") or transcript_entry.get("id") or iso_label
    mapped_rows: List[List[Any]] = []

    for row in genomic_rows:
        if not isinstance(row, list) or len(row) < 3:
            continue
        row_chrom = row[0]
        if tx_aliases and not (tx_aliases & _chrom_aliases(row_chrom)):
            continue
        try:
            start0 = int(row[1])
            end = int(row[2])
        except Exception:
            continue
        if end <= start0:
            continue
        g_start = start0 + 1
        g_end = end
        label = row[3] if len(row) > 3 and row[3] else f"{iso_label}_region"
        score = row[4] if len(row) > 4 else 0

        for ex in exons_tx:
            try:
                exon_start = int(ex.get("start"))
                exon_end = int(ex.get("end"))
                cdna_start_exon = int(ex.get("cdna_start"))
            except Exception:
                continue
            exon_left = min(exon_start, exon_end)
            exon_right = max(exon_start, exon_end)
            if g_end < exon_left or g_start > exon_right:
                continue
            overlap_start = max(g_start, exon_left)
            overlap_end = min(g_end, exon_right)
            if overlap_end < overlap_start:
                continue
            if strand_char == "+":
                cdna_start = cdna_start_exon + (overlap_start - exon_left)
                cdna_end = cdna_start_exon + (overlap_end - exon_left)
            else:
                cdna_start = cdna_start_exon + (exon_right - overlap_end)
                cdna_end = cdna_start_exon + (exon_right - overlap_start)
            cdna_left = min(cdna_start, cdna_end)
            cdna_right = max(cdna_start, cdna_end)
            if cdna_right < cdna_left:
                continue
            start0_cdna = max(0, int(cdna_left) - 1)
            end_cdna = int(cdna_right)
            if end_cdna <= start0_cdna:
                continue
            mapped_rows.append([str(chrom_label), start0_cdna, end_cdna, str(label), score, strand_char])

    return mapped_rows


def _map_cdna_bed_rows_to_genomic(
    cdna_rows: List[List[Any]],
    transcript_entry: Dict[str, Any],
    iso_label: str,
) -> List[List[Any]]:
    if not cdna_rows or not isinstance(transcript_entry, dict):
        return []

    exons_tx = _ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    if not exons_tx:
        return []

    tx_chrom = transcript_entry.get("chrom") or transcript_entry.get("metadata", {}).get("seq_region_name")
    if not tx_chrom:
        return []

    def _strand_char(val: Any, default: str = "+") -> str:
        if isinstance(val, (int, float)):
            try:
                return "+" if int(val) >= 1 else "-"
            except Exception:
                return default
        text = str(val).strip() if val is not None else ""
        if text in {"+", "+1", "plus", "1"}:
            return "+"
        if text in {"-", "-1", "minus"}:
            return "-"
        return default

    strand_char = _strand_char(transcript_entry.get("strand") or transcript_entry.get("metadata", {}).get("strand"), "+")
    chrom_short, chrom_pref = _normalize_chromosome_label(tx_chrom)
    chrom_label = chrom_pref or chrom_short or str(tx_chrom)

    mapped_rows: List[List[Any]] = []
    seen_rows: Set[Tuple[str, int, int, str, Any, str]] = set()

    for row in cdna_rows:
        if not isinstance(row, list) or len(row) < 3:
            continue
        try:
            start0_cdna = int(row[1])
            end_cdna = int(row[2])
        except Exception:
            continue
        if end_cdna <= start0_cdna:
            continue
        cdna_start = start0_cdna + 1
        cdna_end = end_cdna
        label = row[3] if len(row) > 3 and row[3] else f"{iso_label}_region"
        score = row[4] if len(row) > 4 else 0

        for ex in exons_tx:
            try:
                exon_start = int(ex.get("start"))
                exon_end = int(ex.get("end"))
                exon_cdna_start = int(ex.get("cdna_start"))
                exon_cdna_end = int(ex.get("cdna_end"))
            except Exception:
                continue

            exon_cdna_left = min(exon_cdna_start, exon_cdna_end)
            exon_cdna_right = max(exon_cdna_start, exon_cdna_end)
            if cdna_end < exon_cdna_left or cdna_start > exon_cdna_right:
                continue

            overlap_cdna_start = max(cdna_start, exon_cdna_left)
            overlap_cdna_end = min(cdna_end, exon_cdna_right)
            if overlap_cdna_end < overlap_cdna_start:
                continue

            exon_left = min(exon_start, exon_end)
            exon_right = max(exon_start, exon_end)
            if strand_char == "+":
                g_start = exon_left + (overlap_cdna_start - exon_cdna_left)
                g_end = exon_left + (overlap_cdna_end - exon_cdna_left)
            else:
                g_start = exon_right - (overlap_cdna_end - exon_cdna_left)
                g_end = exon_right - (overlap_cdna_start - exon_cdna_left)

            g_left = min(g_start, g_end)
            g_right = max(g_start, g_end)
            start0_genomic = max(0, int(g_left) - 1)
            end_genomic = int(g_right)
            if end_genomic <= start0_genomic:
                continue

            key = (str(chrom_label), start0_genomic, end_genomic, str(label), score, strand_char)
            if key in seen_rows:
                continue
            seen_rows.add(key)
            mapped_rows.append([key[0], key[1], key[2], key[3], key[4], key[5]])

    return mapped_rows


def _build_mature_motif_projected_rows(
    structured_goal: Dict[str, Any],
) -> Tuple[List[List[Any]], List[List[Any]], Optional[Dict[str, Any]]]:
    request = _extract_motif_tiling_request(structured_goal)
    if not request or overlap_rules._normalize_motif_target_level(request.get("target_level")) != "mature_mrna":
        return [], [], None
    motifs_input = request.get("motifs_input") or request.get("motifs") or []
    motif_input_alphabet = request.get("motif_input_alphabet")

    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if not isinstance(isoform_transcripts, dict):
        isoform_transcripts = {}
    selected_iso = None
    if isoform_transcripts:
        _tx_id, selected_iso = _select_primary_transcript(
            {"isoform_transcripts": isoform_transcripts, "transcript_lock": structured_goal.get("transcript_lock")},
        )
        if not selected_iso or selected_iso not in isoform_transcripts:
            selected_iso = next(iter(isoform_transcripts.keys()), None)

    if not isoform_transcripts:
        gene = structured_goal.get("gene_symbol")
        species = normalize_species(structured_goal.get("species"))
        gene_id = structured_goal.get("gene_id")
        if not gene:
            return [], [], {
                "motifs": request.get("motifs") or [],
                "motifs_input": motifs_input,
                "motif_input_alphabet": motif_input_alphabet,
                "operator": request.get("operator") or "intersect",
                "strand_mode": request.get("strand_mode") or "transcribed",
                "max_hits": request.get("max_hits"),
                "target_level": "mature_mrna",
                "hit_count": 0,
                "source_regions": 0,
                "error": "motif_gene_symbol_missing",
            }

        transcript_id: Optional[str] = None
        transcript_lock = structured_goal.get("transcript_lock") if isinstance(structured_goal.get("transcript_lock"), dict) else None
        if isinstance(transcript_lock, dict):
            lock_value = transcript_lock.get("value")
            if lock_value:
                lock_text = str(lock_value).strip()
                match = re.search(r"(ENST\d+(?:\.\d+)?)", lock_text, re.IGNORECASE)
                transcript_id = match.group(1) if match else _normalize_transcript_id(lock_text)
        if not transcript_id:
            try:
                transcript_id = _pick_canonical_transcript_id(gene_symbol=gene, species=species, gene_id=gene_id)
            except Exception:
                transcript_id = None
        if not transcript_id:
            return [], [], {
                "motifs": request.get("motifs") or [],
                "motifs_input": motifs_input,
                "motif_input_alphabet": motif_input_alphabet,
                "operator": request.get("operator") or "intersect",
                "strand_mode": request.get("strand_mode") or "transcribed",
                "max_hits": request.get("max_hits"),
                "target_level": "mature_mrna",
                "hit_count": 0,
                "source_regions": 0,
                "error": "motif_transcript_unresolved",
            }
        try:
            structure = _fetch_transcript_structure(transcript_id)
        except Exception as exc:
            return [], [], {
                "motifs": request.get("motifs") or [],
                "motifs_input": motifs_input,
                "motif_input_alphabet": motif_input_alphabet,
                "operator": request.get("operator") or "intersect",
                "strand_mode": request.get("strand_mode") or "transcribed",
                "max_hits": request.get("max_hits"),
                "target_level": "mature_mrna",
                "hit_count": 0,
                "source_regions": 0,
                "error": f"motif_transcript_fetch_failed:{exc}",
            }

        strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
        isoform_transcripts = {
            transcript_id: {
                "transcript_id": transcript_id,
                "metadata": {
                    "id": transcript_id,
                    "seq_region_name": structure.get("seq_region_name"),
                    "strand": structure.get("strand"),
                    "is_canonical": True,
                },
                "sites": _extract_splice_sites(structure),
                "exons_tx": structure.get("exons_tx") or [],
                "chrom": structure.get("seq_region_name"),
                "strand": strand_char,
            }
        }
        selected_iso = transcript_id

    if not selected_iso or selected_iso not in isoform_transcripts:
        selected_iso = next(iter(isoform_transcripts.keys()), None)
    if not selected_iso or selected_iso not in isoform_transcripts:
        return [], [], None

    cdna_rows, summary = _build_motif_cdna_rows(structured_goal, isoform_transcripts, selected_iso)
    if not isinstance(summary, dict):
        summary = {}
    genomic_rows = _map_cdna_bed_rows_to_genomic(cdna_rows, isoform_transcripts[selected_iso], selected_iso)
    summary["projected_genomic_segments"] = len(genomic_rows)
    if cdna_rows and not genomic_rows:
        summary["projection_warning"] = "motif_cdna_hits_could_not_be_projected_to_genome"
    if "isoform_label" not in summary:
        summary["isoform_label"] = selected_iso
    return genomic_rows, cdna_rows, summary


def _goal_requests_explicit_site_localization(structured_goal: Dict[str, Any]) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    top_level_policy = program_rules._normalize_steric_targeting_policy(structured_goal.get("steric_targeting_policy"))
    top_level_intent = str(structured_goal.get("intent") or "").strip().lower()
    if top_level_policy == "explicit_user_region" and top_level_intent == "binding":
        if overlap_rules._raw_motif_tiling_request(structured_goal) or structured_goal.get("mirna_binding") or structured_goal.get("region_constraints"):
            return True
    for program in program_rules._iter_design_programs(structured_goal):
        if not isinstance(program, dict):
            continue
        program_policy = program_rules._normalize_steric_targeting_policy(
            program.get("targeting_policy") or program.get("steric_targeting_policy")
        )
        program_intent = str(program.get("intent") or "").strip().lower()
        if program_policy != "explicit_user_region" or program_intent != "binding":
            continue
        if program.get("region_constraints") or program.get("mirna_binding") or overlap_rules._raw_motif_tiling_request(structured_goal):
            return True
    return False


def _site_constraint_coordinate_clarification_payload(structured_goal: Dict[str, Any]) -> Optional[Dict[str, str]]:
    if not isinstance(structured_goal, dict):
        return None
    if overlap_rules._site_constraint_coordinates_required(structured_goal):
        label = str(
            structured_goal.get("goal_label")
            or structured_goal.get("objective")
            or structured_goal.get("gene_symbol")
            or "requested site"
        ).strip()
        return {
            "question": program_rules.SITE_COORDINATES_REQUIRED_QUESTION,
            "reason": "The requested site could not be represented as a supported motif or concrete region constraint.",
            "context": f"{label}: the site description is not localizable from the current structured request.",
        }

    if not _goal_requests_explicit_site_localization(structured_goal):
        return None
    materialized = structured_goal.get("materialized_region_constraints")
    if not isinstance(materialized, dict):
        return None

    entries: List[Dict[str, Any]] = []
    global_entries = materialized.get("global")
    if isinstance(global_entries, list):
        entries.extend(entry for entry in global_entries if isinstance(entry, dict))
    by_program = materialized.get("by_program")
    if isinstance(by_program, dict):
        for value in by_program.values():
            if isinstance(value, list):
                entries.extend(entry for entry in value if isinstance(entry, dict))

    issues: List[str] = []
    for entry in entries:
        source_type = str(entry.get("source_type") or "").strip()
        if source_type not in {"motif_tiling", "mirna_binding"}:
            continue
        summary = entry.get("materialization_summary") if isinstance(entry.get("materialization_summary"), dict) else {}
        cdna_summary = summary.get("cdna_summary") if isinstance(summary.get("cdna_summary"), dict) else {}
        genomic_summary = (
            summary.get("genomic_projection_summary")
            if isinstance(summary.get("genomic_projection_summary"), dict)
            else {}
        )
        row_count = int(entry.get("row_count") or 0)
        issue = (
            str(summary.get("error") or "").strip()
            or str(cdna_summary.get("error") or "").strip()
            or str(genomic_summary.get("error") or "").strip()
        )
        if row_count <= 0 or issue:
            issues.append(issue or f"no {source_type} rows were materialized")

    if not issues:
        return None

    label = str(
        structured_goal.get("goal_label")
        or structured_goal.get("objective")
        or structured_goal.get("gene_symbol")
        or "requested site"
    ).strip()
    issue_summary = "; ".join(issue for issue in issues[:3] if issue)
    if not issue_summary:
        issue_summary = "no localizable site rows were produced"
    return {
        "question": program_rules.SITE_COORDINATES_REQUIRED_QUESTION,
        "reason": "The requested site could not be localized from the current motif/annotation data.",
        "context": f"{label}: {issue_summary}.",
    }


def _collect_gapmer_region_rows(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    meta: Dict[str, Any] = {"sources": [], "genomic_rows": 0, "cdna_rows": 0}
    if not isinstance(structured_goal, dict) or not isoform_transcripts:
        return [], meta

    iso_label = iso_label_primary
    if not iso_label or iso_label not in isoform_transcripts:
        iso_label = next(iter(isoform_transcripts.keys()), None)
    if not iso_label or iso_label not in isoform_transcripts:
        return [], meta

    genomic_rows: List[List[Any]] = []
    sources: Set[str] = set()

    explicit_targets = _normalize_explicit_splice_targets(structured_goal, isoform_transcripts)
    if explicit_targets:
        for idx, target in enumerate(explicit_targets, start=1):
            chrom = target.get("chrom")
            start, end = _explicit_target_effective_span(target)
            strand = target.get("strand") or "+"
            if chrom is None or start is None or end is None:
                continue
            span_start = int(start)
            span_end = int(end)
            if span_end <= span_start:
                span_end = span_start + 1
            label = target.get("label") or f"explicit_{idx}"
            genomic_rows.append([str(chrom), max(0, span_start - 1), span_end, str(label), 0, strand])
        if explicit_targets:
            sources.add("explicit_coordinates")

    patient_variant = structured_goal.get("patient_variant")
    if isinstance(patient_variant, dict):
        chrom = patient_variant.get("chr") or patient_variant.get("chrom") or patient_variant.get("chromosome")
        pos = _coerce_positive_int(patient_variant.get("pos"))
        if chrom and pos:
            label = patient_variant.get("rsid") or patient_variant.get("notation") or "patient_variant"
            genomic_rows.append([str(chrom), max(0, pos - 1), int(pos), str(label), 0, "+"])
            sources.add("patient_variant")

    meta["sources"] = sorted(sources)
    meta["genomic_rows"] = len(genomic_rows)
    if not genomic_rows:
        return [], meta

    mapped_cdna_rows = _map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label], iso_label)
    combined_cdna_rows = _dedupe_region_rows(mapped_cdna_rows)
    meta["cdna_rows"] = len(combined_cdna_rows)
    return combined_cdna_rows, meta


def _annotate_gapmer_uniqueness(
    tiles_json_path: str,
    isoform_kmers_by_len: Dict[int, Dict[str, Set[str]]],
    target_isoform_label: Optional[str],
    total_isoforms: int,
    *,
    beneficial_isoform_labels: Optional[List[str]] = None,
    pathogenic_isoform_labels: Optional[List[str]] = None,
    output_name: str = "gapmer_scored_uniqueness.json",
    transcript_catalog: Optional[Dict[str, Dict[str, Any]]] = None,
    resolved_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Add isoform uniqueness annotations to a tiles JSON, return new path."""
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception:
        return None

    rows = tiles.get("rows") or []
    if not isinstance(rows, list):
        return None

    schema = tiles.get("schema") or {}
    has_index = any(isoform_kmers_by_len.get(k) for k in isoform_kmers_by_len)
    columns = schema.get("columns") or {}
    beneficial_set = {str(label).strip() for label in (beneficial_isoform_labels or []) if str(label).strip()}
    pathogenic_set = {str(label).strip() for label in (pathogenic_isoform_labels or []) if str(label).strip()}
    target_set = {str(target_isoform_label).strip()} if str(target_isoform_label or "").strip() else set()
    role_resolution = None
    group_resolution = None
    from aso_agents.gapmer_target_groups import group_objectives, objective_roles
    if transcript_catalog is not None or (structured_goal and group_objectives(structured_goal)):
        transcript_catalog = transcript_catalog or {}
        from aso_agents.gapmer_selectivity import resolve_uniqueness_roles
        requested_targets = target_isoform_label
        if structured_goal and any('target' in objective_roles(obj) for _, obj in group_objectives(structured_goal)):
            # Legacy/direct callers may still pass the numbering reference.
            # Only independently declared single-RNA outcomes supplement a group.
            requested_targets = _resolve_gapmer_uniqueness_context(structured_goal, None)['pathogenic_labels']
        role_resolution = resolve_uniqueness_roles(
            requested_targets, beneficial_isoform_labels, pathogenic_isoform_labels,
            transcript_catalog, resolved_transcripts or {},
        )
        if structured_goal is not None:
            from aso_agents.gapmer_target_groups import resolve_groups, apply_group_roles
            group_resolution = resolve_groups(structured_goal, transcript_catalog, resolved_transcripts or {})
            role_resolution = apply_group_roles(role_resolution, group_resolution)
        target_set = set(role_resolution['target']['catalog_labels'])
        beneficial_set = set(role_resolution['beneficial']['catalog_labels'])
        pathogenic_set = set(role_resolution['pathogenic']['catalog_labels'])
    roles_resolved = role_resolution is None or role_resolution['status'] == 'resolved'
    from aso_agents.gapmer_target_groups import group_summary
    group_definitions = group_summary(group_resolution)
    target_groups = [g for g in (group_resolution or {}).get('groups', []) if 'target' in g['roles']]
    unknown_members = set().union(*(set(g['unknown']) for g in (group_resolution or {}).get('groups', [])))
    unknown_members -= target_set | beneficial_set | pathogenic_set
    unknown_beneficial = set().union(*(set(g['unknown']) for g in (group_resolution or {}).get('groups', []) if 'beneficial' in g['roles']))
    unknown_beneficial -= beneficial_set
    catalog_labels = set(transcript_catalog or {})
    row_role_resolution = role_resolution
    if group_resolution:
        tiles['isoform_group_resolution'] = group_resolution
        tiles['isoform_role_resolution'] = role_resolution
        row_role_resolution = deepcopy(role_resolution)
        for role in ('target', 'beneficial', 'pathogenic'):
            record = row_role_resolution[role]
            if record.get('group_requests'):
                record['catalog_label_count'] = len(record.pop('catalog_labels'))
        if group_resolution['status'] != 'resolved' or not roles_resolved:
            from aso_agents.runtime_warnings import emit_warning
            reasons = '; '.join(dict.fromkeys(g['reason'] for g in group_resolution['groups'] if g.get('reason')))
            if role_resolution.get('conflicting_target_and_beneficial_labels'):
                reasons = 'The requested target and protected groups overlap.'
            emit_warning(
                'Transcript-group ranking: ' + (reasons or 'Some catalog transcripts have unresolved group membership.')
                + (' Selectivity is unavailable; the analysis order uses the remaining sequence and risk evidence.'
                   if not roles_resolved else ' Selectivity is a conservative lower bound; unknown memberships remain explicit.'),
                category='Isoform ranking',
            )

    def role_resolved(role):
        return has_index and (role_resolution is None or role_resolution[role]['status'] == 'resolved')

    updated_rows: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        seq = str(
            row.get("sequence")
            or row.get("Sequence")
            or row.get("seq")
            or row.get("Seq")
            or ""
        ).upper()
        if not seq:
            updated_rows.append(row)
            continue
        k = len(seq)
        k_index = isoform_kmers_by_len.get(k) or {}
        has_index = bool(k_index)
        uniq_labels = set()
        uniq_labels.update(k_index.get(seq, set()))
        uniq_count = len(uniq_labels)
        target_hits = sorted(label for label in uniq_labels if label in target_set)
        beneficial_hits = sorted(label for label in uniq_labels if label in beneficial_set)
        pathogenic_hits = sorted(label for label in uniq_labels if label in pathogenic_set)
        other_hits = sorted(
            label for label in uniq_labels
            if label not in target_set and label not in beneficial_set and label not in pathogenic_set
            and label not in unknown_members
        )
        unclassified_hits = sorted((uniq_labels & unknown_members) | (
            uniq_labels - catalog_labels if group_resolution else set()))
        if not has_index:
            score = None
            uniqueness_class = None
        elif not roles_resolved:
            score = None
            uniqueness_class = "unresolved_role_identity"
        elif target_set:
            if target_hits:
                if beneficial_set:
                    weighted_total = len(target_hits) + len(other_hits) + len(unclassified_hits) + (4 * len(beneficial_hits))
                    if group_resolution:
                        # A member of an unresolved beneficial group might be
                        # protected. Use the same conservative penalty until known.
                        weighted_total += 3 * len(uniq_labels & unknown_beneficial)
                    score = (float(len(target_hits)) / float(weighted_total)) if weighted_total > 0 else None
                    uniqueness_class = "target_only" if not beneficial_hits and not other_hits and not unclassified_hits and not (uniq_labels & unknown_beneficial) else (
                        "target_without_beneficial" if not beneficial_hits else "target_shared_with_beneficial"
                    )
                else:
                    score = (float(len(target_hits)) / float(uniq_count)) if uniq_count else None
                    uniqueness_class = "target_only" if uniq_count == len(target_hits) else "target_without_beneficial"
            else:
                score = 0.0 if has_index else None
                uniqueness_class = "non_target"
        else:
            # Gene-wide: conservation fraction across isoforms
            denom = total_isoforms if total_isoforms > 0 else None
            score = (float(uniq_count) / float(denom)) if denom else (None if has_index else None)
            uniqueness_class = "gene_wide"
        row["isoform_uniqueness_labels"] = sorted(list(uniq_labels)) if has_index else None
        row["isoform_uniqueness_count"] = uniq_count if has_index else None
        row["isoform_hit_count"] = uniq_count if has_index else None
        row["isoform_uniqueness_score"] = score
        row["isoform_catalog_size"] = total_isoforms
        row["isoform_coverage_fraction"] = float(uniq_count) / total_isoforms if has_index and total_isoforms else None
        from aso_agents.reporting_contracts import ISOFORM_SCORE_DEFINITION
        row["isoform_score_definition"] = ISOFORM_SCORE_DEFINITION
        row["target_isoform_match_count"] = len(target_hits) if role_resolved('target') else None
        row["target_isoform_matches"] = target_hits if role_resolved('target') else None
        row["beneficial_isoform_match_count"] = len(beneficial_hits) if role_resolved('beneficial') else None
        row["beneficial_isoform_matches"] = beneficial_hits if role_resolved('beneficial') else None
        row["pathogenic_isoform_match_count"] = len(pathogenic_hits) if role_resolved('pathogenic') else None
        row["pathogenic_isoform_matches"] = pathogenic_hits if role_resolved('pathogenic') else None
        row["other_isoform_match_count"] = len(other_hits) if has_index and roles_resolved else None
        row["other_isoform_matches"] = other_hits if has_index and roles_resolved else None
        row["isoform_uniqueness_class"] = uniqueness_class if has_index else None
        if role_resolution is not None:
            row["isoform_role_resolution"] = row_role_resolution
        if group_resolution:
            row['isoform_group_definitions'] = group_definitions
            row['target_isoform_catalog_size'] = len(target_set) if role_resolved('target') else None
            row['target_group_coverage_fraction'] = (
                len(target_hits) / len(target_set) if target_groups and roles_resolved and role_resolved('target') and target_set else None)
            row['unclassified_isoform_matches'] = unclassified_hits if has_index else None
            row['unclassified_isoform_match_count'] = len(unclassified_hits) if has_index else None
            row['isoform_ranking_status'] = ('sequence_matches_unavailable' if not has_index
                else 'group_selectivity_lower_bound' if roles_resolved and group_resolution['status'] == 'partial'
                else 'group_selectivity' if roles_resolved else 'unresolved_group_sequence_and_risk_only')
        updated_rows.append(row)

    updated_rows.sort(key=_gapmer_uniqueness_sort_key)
    columns["isoform_uniqueness_labels"] = "string"
    columns["isoform_uniqueness_count"] = "number"
    columns["isoform_hit_count"] = "number"
    columns["isoform_uniqueness_score"] = "number"
    columns["target_isoform_match_count"] = "number"
    columns["target_isoform_matches"] = "string"
    columns["beneficial_isoform_match_count"] = "number"
    columns["beneficial_isoform_matches"] = "string"
    columns["pathogenic_isoform_match_count"] = "number"
    columns["pathogenic_isoform_matches"] = "string"
    columns["other_isoform_match_count"] = "number"
    columns["other_isoform_matches"] = "string"
    columns["isoform_uniqueness_class"] = "string"
    if role_resolution is not None:
        columns["isoform_role_resolution"] = "object"
    if group_resolution:
        columns.update(isoform_group_definitions='object', target_isoform_catalog_size='number',
                       target_group_coverage_fraction='number', unclassified_isoform_matches='object',
                       unclassified_isoform_match_count='number', isoform_ranking_status='string')
    tiles["rows"] = updated_rows
    tiles.setdefault("schema", {})["columns"] = columns

    new_path = str(scored_table_output_path(tiles_json_path, output_name))
    try:
        Path(new_path).parent.mkdir(parents=True, exist_ok=True)
        write_tile_table(new_path, tiles)
    except Exception:
        return None
    return new_path


def _export_gapmer_uniqueness_csv(
    tiles_json_path: str,
    output_csv_path: str,
) -> Optional[str]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception:
        return None
    rows = tiles.get("rows") or []
    if not isinstance(rows, list) or not rows:
        return None

    sorted_rows = sorted([r for r in rows if isinstance(r, dict)], key=_gapmer_uniqueness_sort_key)

    def _decorate_row(row: Dict[str, Any]) -> Dict[str, Any]:
        decorated = dict(row)
        if "chr" not in decorated:
            chrom = row.get("Chrom") if row.get("Chrom") is not None else row.get("chrom")
            if chrom is not None:
                decorated["chr"] = chrom
        if "start" not in decorated:
            start = row.get("Start") if row.get("Start") is not None else row.get("start")
            if start is not None:
                decorated["start"] = start
        if "end" not in decorated:
            end = row.get("End") if row.get("End") is not None else row.get("end")
            if end is not None:
                decorated["end"] = end
        return decorated

    decorated_rows = [_decorate_row(r) for r in sorted_rows]
    fieldnames_set = {k for r in decorated_rows for k in r.keys()}
    leading = ["chr", "start", "end"]
    remaining = sorted([k for k in fieldnames_set if k not in leading])
    fieldnames = [k for k in leading if k in fieldnames_set] + remaining
    try:
        output_dir = os.path.dirname(output_csv_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_csv_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in decorated_rows:
                writer.writerow(row)
    except Exception:
        return None
    return output_csv_path


def _build_gapmer_bed_rows(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    target_isoform_label: Optional[str],
    gene_wide_exons: Optional[Dict[str, Any]] = None,
    frequency_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[List[Any]]:
    """Construct cDNA BED-like rows for gapmer targets."""

    def _strand_value(raw: Any, default: int = 1) -> int:
        """Normalize strand values that may be ints or '+'/'-' strings."""
        if raw is None:
            return default
        try:
            return int(raw)
        except Exception:
            pass
        text = str(raw).strip()
        if text == "-":
            return -1
        if text == "+":
            return 1
        return default

    def _strand_char(raw: Any, default: int = 1) -> str:
        return "+" if _strand_value(raw, default=default) == 1 else "-"

    if target_isoform_label and target_isoform_label in isoform_transcripts:
        target_entry = isoform_transcripts[target_isoform_label]
        exons_tx = target_entry.get("exons_tx") or []
        exons_tx = _ensure_cdna_positions(exons_tx)
        chrom = target_entry.get("transcript_id") or target_entry.get("id") or target_isoform_label
        strand_val = target_entry.get("strand")
        if strand_val is None and isinstance(target_entry.get("metadata"), dict):
            strand_val = target_entry["metadata"].get("strand")
        strand_char = _strand_char(strand_val)
        # Frequency map across isoforms (exon index-based)
        exon_freq: Dict[int, int] = {}
        span_source = frequency_transcripts if isinstance(frequency_transcripts, dict) else isoform_transcripts
        for entry in span_source.values():
            for ex in entry.get("exons_tx") or []:
                try:
                    exon_idx = int(ex.get("index"))
                except Exception:
                    continue
                exon_freq[exon_idx] = exon_freq.get(exon_idx, 0) + 1

        rows: List[List[Any]] = []
        for ex in exons_tx:
            try:
                cdna_start = int(ex.get("cdna_start"))
                cdna_end = int(ex.get("cdna_end"))
            except Exception:
                continue
            start0 = min(cdna_start, cdna_end) - 1
            end = max(cdna_start, cdna_end)
            try:
                exon_idx = int(ex.get("index"))
            except Exception:
                exon_idx = None
            freq = exon_freq.get(exon_idx, 1) if exon_idx is not None else 1
            if exon_idx is not None:
                label = f"gapmer_exon{exon_idx}_freq{freq}"
            else:
                label = f"gapmer_cdna{start0 + 1}-{end}"
            rows.append([str(chrom), start0, end, label, 0, strand_char])

        def _freq(name: Any) -> int:
            try:
                token = str(name).split("freq")[-1]
                return int(token)
            except Exception:
                return 0

        # Sort by ascending frequency (least conserved first)
        rows.sort(key=lambda r: (int(r[1]), int(r[2])))
        rows.sort(key=lambda r: _freq(r[3]))
        return rows

    return []


def _recover_translation_start_identity_anchor(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
) -> None:
    """Reclassify a typed start-codon identity anchor before region resolution.

    A start codon is not a splice acceptor.  Low-reasoning intake can encode
    an upstream mature-RNA window in ``splice_relative_window`` even though
    the only named feature is the translation start.  This repair requires a
    single unambiguous feature and binding-only steric program; it never
    changes an explicit user genomic interval or splice program.
    """
    from aso_agents.translation_start_contract import canonicalize_translation_start_program_windows
    if canonicalize_translation_start_program_windows(structured_goal):
        if isinstance(final_payload, dict):
            for key in ("target_region", "design_programs", "evaluation_targets"):
                if key in structured_goal:
                    final_payload[key] = deepcopy(structured_goal[key])
        return
    if _normalize_target_region(structured_goal.get("target_region")):
        return
    programs = structured_goal.get("design_programs")
    if not isinstance(programs, list) or len(programs) != 1:
        return
    program = programs[0]
    if not isinstance(program, dict) or _normalize_target_region(program.get("target_region")):
        return
    if str(program.get("modality") or "").strip().lower() != "steric":
        return
    if str(program.get("intent") or structured_goal.get("intent") or "").strip().lower() != "binding":
        return
    if _coerce_bool(program.get("run_splice_router")) is True or _coerce_bool(program.get("run_splice_eval")) is True:
        return
    targets = structured_goal.get("evaluation_targets")
    if not isinstance(targets, list) or len(targets) != 1 or not isinstance(targets[0], dict):
        return
    target = targets[0]
    window = target.get("splice_relative_window")
    if not isinstance(window, dict):
        return
    feature = " ".join(
        str(window.get("feature_name") or "").casefold().replace("_", " ").replace("-", " ").split()
    )
    if feature not in {
        "start codon", "start codon aug", "translation start codon",
        "translation initiation codon", "translation start site",
    }:
        return
    transcript = str(program.get("transcript_id") or "").strip()
    target_transcript = str(target.get("transcript_id") or window.get("reference_transcript_id") or "").strip()
    if not transcript or transcript != target_transcript:
        return
    if str(window.get("reference_transcript_id") or transcript).strip() != transcript:
        return
    try:
        upstream = -int(window.get("relative_start_nt"))
        window_end = int(window.get("relative_end_nt"))
        length = int(program.get("length"))
    except (TypeError, ValueError):
        return
    if upstream < 1 or window_end != 0 or length < 1:
        return
    if isinstance(program.get("flanks"), dict) and program["flanks"]:
        return
    if isinstance(structured_goal.get("region_constraints"), list) and structured_goal["region_constraints"]:
        return
    # A full-length site overlapping any of the three AUG bases can end at
    # start + length + 1 in transcript coordinates.  The upstream boundary
    # comes from the supplied window; genomic sequence outside transcribed
    # exons is excluded by the downstream transcript-aware tiling stage.
    program["target_region"] = "translation_start"
    program["flanks"] = {"up": upstream, "down": length + 1}
    structured_goal["target_region"] = "translation_start"
    structured_goal["translation_start_window_repair"] = {
        "source": "typed_identity_anchor",
        "transcript_id": transcript,
        "original_window": deepcopy(window),
        "flanks": deepcopy(program["flanks"]),
    }
    target["translation_start_window_provenance"] = deepcopy(window)
    target.pop("splice_relative_window", None)
    if isinstance(final_payload, dict):
        for key in ("target_region", "design_programs", "evaluation_targets", "translation_start_window_repair"):
            final_payload[key] = deepcopy(structured_goal[key])


def _ensure_primary_anchor_fields_from_design_programs(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
) -> None:
    if not isinstance(structured_goal, dict):
        return
    raw_programs = structured_goal.get("design_programs")
    if not isinstance(raw_programs, list):
        return
    anchor_program: Optional[Dict[str, Any]] = None
    for entry in raw_programs:
        if isinstance(entry, dict) and entry:
            anchor_program = entry
            break
    if not isinstance(anchor_program, dict):
        return

    copied_keys: List[str] = []
    for key in (
        "intent",
        "desired_effect",
        "exon_label",
        "target_region",
        "run_splice_eval",
        "run_splice_router",
        "focus_exons_only",
        "target_scope",
        "chemistry",
    ):
        current_value = structured_goal.get(key)
        anchor_value = anchor_program.get(key)
        if current_value in (None, "", []):
            if anchor_value not in (None, "", []):
                structured_goal[key] = deepcopy(anchor_value)
                copied_keys.append(key)

    current_policy = structured_goal.get("steric_targeting_policy")
    if current_policy in (None, ""):
        anchor_policy = anchor_program.get("steric_targeting_policy") or anchor_program.get("targeting_policy")
        if anchor_policy not in (None, ""):
            structured_goal["steric_targeting_policy"] = deepcopy(anchor_policy)
            copied_keys.append("steric_targeting_policy")

    if isinstance(final_payload, dict):
        for key in copied_keys:
            final_payload[key] = deepcopy(structured_goal.get(key))


def _ensure_isoform_transcripts_for_target_region(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
) -> None:
    _recover_translation_start_identity_anchor(structured_goal, final_payload)
    _ensure_primary_anchor_fields_from_design_programs(structured_goal, final_payload)
    allowed_regions = {"utr3", "utr5", "utrs", "translation_start", "cds"}
    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region not in allowed_regions:
        raw_programs = structured_goal.get("design_programs")
        if isinstance(raw_programs, list):
            for entry in raw_programs:
                if not isinstance(entry, dict):
                    continue
                program_region = _normalize_target_region(entry.get("target_region"))
                if program_region in allowed_regions:
                    target_region = program_region
                    structured_goal["target_region"] = target_region
                    if isinstance(final_payload, dict):
                        final_payload["target_region"] = target_region
                    break
    # Explicit transcript windows need their declared references even when no
    # named feature (UTR/CDS/etc.) is selected. Resolve those identities before
    # constraint materialization; a later gapmer catalog cannot repair an
    # already-cached unresolved window. The feature gate below controls only
    # the fallback that chooses an otherwise undeclared default reference.
    from aso_agents.declared_reference_catalog import complete_target_references
    import sys
    if complete_target_references(sys.modules[__name__], structured_goal, final_payload):
        return

    if target_region not in allowed_regions:
        return

    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if isinstance(isoform_transcripts, dict) and isoform_transcripts:
        return

    gene = structured_goal.get("gene_symbol")
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")
    if not gene:
        return

    transcript_id: Optional[str] = None
    transcript_lock = structured_goal.get("transcript_lock") if structured_goal.get("transcript_policy") == "user_locked" else None
    selection_record: Dict[str, Any] = {}
    if isinstance(transcript_lock, dict):
        lock_value = transcript_lock.get("value") or transcript_lock.get("transcript_id") or transcript_lock.get("reference_accession")
        if lock_value:
            lock_text = str(lock_value).strip()
            if _looks_like_ensembl_transcript_accession(lock_text):
                transcript_id = lock_text
            elif _looks_like_refseq_transcript_accession(lock_text):
                listing = list_transcripts(symbol=gene, species=species, gene_id=gene_id)
                selected, provenance = _select_locked_default_splice_context_transcript(
                    structured_goal, listing.get("transcripts") or [], species=species)
                if selected:
                    transcript_id = selected.get("id")
                    selection_record = {**selected, "reference_accession_resolution": provenance}
        # An unresolved lock is a missing reference, not permission to choose
        # an unrelated canonical transcript.
        if not transcript_id:
            return

    if not transcript_id:
        try:
            transcript_id = _pick_canonical_transcript_id(
                gene_symbol=gene,
                species=species,
                gene_id=gene_id,
            )
        except Exception:
            transcript_id = None

    if not transcript_id:
        return

    try:
        structure = _fetch_transcript_structure(transcript_id)
    except Exception:
        return
    if not _source_identifier_matches(structure, transcript_id):
        return

    sites = _extract_splice_sites(structure)
    strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
    structured_goal["isoform_transcripts"] = {
        transcript_id: {
            "transcript_id": transcript_id,
            "metadata": resolved_transcript_metadata(structure, selection_record),
            "sites": sites,
            "exons_tx": structure.get("exons_tx") or [],
            "chrom": structure.get("seq_region_name"),
            "strand": strand_char,
        }
    }
    if isinstance(final_payload, dict):
        final_payload["isoform_transcripts"] = deepcopy(structured_goal["isoform_transcripts"])


def _ensure_isoform_transcripts_for_explicit_targets(structured_goal: Dict[str, Any]) -> None:
    explicit_targets = structured_goal.get("explicit_splice_targets")
    if not explicit_targets:
        return
    target_entries = explicit_targets if isinstance(explicit_targets, list) else [explicit_targets]

    def _attach_default_isoform_label(iso_label: Optional[str]) -> None:
        if not iso_label:
            return
        for entry in target_entries:
            if not isinstance(entry, dict):
                continue
            if entry.get("isoform_label") or "reference_exon_index" in entry:
                continue
            entry["isoform_label"] = iso_label

    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if isinstance(isoform_transcripts, dict) and isoform_transcripts:
        if len(isoform_transcripts) == 1:
            _attach_default_isoform_label(next(iter(isoform_transcripts.keys())))
        return

    if structured_goal.get("splice_isoform_objectives") and all(
        isinstance(t, dict) and "reference_exon_index" in t for t in target_entries
    ):
        # Product resolution will supply the catalog. A temporary default
        # can use a different ordinal for this very same physical interval.
        return

    transcript_id: Optional[str] = None
    transcript_lock = structured_goal.get("transcript_lock") if isinstance(structured_goal.get("transcript_lock"), dict) else None
    if isinstance(transcript_lock, dict):
        lock_value = transcript_lock.get("value")
        if lock_value:
            lock_text = str(lock_value).strip()
            match = re.search(r"(ENST\d+(?:\.\d+)?)", lock_text, re.IGNORECASE)
            if match:
                transcript_id = match.group(1)
            else:
                transcript_id = _normalize_transcript_id(lock_text)

    if not transcript_id:
        target_transcript_ids = sorted(
            {
                str(candidate)
                for entry in target_entries
                if isinstance(entry, dict)
                for candidate in (
                    _normalize_transcript_id(entry.get("transcript_id")),
                    _normalize_transcript_id(entry.get("target_transcript_id")),
                    _normalize_transcript_id(entry.get("isoform_label")),
                )
                if candidate
            }
        )
        if len(target_transcript_ids) == 1:
            transcript_id = target_transcript_ids[0]
            structured_goal["transcript_lock"] = {
                "type": "transcript_id",
                "value": transcript_id,
                "source": "explicit_splice_target",
            }

    if not transcript_id:
        gene = structured_goal.get("gene_symbol")
        species = normalize_species(structured_goal.get("species"))
        gene_id = structured_goal.get("gene_id")
        if gene:
            try:
                transcript_id = _pick_canonical_transcript_id(
                    gene_symbol=str(gene),
                    species=species,
                    gene_id=gene_id,
                )
            except Exception:
                transcript_id = None

    if not transcript_id:
        return

    try:
        structure = _fetch_transcript_structure(transcript_id)
    except Exception:
        return

    sites = _extract_splice_sites(structure)
    strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
    lock_match = _normalize_transcript_id(transcript_lock.get("value")) if isinstance(transcript_lock, dict) else None
    is_locked_transcript = bool(lock_match and _normalize_transcript_id(transcript_id) == lock_match)
    structured_goal["isoform_transcripts"] = {
        transcript_id: {
            "transcript_id": transcript_id,
            "metadata": {
                "id": transcript_id,
                "seq_region_name": structure.get("seq_region_name"),
                "strand": structure.get("strand"),
                "is_canonical": not is_locked_transcript,
            },
            "sites": sites,
            "exons_tx": structure.get("exons_tx") or [],
            "chrom": structure.get("seq_region_name"),
            "strand": strand_char,
        }
    }
    _attach_default_isoform_label(transcript_id)


def _sync_normalized_explicit_splice_targets(
    structured_goal: Dict[str, Any],
    normalized_targets: List[Dict[str, Any]],
) -> None:
    raw_targets = structured_goal.get("explicit_splice_targets")
    if isinstance(raw_targets, dict):
        target_list = [raw_targets]
    elif isinstance(raw_targets, list):
        target_list = raw_targets
    else:
        return

    for target in normalized_targets:
        if not isinstance(target, dict):
            continue
        source_index = target.get("source_index")
        if not isinstance(source_index, int):
            continue
        if source_index < 0 or source_index >= len(target_list):
            continue
        raw_entry = target_list[source_index]
        if not isinstance(raw_entry, dict):
            continue
        for field in (
            "isoform_label",
            "base_isoform_label",
            "strand",
            "exon_label",
            "requested_exon_label",
            "mapped_start",
            "mapped_end",
            "mapping_mode",
            "overlapped_exon_labels",
        ):
            value = target.get(field)
            if value is None:
                continue
            raw_entry[field] = value


def _repair_unverified_explicit_target_outside_transcript(
    target: Dict[str, Any], base_entry: Dict[str, Any]
) -> bool:
    """Prefer a locked annotated exon over an unproven, conflicting span.

    A proposed interval can fall within the gene or transcript yet describe a
    different exon. Transcript-wide bounds alone cannot validate the requested
    exon identity. Preserve user-supplied coordinates for clarification.
    """
    if str(target.get("source") or "").strip().lower() in {
        "request_text", "clarification_answers", "clarification_answer",
        "evaluation_targets",
    }:
        return False
    exon_label = _coerce_standard_exon_constraint_label(
        target.get("requested_exon_label") or target.get("exon_label")
    )
    exon = _find_transcript_exon_by_index(base_entry, exon_label)
    if not isinstance(exon, dict):
        return False
    try:
        start, end = sorted((int(target.get("start")), int(target.get("end"))))
        exon_start, exon_end = sorted((int(exon["start"]), int(exon["end"])))
    except (TypeError, ValueError, KeyError):
        return False
    target_chrom = _normalize_overlap_chromosome(target.get("chrom"))
    base_chrom = _normalize_overlap_chromosome(
        base_entry.get("chrom") or (base_entry.get("metadata") or {}).get("seq_region_name")
    )
    if target_chrom == base_chrom and end >= exon_start and start <= exon_end:
        return False
    target["unverified_proposed_interval"] = {
        key: target.get(key) for key in ("chrom", "start", "end", "strand")
    }
    target["chrom"] = (
        exon.get("seq_region_name") or base_entry.get("chrom")
        or (base_entry.get("metadata") or {}).get("seq_region_name")
    )
    target["start"] = int(exon["start"])
    target["end"] = int(exon["end"])
    target["strand"] = _strand_char(base_entry.get("strand"), "+")
    target["coordinate_repair"] = "unverified_interval_replaced_by_locked_annotated_exon"
    return True


def _materialize_modified_isoforms_for_explicit_targets(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
) -> Dict[str, Any]:
    explicit_targets = structured_goal.get("explicit_splice_targets")
    if isinstance(explicit_targets, dict):
        target_list = [explicit_targets]
    elif isinstance(explicit_targets, list):
        target_list = explicit_targets
    else:
        return {}
    if not target_list:
        return {}

    from aso_agents.explicit_target_identity import reconcile_clarified_targets, bind_target_to_reference, reconcile_declared_exon_spans
    exon_goal = {**structured_goal, 'evaluation_targets': [target for target in structured_goal.get('evaluation_targets') or []
                  if isinstance(target, dict) and target.get('target_type') == 'exon']}
    reconciled_spans = reconcile_declared_exon_spans(target_list, _evaluation_targets_to_explicit_splice_targets(exon_goal))
    if reconciled_spans != target_list:
        target_list = reconciled_spans
        structured_goal['explicit_splice_targets'] = target_list
    reconciled_targets = reconcile_clarified_targets(target_list)
    if reconciled_targets != target_list:
        target_list = reconciled_targets
        structured_goal["explicit_splice_targets"] = target_list

    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return {}

    retained_isoforms: Dict[str, Dict[str, Any]] = {}
    for label, entry in isoform_transcripts.items():
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        if metadata.get("explicit_target_modified") or entry.get("explicit_target_modified"):
            continue
        retained_isoforms[str(label)] = entry
    if retained_isoforms:
        isoform_transcripts.clear()
        isoform_transcripts.update(retained_isoforms)

    default_base_label = next(iter(isoform_transcripts.keys()), None) if len(isoform_transcripts) == 1 else None
    grouped_targets: Dict[str, List[Dict[str, Any]]] = {}
    for raw_target in target_list:
        if not isinstance(raw_target, dict):
            continue
        base_label = _explicit_target_base_isoform_label(raw_target, isoform_transcripts, default_base_label)
        if not base_label or base_label not in isoform_transcripts:
            continue
        grouped_targets.setdefault(base_label, []).append(raw_target)

    if not grouped_targets:
        return {}

    modified_pairs: List[Dict[str, Any]] = []
    for base_label, targets_for_base in grouped_targets.items():
        base_entry = isoform_transcripts.get(base_label)
        if not isinstance(base_entry, dict):
            continue
        modified_targets = []
        for target in targets_for_base:
            _repair_unverified_explicit_target_outside_transcript(target, base_entry)
            bind_target_to_reference(target, base_entry)
            exact = [exon for exon in base_entry.get("exons_tx") or []
                     if exon.get("start") == target.get("start") and exon.get("end") == target.get("end")
                     and _normalize_overlap_chromosome(exon.get("seq_region_name") or base_entry.get("chrom")) == _normalize_overlap_chromosome(target.get("chrom"))
                     and _strand_char(base_entry.get("strand"), "+") == _strand_char(target.get("strand"), "+")]
            if len(exact) == 1:
                target.update(isoform_label=base_label, base_isoform_label=base_label,
                              exon_label=exact[0].get("index"), mapped_start=exact[0]["start"], mapped_end=exact[0]["end"],
                              mapping_mode="exact_annotated_exon", synthetic_exon_created=False)
            else:
                modified_targets.append(target)
        targets_for_base = modified_targets
        if not targets_for_base:
            continue
        modified_label = f"{base_label}::explicit_target_model"
        modified_entry, target_updates = _build_modified_explicit_target_transcript(
            base_label=base_label,
            base_entry=base_entry,
            modified_label=modified_label,
            targets=targets_for_base,
        )
        isoform_transcripts[modified_label] = modified_entry
        base_metadata = base_entry.get("metadata") if isinstance(base_entry.get("metadata"), dict) else {}
        base_metadata = deepcopy(base_metadata)
        base_metadata["explicit_target_original_partner"] = modified_label
        base_metadata["explicit_target_preserved_original"] = True
        base_entry["metadata"] = base_metadata
        for raw_target in targets_for_base:
            raw_target["base_isoform_label"] = base_label
            raw_target["isoform_label"] = modified_label
            for field, value in (target_updates.get(id(raw_target)) or {}).items():
                raw_target[field] = value
        modified_pairs.append(
            {
                "base_isoform_label": base_label,
                "modified_isoform_label": modified_label,
                "overlap_exon_labels": modified_entry.get("explicit_target_replaced_exons") or [],
                "target_count": len(targets_for_base),
            }
        )

    structured_goal["isoform_transcripts"] = isoform_transcripts
    final_payload["isoform_transcripts"] = deepcopy(isoform_transcripts)
    return {"modified_pairs": modified_pairs}


def _synthesize_explicit_splice_objectives(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    normalized_targets: List[Dict[str, Any]],
) -> bool:
    if structured_goal.get("splice_isoform_objectives"):
        return False

    delta_by_isoform: Dict[str, str] = {}
    base_partner_by_isoform: Dict[str, str] = {}
    conflicting = False
    for target in normalized_targets:
        if not isinstance(target, dict):
            continue
        iso_label = str(target.get("isoform_label") or "").strip()
        base_isoform_label = str(target.get("base_isoform_label") or "").strip()
        desired_delta = str(target.get("desired_delta") or "").strip().lower()
        if not iso_label or desired_delta not in {"increase", "decrease"}:
            continue
        prior = delta_by_isoform.get(iso_label)
        if prior and prior != desired_delta:
            conflicting = True
            break
        delta_by_isoform[iso_label] = desired_delta
        if base_isoform_label and base_isoform_label != iso_label:
            existing_base = base_partner_by_isoform.get(iso_label)
            if existing_base and existing_base != base_isoform_label:
                conflicting = True
                break
            base_partner_by_isoform[iso_label] = base_isoform_label

    if conflicting or not delta_by_isoform:
        return False

    objectives: List[Dict[str, Any]] = []
    added_labels: Set[str] = set()
    for iso_label, desired_delta in delta_by_isoform.items():
        partner_label = base_partner_by_isoform.get(iso_label)
        modified_role = "context"
        original_direction = _opposite_splice_direction(desired_delta)
        original_role = "context"
        objectives.append(
            {
                "isoform_label": iso_label,
                "desired_abundance": desired_delta,
                "role": modified_role,
                "rationale": "Modified transcript model derived from explicit splice-target coordinates on the selected transcript context.",
            }
        )
        added_labels.add(iso_label)
        if partner_label and partner_label not in added_labels and original_direction in {"increase", "decrease"}:
            objectives.append(
                {
                    "isoform_label": partner_label,
                    "desired_abundance": original_direction,
                    "role": original_role,
                    "rationale": "Original transcript retained as the comparison objective alongside the explicit-target-modified transcript.",
                }
            )
            added_labels.add(partner_label)
    structured_goal["splice_isoform_objectives"] = objectives
    final_payload["splice_isoform_objectives"] = deepcopy(objectives)
    if not str(structured_goal.get("isoform_scope_source") or "").strip():
        structured_goal["isoform_scope_source"] = "explicit_splice_target_multi_objective"
    return True


def _synthesize_explicit_site_direction_hints(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    normalized_targets: List[Dict[str, Any]],
) -> bool:
    hints = structured_goal.get("site_direction_hints")
    if isinstance(hints, list) and hints:
        return False

    synthesized: List[Dict[str, Any]] = []
    for target in normalized_targets:
        if not isinstance(target, dict):
            continue
        iso_label = str(target.get("isoform_label") or "").strip()
        base_isoform_label = str(target.get("base_isoform_label") or "").strip()
        desired_delta = str(target.get("desired_delta") or "").strip().lower()
        exon_label = target.get("exon_label")
        if (
            not iso_label
            or desired_delta not in {"increase", "decrease"}
            or not isinstance(exon_label, int)
            or (base_isoform_label and base_isoform_label == iso_label)
        ):
            continue
        synthesized.append(
            {
                "isoform_label": iso_label,
                "desired_delta": desired_delta,
                "exon_label": int(exon_label),
                "site_hint": f"Exon {int(exon_label)} splice junctions for {iso_label}",
                "notes": "Derived from explicit genomic splice-target coordinates after transcript mapping.",
            }
        )

    if not synthesized:
        return False

    structured_goal["site_direction_hints"] = synthesized
    final_payload["site_direction_hints"] = deepcopy(synthesized)
    return True


def _ensure_explicit_splice_target_context(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not structured_goal.get("explicit_splice_targets"):
        synthesized_targets = _evaluation_targets_to_explicit_splice_targets(structured_goal)
        if synthesized_targets:
            structured_goal["explicit_splice_targets"] = synthesized_targets
            structured_goal["explicit_splice_targets_source"] = "evaluation_targets"
            structured_goal["focus_exons_only"] = True
            transcript_ids = sorted(
                {
                    str(target.get("transcript_id") or "").strip()
                    for target in synthesized_targets
                    if str(target.get("transcript_id") or "").strip()
                }
            )
            if len(transcript_ids) == 1 and not isinstance(structured_goal.get("transcript_lock"), dict):
                structured_goal["transcript_lock"] = {
                    "type": "transcript_id",
                    "value": transcript_ids[0],
                    "source": "evaluation_targets",
                }
        else:
            return {}

    if not isinstance(final_payload, dict):
        final_payload = {}

    _ensure_isoform_transcripts_for_explicit_targets(structured_goal)
    modified_summary = _materialize_modified_isoforms_for_explicit_targets(structured_goal, final_payload)
    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return {}

    normalized_targets = _normalize_explicit_splice_targets(structured_goal, isoform_transcripts)
    if not normalized_targets:
        return {}

    _sync_normalized_explicit_splice_targets(structured_goal, normalized_targets)
    final_payload["isoform_transcripts"] = deepcopy(isoform_transcripts)

    synthesized_objectives = _synthesize_explicit_splice_objectives(
        structured_goal,
        final_payload,
        normalized_targets,
    )
    synthesized_hints = False
    if synthesized_objectives:
        synthesized_hints = _synthesize_explicit_site_direction_hints(
            structured_goal,
            final_payload,
            normalized_targets,
        )

    context_summary = {
        "status": "materialized",
        "target_count": len(normalized_targets),
        "isoform_labels": sorted(
            {
                str(target.get("isoform_label"))
                for target in normalized_targets
                if str(target.get("isoform_label") or "").strip()
            }
        ),
        "synthesized_objectives": synthesized_objectives,
        "synthesized_hints": synthesized_hints,
    }
    if modified_summary:
        context_summary.update(modified_summary)
    resolution_notes = final_payload.setdefault("isoform_resolution_notes", {})
    if isinstance(resolution_notes, dict):
        resolution_notes["explicit_splice_targets"] = context_summary
    return context_summary


def _ensure_isoform_transcripts_for_knockdown(structured_goal: Dict[str, Any]) -> None:
    """Populate isoform_transcripts for knockdown when missing to enable gapmer scoring."""
    intent_knockdown = (structured_goal.get("intent") or "").lower() == "knockdown"
    gapmer_program_present = any(
        isinstance(program, dict) and str(program.get("modality") or "").strip().lower() == "gapmer"
        for program in (structured_goal.get("design_programs") or [])
        if isinstance(structured_goal.get("design_programs"), list)
    )
    if not intent_knockdown and not gapmer_program_present:
        return
    isoform_transcripts = structured_goal.get("isoform_transcripts")
    catalog_state = (
        structured_goal.get("knockdown_isoform_catalog")
        if isinstance(structured_goal.get("knockdown_isoform_catalog"), dict)
        else {}
    )
    if (
        isinstance(isoform_transcripts, dict)
        and isoform_transcripts
        and str(catalog_state.get("status") or "complete").strip().lower() != "partial"
    ):
        return

    gene = structured_goal.get("gene_symbol")
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")
    try:
        tx_listing = get_gene_transcript_structures(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception:
        return
    if isinstance(tx_listing, dict) and tx_listing.get("error"):
        return
    transcripts = (tx_listing or {}).get("transcripts") or []
    structures_by_id = (
        tx_listing.get("structures")
        if isinstance(tx_listing, dict) and isinstance(tx_listing.get("structures"), dict)
        else {}
    )
    if not transcripts:
        return

    # Prefer canonical/MANE first, then by length, but keep the full catalog
    transcripts = sorted(
        transcripts,
        key=lambda t: (
            -int(bool(t.get("is_canonical"))),
            -int(bool(t.get("is_mane_select") or t.get("mane_select") or t.get("MANE_Select"))),
            -(t.get("length") or 0),
        ),
    )

    isoform_transcripts = dict(isoform_transcripts) if isinstance(isoform_transcripts, dict) else {}
    expected_ids = [str(tx.get("id") or "").strip() for tx in transcripts if str(tx.get("id") or "").strip()]
    structured_goal["knockdown_isoform_catalog"] = {
        "status": "partial",
        "expected_transcript_count": len(expected_ids),
        "loaded_transcript_count": len(isoform_transcripts),
    }
    skipped_ids: List[str] = []
    for tx in transcripts:
        tid = tx.get("id")
        if not tid:
            continue
        if tid in isoform_transcripts:
            continue
        try:
            struct = structures_by_id.get(tid) or get_transcript_structure(tid)
        except EnsemblServiceError:
            structured_goal["isoform_transcripts"] = isoform_transcripts
            structured_goal["knockdown_isoform_catalog"] = {
                "status": "partial",
                "expected_transcript_count": len(expected_ids),
                "loaded_transcript_count": len(isoform_transcripts),
                "failed_transcript_id": tid,
            }
            raise
        except Exception:
            skipped_ids.append(str(tid))
            continue
        if isinstance(struct, dict) and struct.get("error"):
            skipped_ids.append(str(tid))
            continue
        exons_tx = struct.get("exons_tx") or []
        isoform_transcripts[tid] = {
            "transcript_id": tid,
            "chrom": struct.get("seq_region_name"),
            "strand": struct.get("strand"),
            "exons_tx": exons_tx,
            "metadata": resolved_transcript_metadata(struct, tx),
        }
        structured_goal["isoform_transcripts"] = isoform_transcripts
    if isoform_transcripts:
        structured_goal["isoform_transcripts"] = isoform_transcripts
    structured_goal["knockdown_isoform_catalog"] = {
        "status": "complete",
        "expected_transcript_count": len(expected_ids),
        "loaded_transcript_count": len(isoform_transcripts),
        "skipped_transcript_ids": skipped_ids,
    }


def _load_all_transcripts_for_gene(structured_goal: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Load every available transcript structure for the gene (Ensembl) for conservation/uniqueness."""
    existing_isoforms = structured_goal.get("isoform_transcripts")
    catalog_state = (
        structured_goal.get("knockdown_isoform_catalog")
        if isinstance(structured_goal.get("knockdown_isoform_catalog"), dict)
        else {}
    )
    if (
        isinstance(existing_isoforms, dict)
        and existing_isoforms
        and str(catalog_state.get("status") or "").strip().lower() == "complete"
    ):
        return deepcopy(existing_isoforms)

    gene = structured_goal.get("gene_symbol")
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")
    try:
        tx_listing = get_gene_transcript_structures(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception:
        return {}
    if isinstance(tx_listing, dict) and tx_listing.get("error"):
        return {}
    transcripts = (tx_listing or {}).get("transcripts") or []
    structures_by_id = (
        tx_listing.get("structures")
        if isinstance(tx_listing, dict) and isinstance(tx_listing.get("structures"), dict)
        else {}
    )
    if not transcripts:
        return {}

    transcripts = sorted(
        transcripts,
        key=lambda t: (
            -int(bool(t.get("is_canonical"))),
            -int(bool(t.get("is_mane_select") or t.get("mane_select") or t.get("MANE_Select"))),
            -(t.get("length") or 0),
        ),
    )

    out: Dict[str, Dict[str, Any]] = {}
    for tx in transcripts:
        tid = tx.get("id")
        if not tid:
            continue
        try:
            struct = structures_by_id.get(tid) or get_transcript_structure(tid)
        except EnsemblServiceError:
            raise
        except Exception:
            continue
        if isinstance(struct, dict) and struct.get("error"):
            continue
        exons_tx = struct.get("exons_tx") or []
        out[tid] = {
            "transcript_id": tid,
            "chrom": struct.get("seq_region_name"),
            "strand": struct.get("strand"),
            "exons_tx": exons_tx,
            "metadata": resolved_transcript_metadata(struct, tx),
        }
    return out


def _harmonize_snapgene_transcript(structured_goal: Dict[str, Any]) -> None:
    annotation = structured_goal.get("snapgene_annotation")
    snapgene_path = structured_goal.get("snapgene_path")
    if not isinstance(annotation, dict):
        return
    isoform_label = str(annotation.get("snapgene_label") or "").strip()
    if not isoform_label:
        isoform_label = _find_snapgene_isoform_label(structured_goal, snapgene_path or "")
    if not isoform_label:
        return
    iso_transcripts = structured_goal.get("isoform_transcripts")
    if not isinstance(iso_transcripts, dict):
        return
    snap_entry = iso_transcripts.get(isoform_label)
    if not isinstance(snap_entry, dict):
        return
    exons_tx = snap_entry.get("exons_tx")
    if not isinstance(exons_tx, list) or not exons_tx:
        return
    other_exons_maps: List[Dict[int, Dict[str, Any]]] = []
    for label, entry in iso_transcripts.items():
        if label == isoform_label:
            continue
        alt_exons = entry.get("exons_tx")
        if not isinstance(alt_exons, list):
            continue
        metadata = entry.get("metadata") or {}
        source = metadata.get("source")
        transcript_id = str(entry.get("transcript_id") or "")
        if (source and str(source).lower() == "snapgene") or transcript_id.startswith("SNAPGENE::"):
            continue
        mapped: Dict[int, Dict[str, Any]] = {}
        for exon in alt_exons:
            try:
                idx = int(exon.get("index"))
            except Exception:
                continue
            mapped[idx] = exon
        if mapped:
            other_exons_maps.append(mapped)
    if not other_exons_maps:
        return
    snap_indices = [
        int(exon.get("index")) if isinstance(exon.get("index"), int) else (idx + 1)
        for idx, exon in enumerate(exons_tx)
    ]
    def _score(candidate: Dict[int, Dict[str, Any]]) -> int:
        return sum(1 for idx in snap_indices if idx in candidate)
    reference_map = max(other_exons_maps, key=_score)
    if not reference_map:
        return
    strand = snap_entry.get("strand") or "+"
    num_exons = len(exons_tx)
    annotation_exons = annotation.get("exons") if isinstance(annotation.get("exons"), list) else []

    def _update_annotation(order: int, new_start: int, new_end: int) -> None:
        for exon in annotation_exons:
            try:
                exon_order = int(exon.get("order") or 0)
            except Exception:
                continue
            if exon_order == order:
                exon["genomic_start"] = new_start
                exon["genomic_end"] = new_end
                if strand == "+":
                    exon["acceptor_site"] = new_start
                    exon["donor_site"] = new_end
                else:
                    exon["acceptor_site"] = new_end
                    exon["donor_site"] = new_start
                break

    for pos, snap_exon in enumerate(exons_tx):
        if pos not in (0, num_exons - 1):
            continue
        try:
            exon_index = int(snap_exon.get("index") or (pos + 1))
        except Exception:
            exon_index = pos + 1
        ref_exon = reference_map.get(exon_index)
        if not ref_exon:
            continue
        try:
            ref_start = int(ref_exon.get("start"))
            ref_end = int(ref_exon.get("end"))
        except Exception:
            continue
        new_start = min(ref_start, ref_end)
        new_end = max(ref_start, ref_end)
        old_start = int(snap_exon.get("start"))
        old_end = int(snap_exon.get("end"))
        if new_start == old_start and new_end == old_end:
            continue
        snap_exon["start"] = new_start
        snap_exon["end"] = new_end
        length = new_end - new_start + 1
        snap_exon["cdna_end"] = snap_exon.get("cdna_start", 1) + length - 1

        coding_start_gen = snap_exon.get("coding_start_genomic")
        coding_end_gen = snap_exon.get("coding_end_genomic")
        contains_coding = bool(snap_exon.get("contains_coding", True))
        try:
            coding_start_gen = int(coding_start_gen) if coding_start_gen is not None else None
            coding_end_gen = int(coding_end_gen) if coding_end_gen is not None else None
        except Exception:
            coding_start_gen = coding_end_gen = None
            contains_coding = False

        if coding_start_gen is None or coding_end_gen is None:
            ref_coding_start = ref_exon.get("coding_start_genomic")
            ref_coding_end = ref_exon.get("coding_end_genomic")
            if ref_coding_start is not None and ref_coding_end is not None:
                coding_start_gen = int(ref_coding_start)
                coding_end_gen = int(ref_coding_end)
                contains_coding = True

        if contains_coding and coding_start_gen is not None and coding_end_gen is not None:
            coding_start_gen = max(new_start, min(new_end, coding_start_gen))
            coding_end_gen = max(new_start, min(new_end, coding_end_gen))
            if coding_start_gen > coding_end_gen:
                contains_coding = False
                coding_start_gen = coding_end_gen = None
        else:
            coding_start_gen = coding_end_gen = None
            contains_coding = False

        if not contains_coding:
            snap_exon["coding_start"] = None
            snap_exon["coding_end"] = None
            snap_exon["coding_start_genomic"] = None
            snap_exon["coding_end_genomic"] = None
            snap_exon["contains_coding"] = False
        else:
            snap_exon["coding_start_genomic"] = coding_start_gen
            snap_exon["coding_end_genomic"] = coding_end_gen
            if strand == "+":
                coding_start_cdna = snap_exon["cdna_start"] + max(0, coding_start_gen - new_start)
                coding_end_cdna = snap_exon["cdna_start"] + max(0, coding_end_gen - new_start)
            else:
                coding_start_cdna = snap_exon["cdna_start"] + max(0, new_end - coding_start_gen)
                coding_end_cdna = snap_exon["cdna_start"] + max(0, new_end - coding_end_gen)
            coding_start_cdna = max(snap_exon["cdna_start"], min(snap_exon["cdna_end"], coding_start_cdna))
            coding_end_cdna = max(snap_exon["cdna_start"], min(snap_exon["cdna_end"], coding_end_cdna))
            if coding_start_cdna > coding_end_cdna:
                snap_exon["coding_start"] = None
                snap_exon["coding_end"] = None
                snap_exon["coding_start_genomic"] = None
                snap_exon["coding_end_genomic"] = None
                snap_exon["contains_coding"] = False
            else:
                snap_exon["coding_start"] = coding_start_cdna
                snap_exon["coding_end"] = coding_end_cdna
                snap_exon["contains_coding"] = True

        _update_annotation(pos + 1, new_start, new_end)

    annotation["exons"] = annotation_exons

    sites = snap_entry.get("sites")
    if isinstance(sites, list):
        exon_coords: Dict[int, Tuple[int, int]] = {}
        for exon in exons_tx:
            try:
                idx = int(exon.get("index"))
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                continue
            exon_coords[idx] = (start, end)
        for site in sites:
            try:
                idx = int(site.get("exon_index"))
            except Exception:
                continue
            coords = exon_coords.get(idx)
            if not coords:
                continue
            start, end = coords
            if strand == "+":
                site["acceptor"] = start
                site["donor"] = end
            else:
                site["acceptor"] = end
                site["donor"] = start


def _apply_initial_tiling_filters(tiles_json_path: str, constraints: Optional[Dict[str, Any]] = None,
                                 *, minimum_regions=None) -> Optional[Dict[str, Any]]:
    """Split tiling output into initial filter buckets and persist them alongside the source file."""

    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles_payload = json.load(handle)
    except Exception as exc:
        print(f"[warn] Unable to load tiles JSON for initial filtering: {exc}")
        return {"error": f"load_failed: {exc}"}

    rows = tiles_payload.get("rows") or []
    schema = tiles_payload.get("schema") or {}
    base_dir = os.path.dirname(tiles_json_path)

    gc_min_pct = 30.0
    gc_max_pct = 65.0
    gc_min_exclusive = False
    gc_max_exclusive = False
    binding_limit: Optional[int] = None
    homopolymer_limits: Dict[str, int] = {}
    allow_homopolymers = False
    if isinstance(constraints, dict) and constraints:
        allow_homopolymers = _coerce_bool(
            constraints.get("allow_homopolymer_runs")
        ) is True
        norm_gc_min, norm_gc_max = get_gc_bounds(constraints, default_min=gc_min_pct / 100.0, default_max=gc_max_pct / 100.0)
        gc_min_inclusive, gc_max_inclusive = get_gc_inclusive_flags(constraints)
        gc_min_exclusive = not gc_min_inclusive
        gc_max_exclusive = not gc_max_inclusive
        gc_min_pct = norm_gc_min * 100.0
        gc_max_pct = norm_gc_max * 100.0
        binding_limit = get_max_binding_sites(constraints)
        homopolymer_limits = get_homopolymer_per_base_limits(
            constraints,
            fallback_default=DEFAULT_HOMOPOLYMER_LIMIT,
        )

    no_homopolymer_fail: List[Dict[str, Any]] = []
    gc_fail: List[Dict[str, Any]] = []
    binding_fail: List[Dict[str, Any]] = []
    passed: List[Dict[str, Any]] = []

    for row in rows:
        if allow_homopolymers:
            no_homo_ok = True
        else:
            seq_value = candidate_constraint_sequence(row)
            if homopolymer_limits and seq_value:
                no_homo_ok = sequence_passes_homopolymer_limits(seq_value, homopolymer_limits)
            else:
                no_homo_raw = str(row.get("No_homopolymer", "")).strip().lower()
                no_homo_ok = no_homo_raw == "true"

        gc_value = row.get("GC")
        gc_float: Optional[float] = None
        try:
            gc_float = float(str(gc_value))
        except Exception:
            gc_float = None

        gc_percent: Optional[float] = None
        if gc_float is not None:
            gc_percent = gc_float * 100 if gc_float <= 1 else gc_float

        gc_ok = gc_percent is not None
        if gc_ok:
            if gc_min_exclusive:
                gc_ok = gc_percent > gc_min_pct
            else:
                gc_ok = gc_percent >= gc_min_pct
        if gc_ok:
            if gc_max_exclusive:
                gc_ok = gc_percent < gc_max_pct
            else:
                gc_ok = gc_percent <= gc_max_pct

        binding_ok = True
        if binding_limit is not None:
            binding_val = get_binding_count_from_row(row)
            source_text = " ".join(
                str(row.get(key) or "")
                for key in ("source", "source_modality", "Source", "modality")
            ).lower()
            binding_count_deferred = binding_val is None and "gapmer" in source_text
            binding_ok = binding_count_deferred or (
                binding_val is not None and binding_val <= binding_limit
            )

        fail_homo = not no_homo_ok
        fail_gc = not gc_ok
        fail_binding = not binding_ok

        if fail_homo:
            no_homopolymer_fail.append(row)
        if fail_gc:
            gc_fail.append(row)
        if fail_binding:
            binding_fail.append(row)
        if not (fail_homo or fail_gc or fail_binding):
            passed.append(row)

    minimum_recovery = {}
    if minimum_regions:
        from aso_agents.candidate_minimums import select_default_gc_supplements
        other_failures = {id(row) for row in [*no_homopolymer_fail, *binding_fail]}
        eligible_gc = [row for row in gc_fail if id(row) not in other_failures]
        additions, minimum_recovery = select_default_gc_supplements(
            passed, eligible_gc, constraints or {}, minimum_regions,
            _tile_row_overlap_intervals, (gc_min_pct / 100, gc_max_pct / 100))
        retained_ids = {id(eligible_gc[index]) for index, _row in additions}
        passed.extend(row for _index, row in additions)
        gc_fail = [row for row in gc_fail if id(row) not in retained_ids]

    def _write_subset(sub_rows: List[Dict[str, Any]], filename: str) -> str:
        subset_payload = {
            "schema": deepcopy(schema),
            "rows": sub_rows,
        }
        output_path = os.path.join(base_dir, filename)
        write_tile_table(output_path, subset_payload)
        return output_path

    summary = {
        "passed": {
            "count": len(passed),
            "path": _write_subset(passed, "initial_filtering_tiles.json"),
        },
        "filtered_no_homopolymer": {
            "count": len(no_homopolymer_fail),
            "path": _write_subset(no_homopolymer_fail, "filtered_no_homopolymer.json"),
        },
        "filtered_gc_out_of_range": {
            "count": len(gc_fail),
            "path": _write_subset(gc_fail, "filtered_gc_out_of_range.json"),
        },
        "constraint_summary": {
            "gc_min_percent": round(gc_min_pct, 2),
            "gc_max_percent": round(gc_max_pct, 2),
            "gc_fraction": {"min":gc_min_pct / 100.0,"max":gc_max_pct / 100.0,
                            "min_inclusive":not gc_min_exclusive,"max_inclusive":not gc_max_exclusive},
            "gc_min_exclusive": gc_min_exclusive,
            "gc_max_exclusive": gc_max_exclusive,
            "max_binding_sites": binding_limit,
        },
        "total_rows": len(rows),
    }
    if binding_limit is not None:
        summary["filtered_binding_sites_exceed"] = {
            "count": len(binding_fail),
            "path": _write_subset(binding_fail, "filtered_binding_sites_exceed.json"),
        }
    if minimum_recovery:
        summary["default_gc_minimum_recovery"] = minimum_recovery

    status_parts = [
        "[info] Initial tiling filters applied:",
        f"kept={summary['passed']['count']}",
        f"no_homopolymer_filtered={summary['filtered_no_homopolymer']['count']}",
        f"gc_filtered={summary['filtered_gc_out_of_range']['count']}",
    ]
    if binding_limit is not None:
        status_parts.append(f"binding_filtered={len(binding_fail)} (max={binding_limit})")
    print(" ".join(status_parts))

    return summary


def _normalize_transcript_id(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text.split('.', 1)[0]


def _select_primary_transcript(
    structured_goal: Dict[str, Any],
    all_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Choose the primary transcript for gapmer tiling.

    Priority:
    1) transcript_lock through an attested exact alias (unresolved stays explicit)
    2) Single declared program reference or requested isoform label
    3) Canonical/MANE from full transcript set
    4) First non-SnapGene entry with transcript_id
    5) First entry with transcript_id
    6) transcript_lock fallback
    """
    isoform_transcripts = structured_goal.get("isoform_transcripts")
    lock_value = structured_goal.get("transcript_lock", {}).get("value") if isinstance(structured_goal.get("transcript_lock"), dict) else None
    normalized_lock = _normalize_transcript_id(lock_value)
    from aso_agents.gapmer_selectivity import resolve_catalog_label
    catalog = isoform_transcripts if isinstance(isoform_transcripts, dict) else {}

    def attested_reference(reference):
        label = resolve_catalog_label(reference, catalog, catalog)
        if label is not None:
            entry = catalog[label]
            return entry.get("transcript_id") or entry.get("id") or reference, label
        return None

    if lock_value:
        matched = attested_reference(lock_value)
        if matched:
            return matched
        lock = structured_goal.get("transcript_lock") or {}
        if lock.get("kind") in {"explicit_id", "reference_accession"} or _looks_like_refseq_transcript_accession(lock_value):
            # An unresolved explicit identifier is not permission to substitute
            # a canonical (possibly protected) transcript. Resolution owns it.
            return lock_value, None

    references = set()
    for program in structured_goal.get("design_programs") or []:
        if isinstance(program, dict):
            cohort = program.get("transcript_ids") or []
            references.update(str(value) for value in
                [program.get("transcript_id"), *(cohort if isinstance(cohort, list) else [cohort])] if value)
    resolved_references = [attested_reference(value) for value in references]
    if resolved_references and all(value is not None for value in resolved_references):
        if len({value[0] for value in resolved_references}) == 1:
            return resolved_references[0]
    elif len(references) == 1:
        return next(iter(references)), None

    entries: List[Tuple[str, Optional[str], Dict[str, Any]]] = []
    if isinstance(isoform_transcripts, dict):
        for iso_label, details in isoform_transcripts.items():
            if not isinstance(details, dict):
                continue
            tx_id = details.get("transcript_id") or details.get("id")
            if not tx_id and isinstance(details.get("metadata"), dict):
                tx_id = details["metadata"].get("id")
            entries.append((iso_label, tx_id, details))

    # Bring in full transcript catalog (label = transcript_id) for canonical selection if needed
    if isinstance(all_transcripts, dict):
        for tx_id, details in all_transcripts.items():
            entries.append((tx_id, tx_id, details))

    # First pass: honor lock if it matches any entry
    if normalized_lock:
        for iso_label, tx_id, _details in entries:
            normalized_tx = _normalize_transcript_id(tx_id)
            if normalized_tx and normalized_tx == normalized_lock:
                return tx_id or lock_value or normalized_lock, iso_label

    requested_isoforms = structured_goal.get("requested_isoform_labels")
    if isinstance(requested_isoforms, list) and len(requested_isoforms) == 1:
        req_label = str(requested_isoforms[0])
        for iso_label, tx_id, _details in entries:
            if iso_label == req_label:
                return tx_id, iso_label

    def _is_canonical(metadata: Dict[str, Any]) -> bool:
        flags = (
            metadata.get("is_canonical"),
            metadata.get("is_mane_select") or metadata.get("mane_select") or metadata.get("MANE_Select"),
        )
        return any(bool(f) for f in flags)

    # Prefer canonical/MANE when available from the full set
    for iso_label, tx_id, details in entries:
        if not tx_id:
            continue
        metadata = details.get("metadata") if isinstance(details.get("metadata"), dict) else {}
        if _is_canonical(metadata):
            return tx_id, iso_label

    # Prefer real Ensembl/Gencode transcripts over synthetic SnapGene placeholders
    for iso_label, tx_id, details in entries:
        if not tx_id:
            continue
        if str(tx_id).startswith("SNAPGENE::"):
            continue
        metadata = details.get("metadata") if isinstance(details.get("metadata"), dict) else {}
        source = str(metadata.get("source") or "").lower()
        if "snapgene" in source:
            continue
        return tx_id, iso_label

    # If nothing else available, fall back to the first entry with a transcript id
    for iso_label, tx_id, _ in entries:
        if tx_id:
            return tx_id, iso_label

    # Ultimately fall back to the lock value (if present) or None
    if normalized_lock:
        return lock_value or normalized_lock, None
    return None, None


def _recommend_transcript_for_splice_eval(
    structured_goal: Dict[str, Any],
    *,
    user_request: str,
    allow_interactive: bool,
) -> Tuple[Optional[str], Optional[str]]:
    """Return the transcript ID and the basis for a noninteractive choice."""
    def _normalize_choice(value: Optional[str]) -> Optional[str]:
        norm = _normalize_transcript_id(value)
        return norm if norm else None

    gene = structured_goal.get("gene_symbol")
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")
    transcripts: List[Dict[str, Any]] = []
    try:
        if gene:
            tx_listing = list_transcripts(symbol=str(gene), species=species, gene_id=gene_id)
            transcripts = tx_listing.get("transcripts") if isinstance(tx_listing, dict) else []
    except Exception as exc:
        print(f"[warn] Transcript listing failed: {exc}")
        transcripts = []

    def _find_transcript_id(candidate_id: Optional[str]) -> Optional[str]:
        if not candidate_id or not transcripts:
            return None
        base = candidate_id.split(".", 1)[0]
        for tx in transcripts:
            tid = tx.get("id") if isinstance(tx, dict) else None
            if not tid:
                continue
            tid_base = tid.split(".", 1)[0]
            if tid == candidate_id or tid_base == base:
                return tid
        return None

    def _pick_canonical() -> Tuple[Optional[str], str]:
        for entry in transcripts:
            if not isinstance(entry, dict):
                continue
            if entry.get("is_mane_select") or entry.get("mane_select"):
                return _normalize_choice(entry.get("id")), "automatic_mane_select"
        for entry in transcripts:
            if not isinstance(entry, dict):
                continue
            if entry.get("is_canonical"):
                return _normalize_choice(entry.get("id")), "automatic_canonical"
        # Longest fallback
        longest = None
        longest_len = -1
        for entry in transcripts:
            if not isinstance(entry, dict):
                continue
            tid = entry.get("id")
            length = entry.get("length")
            if not tid:
                continue
            try:
                length_val = int(length)
            except Exception:
                length_val = -1
            if length_val > longest_len:
                longest_len = length_val
                longest = tid
        return _normalize_choice(longest), "automatic_listed_length"

    # Build a descriptive label for web search / auto-match.
    isoform_label = None
    objectives = structured_goal.get("splice_isoform_objectives") or []
    if objectives and isinstance(objectives, list):
        for obj in objectives:
            if isinstance(obj, dict) and obj.get("isoform_label"):
                isoform_label = str(obj.get("isoform_label"))
                break
    if not isoform_label:
        explicit_targets = structured_goal.get("explicit_splice_targets") or []
        if isinstance(explicit_targets, list) and explicit_targets:
            target = explicit_targets[0] if isinstance(explicit_targets[0], dict) else None
            if isinstance(target, dict):
                chrom = target.get("chrom")
                start = target.get("start")
                end = target.get("end")
                if chrom and start and end:
                    isoform_label = f"transcript spanning {chrom}:{start}-{end}"
    if not isoform_label:
        isoform_label = user_request or ""

    recommended_id = None
    recommended_rationale = ""
    canonical_id, origin = _pick_canonical()

    if gene and isoform_label:
        try:
            match = auto_match_isoform_transcript(
                str(gene),
                str(isoform_label),
                transcripts,
                objective=objectives[0] if isinstance(objectives, list) and objectives else None,
                species=species,
            )
        except Exception:
            match = None
        if isinstance(match, dict):
            match_tid = match.get("transcript_id")
            matched = _find_transcript_id(match_tid)
            if matched:
                recommended_id = _normalize_choice(matched)
                if recommended_id:
                    origin = "automatic_description_match"
                recommended_rationale = str(match.get("rationale") or "").strip()

    if not recommended_id:
        recommended_id = canonical_id

    if not allow_interactive:
        return recommended_id, origin if recommended_id else None

    print("\nTranscript recommendation for splice evaluation:")
    if recommended_id:
        print(f"  Recommended: {recommended_id}")
        if recommended_rationale:
            print(f"  Why: {recommended_rationale}")
    if canonical_id and canonical_id != recommended_id:
        print(f"  Canonical: {canonical_id}")

    if not recommended_id and not canonical_id:
        response = input("Paste an ENST ID to continue, or type 'skip' to disable splice eval: ").strip()
        if not response or response.lower() in {"skip", "omit", "no"}:
            return None, None
        return _normalize_choice(response), None

    response = input("Use recommended transcript? [Y/canonical/other/skip]: ").strip().lower()
    if not response or response in {"y", "yes"}:
        return recommended_id, None
    if response in {"canonical", "c"}:
        return canonical_id, None
    if response in {"skip", "omit", "no"}:
        return None, None
    # Treat anything else as a transcript ID
    return _normalize_choice(response), None


def _sanitize_label(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", label.strip().lower())
    cleaned = cleaned.strip("_")
    return cleaned or "site"


def _build_splice_sites_for_eval(structured_goal: Dict[str, Any], isoform_label: Optional[str], window_bp: int) -> List[Dict[str, Any]]:
    from aso_agents.preservation import include_preserved_exon_boundaries
    from aso_agents.splice_safeguards import include_neighborhood_measurements
    def with_monitoring(sites, intervals=()):
        return include_neighborhood_measurements(structured_goal,
            include_preserved_exon_boundaries(structured_goal, sites, window_bp=window_bp),
            window_bp=window_bp, intervals=intervals)
    explicit_targets = _normalize_explicit_splice_targets(structured_goal, structured_goal.get("isoform_transcripts") or {})
    if explicit_targets:
        sites: List[Dict[str, Any]] = []
        for idx, target in enumerate(explicit_targets, start=1):
            chrom_entry = target.get("chrom")
            start, end = _explicit_target_effective_span(target)
            strand_entry = target.get("strand") or "+"
            if chrom_entry is None or start is None or end is None:
                continue
            span_start = min(int(start), int(end))
            span_end = max(int(start), int(end))
            if strand_entry == "-":
                acceptor_pos = span_end
                donor_pos = span_start
            else:
                acceptor_pos = span_start
                donor_pos = span_end
            exon_idx = target.get("exon_label")
            label_base = target.get("label") or f"explicit_{idx}"
            for site_kind, pos in (("acceptor", acceptor_pos), ("donor", donor_pos)):
                canonical_label = f"{site_kind}@{pos}"
                sites.append({
                    "label": canonical_label,
                    "display_label": canonical_label,
                    "site_kind": site_kind,
                    "exon_index": exon_idx,
                    "isoform_label": target.get("isoform_label"),
                    "delta_direction": target.get("desired_delta"),
                    "window_bp": window_bp,
                    "uniqueness": "unique" if target.get("isoform_label") else None,
                    "covers_all_isoforms": bool(not target.get("isoform_label")),
                    "present_in": [target.get("isoform_label")] if target.get("isoform_label") else None,
                    "absent_in": None,
                    "canonical_label": canonical_label,
                    "fallback_display_label": label_base,
                    "acceptor": {
                        "chrom": chrom_entry,
                        "position": acceptor_pos,
                        "start": max(1, acceptor_pos - window_bp),
                        "end": acceptor_pos + window_bp,
                        "window_bp": window_bp,
                        "strand": strand_entry,
                    },
                    "donor": {
                        "chrom": chrom_entry,
                        "position": donor_pos,
                        "start": max(1, donor_pos - window_bp),
                        "end": donor_pos + window_bp,
                        "window_bp": window_bp,
                        "strand": strand_entry,
                    },
                })
        if sites:
            intervals = [(str(t["chrom"]).removeprefix("chr"), t["strand"], t["start"], t["end"])
                         for t in explicit_targets]
            return with_monitoring(sites, intervals)
    plan = structured_goal.get("splice_site_plan") or []
    if not isinstance(plan, list) or not plan:
        return []

    targeted_label = isoform_label
    sites: List[Dict[str, Any]] = []
    isoform_transcripts = structured_goal.get("isoform_transcripts") or {}
    from aso_agents.splice_reference_scope import measurement_site_exon_membership

    for entry in plan:
        if not isinstance(entry, dict):
            continue
        exon_indices = entry.get("exon_indices") or {}
        present_in = entry.get("present_in") or []
        if not present_in or any(label not in exon_indices for label in present_in):
            resolved = measurement_site_exon_membership(entry, isoform_transcripts)
            present_in = present_in or list(resolved)
            exon_indices = {**resolved, **exon_indices}
        selected_iso = None
        if targeted_label:
            if targeted_label in present_in:
                selected_iso = targeted_label
            else:
                continue
        else:
            selected_iso = present_in[0] if present_in else None

        if not selected_iso:
            continue

        isoform_details = isoform_transcripts.get(selected_iso) if isinstance(isoform_transcripts, dict) else None

        chrom_hint = entry.get("chrom")
        strand_hint = entry.get("strand") or "+"
        exon_lookup: Dict[int, Dict[str, Any]] = {}
        if isinstance(isoform_details, dict):
            chrom_hint = isoform_details.get("chrom") or chrom_hint
            strand_hint = isoform_details.get("strand") or strand_hint
            for exon in isoform_details.get("exons_tx") or []:
                if not isinstance(exon, dict):
                    continue
                try:
                    idx = int(exon.get("index"))
                except Exception:
                    continue
                exon_lookup[idx] = exon

        def _junctions_for_exon(exon_idx: int) -> Tuple[Optional[int], Optional[int]]:
            exon = exon_lookup.get(exon_idx)
            if not exon:
                return None, None
            try:
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                return None, None
            strand_local = (exon.get("strand") or strand_hint or "+")
            strand_local = str(strand_local).strip()
            if strand_local in ("-", "-1"):
                acceptor = end
                donor = start
            else:
                acceptor = start
                donor = end
            return acceptor, donor

        explicit_start = entry.get("explicit_start")
        explicit_end = entry.get("explicit_end")
        acceptor_pos = None
        donor_pos = None
        exon_idx = exon_indices.get(selected_iso)
        if isinstance(explicit_start, int) and isinstance(explicit_end, int):
            span_start = min(explicit_start, explicit_end)
            span_end = max(explicit_start, explicit_end)
            if (entry.get("strand") or strand_hint or "+") in ("-", "-1"):
                acceptor_pos = span_end
                donor_pos = span_start
            else:
                acceptor_pos = span_start
                donor_pos = span_end
        else:
            try:
                exon_idx = int(exon_idx)
            except Exception:
                exon_idx = None
            if exon_idx is None:
                continue

            acceptor_pos, donor_pos = _junctions_for_exon(exon_idx)
            if acceptor_pos is None or donor_pos is None:
                # fall back to plan-provided position for whichever site we have
                try:
                    fallback_pos = int(entry.get("position"))
                except Exception:
                    fallback_pos = None
                if fallback_pos is None:
                    continue
                if (entry.get("site") or "").lower() == "donor":
                    donor_pos = fallback_pos
                    acceptor_pos = fallback_pos
                else:
                    acceptor_pos = fallback_pos
                    donor_pos = fallback_pos

        site_kind = (entry.get("site") or "").strip().lower()
        chrom_entry = entry.get("chrom") or chrom_hint
        strand_entry = entry.get("strand") or strand_hint or "+"
        covers_all = bool(entry.get("covers_all_isoforms"))
        if covers_all:
            fallback_display = f"exon {exon_idx} shared {site_kind}".strip()
        else:
            fallback_display = f"exon {exon_idx} {selected_iso} {site_kind}".strip()

        canonical_label = None
        if site_kind in {"acceptor", "donor"}:
            pos_for_label = acceptor_pos if site_kind == "acceptor" else donor_pos
            if pos_for_label is not None:
                canonical_label = f"{site_kind}@{pos_for_label}"

        label_display = canonical_label or fallback_display
        label_key = _sanitize_label(fallback_display)

        acceptor_window = {
            "chrom": chrom_entry,
            "position": acceptor_pos,
            "start": max(1, acceptor_pos - window_bp),
            "end": acceptor_pos + window_bp,
            "window_bp": window_bp,
            "strand": strand_entry,
        }
        donor_window = {
            "chrom": chrom_entry,
            "position": donor_pos,
            "start": max(1, donor_pos - window_bp),
            "end": donor_pos + window_bp,
            "window_bp": window_bp,
            "strand": strand_entry,
        }

        sites.append(
            {
                "label": label_key,
                "display_label": label_display,
                "site_kind": site_kind,
                "exon_index": exon_idx,
                "isoform_label": selected_iso,
                "delta_direction": entry.get("delta_direction"),
                "window_bp": window_bp,
                "uniqueness": entry.get("uniqueness"),
                "covers_all_isoforms": covers_all,
                "present_in": list(present_in),
                "absent_in": entry.get("absent_in"),
                "canonical_label": canonical_label,
                "fallback_display_label": fallback_display if fallback_display != label_display else None,
                "acceptor": acceptor_window,
                "donor": donor_window,
            }
        )

    return with_monitoring(sites)


def _build_strategy_label_aliases(structured_goal: Dict[str, Any]) -> Dict[str, str]:
    plan = structured_goal.get("splice_site_plan") or []
    if not isinstance(plan, list):
        return {}

    aliases: Dict[str, str] = {}

    def _add_alias(alias: Optional[str], canonical: str) -> None:
        if not alias:
            return
        alias_norm = str(alias).strip()
        if not alias_norm:
            return
        aliases.setdefault(alias_norm.lower(), canonical)

    for entry in plan:
        if not isinstance(entry, dict):
            continue
        site_kind = (entry.get("site") or "").strip().lower()
        if site_kind not in {"acceptor", "donor"}:
            continue
        position_raw = entry.get("position")
        try:
            position = int(position_raw)
        except Exception:
            continue
        canonical = f"{site_kind}@{position}"
        _add_alias(canonical, canonical)

        chrom_raw = entry.get("chrom")
        chrom = str(chrom_raw).strip() if chrom_raw else ""
        if chrom:
            _add_alias(f"{site_kind}@{chrom}:{position}", canonical)
            _add_alias(f"{site_kind}@{chrom.lower()}:{position}", canonical)

        exon_indices = entry.get("exon_indices")
        if not isinstance(exon_indices, dict):
            exon_indices = {}

        iso_aliases: List[Tuple[str, Optional[int]]] = []
        for iso_label, exon_val in exon_indices.items():
            iso = str(iso_label).strip()
            if not iso:
                continue
            try:
                exon_idx = int(exon_val)
            except Exception:
                exon_idx = None
            iso_aliases.append((iso, exon_idx))

        for iso, exon_idx in iso_aliases:
            _add_alias(f"{iso} {site_kind}@{position}", canonical)
            _add_alias(f"{iso}_{site_kind}@{position}", canonical)
            _add_alias(f"{iso}:{site_kind}", canonical)
            _add_alias(f"{iso}_{site_kind}", canonical)
            if exon_idx is not None:
                _add_alias(f"exon {exon_idx} {iso} {site_kind}", canonical)
                _add_alias(f"{iso} exon {exon_idx} {site_kind}", canonical)
                _add_alias(f"{iso}_E{exon_idx}_{site_kind}", canonical)
                if chrom:
                    _add_alias(f"{iso}_E{exon_idx}_{site_kind}_chr{chrom}_{position}", canonical)
                    _add_alias(f"{iso}_E{exon_idx}_{site_kind}_chr{chrom.lower()}_{position}", canonical)

        if entry.get("covers_all_isoforms") and iso_aliases:
            for _, exon_idx in iso_aliases:
                if exon_idx is None:
                    continue
                _add_alias(f"exon {exon_idx} shared {site_kind}", canonical)
                break

    return aliases


def _reconcile_inferred_mane_reference(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    user_evidence_text: str,
) -> bool:
    """Bind an unaccessioned MANE request to the installed annotation.

    Transcript IDs written by intake are model inferences unless the original
    user or an external clarification actually supplied them.  This applies
    to design and evaluation programs as well as splice objectives.
    """
    evidence = str(user_evidence_text or "")
    if "mane select" not in evidence.casefold():
        return False
    if program_rules._extract_explicit_transcript_accessions_from_text(evidence):
        return False
    gene = str(structured_goal.get("gene_symbol") or "").strip()
    gene_id = str(structured_goal.get("gene_id") or "").strip()
    species = str(structured_goal.get("species") or "").strip()
    if not gene or not species:
        return False
    transcripts = local_reference_gene_transcripts(
        species, gene_id=gene_id, gene_symbol=gene,
    )
    selected = [
        item for item in transcripts
        if item.get("is_mane_select") and item.get("versioned_id")
    ]
    if len(selected) != 1:
        return False
    selected_id = str(selected[0]["versioned_id"])
    transcript_fields = {
        "transcript_id", "target_transcript_id", "reference_transcript_id",
        "ensembl_transcript_id", "reference_accession",
    }
    inferred: Set[str] = set()

    def _collect(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in transcript_fields and isinstance(item, str):
                    candidate = item.strip()
                    if candidate and candidate != selected_id and (
                        _looks_like_ensembl_transcript_accession(candidate)
                        or candidate.upper().startswith(("NM_", "NR_", "XM_", "XR_"))
                    ):
                        inferred.add(candidate)
                elif isinstance(item, (dict, list)):
                    _collect(item)
        elif isinstance(value, list):
            for item in value:
                _collect(item)

    for field in (
        "transcript_id", "design_programs", "evaluation_targets",
        "splice_isoform_objectives", "steric_design_jobs",
    ):
        if field in structured_goal:
            _collect({field: structured_goal[field]})
    if len({item.split(".", 1)[0].casefold() for item in inferred}) > 1:
        # Distinct inferred IDs may encode distinct biological objectives in
        # any task family; do not collapse them into one MANE reference.
        return False
    old_ids = sorted(inferred)
    if old_ids:
        old_ids_folded = {item.casefold() for item in old_ids}
        def _replace(value: Any) -> Any:
            if isinstance(value, dict):
                for key, item in value.items():
                    value[key] = _replace(item)
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    value[index] = _replace(item)
            elif isinstance(value, str) and value.casefold() in old_ids_folded:
                return selected_id
            return value
        _replace(structured_goal)
        _replace(final_payload)
    for container in (structured_goal, final_payload):
        primary_targets = [
            item for item in container.get("evaluation_targets") or []
            if isinstance(item, dict) and item.get("objective_type") == "primary_outcome"
        ]
        if len(primary_targets) == 1:
            primary = primary_targets[0]
            current = str(primary.get("transcript_id") or "").strip()
            if current and not _looks_like_ensembl_transcript_accession(current) and not current.upper().startswith(("NM_", "NR_", "XM_", "XR_")):
                primary["transcript_id"] = selected_id
        container["transcript_id"] = selected_id
        if str(container.get("isoform_scope_source") or "") == "user_specified":
            container["isoform_scope_source"] = "reference_annotation"
        lock = container.get("transcript_lock")
        lock_value = str(lock.get("value") or "").strip() if isinstance(lock, dict) else ""
        if isinstance(lock, dict) and (
            str(lock.get("source") or "") in {"user_request", "explicit_request_text"}
            or (lock_value and not _looks_like_ensembl_transcript_accession(lock_value)
                and not lock_value.upper().startswith(("NM_", "NR_", "XM_", "XR_")))
        ):
            container.pop("transcript_lock", None)
            if container.get("transcript_policy") == "user_locked":
                container.pop("transcript_policy", None)
    final_payload.setdefault("isoform_resolution_notes", {})["mane_reference_attested"] = {
        "discarded_model_accessions": old_ids,
        "selected_transcript_id": selected_id,
        "source": str(selected[0].get("reference_annotation") or "local_gtf"),
    }
    if isinstance(final_payload.get("structured_goal"), dict):
        final_payload["structured_goal"] = deepcopy(structured_goal)
    return True


def _reconcile_inferred_splice_reference(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    transcripts: List[Dict[str, Any]],
    user_evidence_text: str,
) -> None:
    """Keep model-selected splice references within the resolved gene catalog.

    The intake model may populate a concrete accession while the user names
    only a transcript policy (for example MANE Select). An accession absent
    from the same-gene catalog is not user supplied merely because the model
    wrote ``isoform_scope_source=user_specified``. Reconcile only the safe
    single-reference case; multiple distinct invalid IDs require clarification.
    """
    objectives = structured_goal.get("splice_isoform_objectives")
    if not isinstance(objectives, list):
        return
    fields = (
        "ensembl_transcript_id", "transcript_id", "target_transcript_id",
        "reference_transcript_id", "reference_accession", "isoform_label",
    )
    inferred: Set[str] = set()
    for objective in objectives:
        if not isinstance(objective, dict):
            continue
        for field in fields:
            value = str(objective.get(field) or "").strip()
            if _looks_like_ensembl_transcript_accession(value):
                if _find_transcript_by_id(transcripts, value) is None:
                    inferred.add(value)
    if not inferred:
        return

    # Live catalogs can advance a transcript version while the configured
    # annotation still contains the exact requested version. Resolve against
    # that same-gene annotation before declaring a user identity invalid. This
    # is the reference source used by get_transcript_structure downstream.
    species = str(structured_goal.get('species') or '').strip()
    gene = str(structured_goal.get('gene_symbol') or '').strip()
    if species and gene:
        local = local_reference_gene_transcripts(
            species, gene_id=str(structured_goal.get('gene_id') or ''), gene_symbol=gene)
        restored = []
        for value in sorted(inferred):
            match = _find_transcript_by_id(local, value)
            if match is not None:
                transcripts.append(deepcopy(match))
                restored.append({'requested_transcript_id':value,
                                 'reference_annotation':match.get('reference_annotation'),
                                 'versioned_id':match.get('versioned_id')})
        if restored:
            final_payload.setdefault('isoform_resolution_notes', {})['exact_local_references'] = restored
            inferred -= {item['requested_transcript_id'] for item in restored}
        if not inferred:
            return

    if any(isinstance(obj, dict) and catalog_path(obj, structured_goal)
           and str(obj.get("transcript_id") or "").strip() in inferred for obj in objectives):
        raise AnnotationCatalogError("names a transcript absent from the resolved gene. Check the gene and transcript version.")

    user_accessions = {
        value.split(".", 1)[0].casefold()
        for value in program_rules._extract_explicit_transcript_accessions_from_text(user_evidence_text)
    }
    if any(value.split(".", 1)[0].casefold() in user_accessions for value in inferred):
        raise RuntimeError(
            "isoform_resolution_failed: user-supplied transcript accession conflicts with the resolved gene transcript catalog"
        )
    if len(inferred) != 1:
        raise RuntimeError(
            "isoform_resolution_failed: multiple model-inferred transcript references are absent from the resolved gene catalog"
        )
    if len(objectives) != 1:
        # A mixed set can intentionally name one concrete reference beside a
        # separate default exon objective. Rewriting that concrete scope would
        # collapse distinct biological objectives, so retain existing behavior.
        return

    selected = _select_default_splice_context_transcript(transcripts)
    requested_mane = "mane select" in str(user_evidence_text or "").casefold()
    if requested_mane:
        selected = next(
            (entry for entry in transcripts if _is_default_splice_context_transcript_candidate(entry)
             and (entry.get("is_mane_select") or entry.get("mane_select"))),
            None,
        )
    selected_id = str((selected or {}).get("id") or "").strip()
    if not selected_id:
        raise RuntimeError(
            "isoform_resolution_failed: no annotated transcript satisfies the requested reference policy"
        )
    old_id = next(iter(inferred))

    def _replace(value: Any) -> Any:
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = _replace(item)
            return value
        if isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = _replace(item)
            return value
        if isinstance(value, str) and value.casefold() == old_id.casefold():
            return selected_id
        return value

    _replace(structured_goal)
    _replace(final_payload)
    for container in (structured_goal, final_payload):
        if str(container.get("isoform_scope_source") or "") == "user_specified":
            container["isoform_scope_source"] = "reference_annotation"
        lock = container.get("transcript_lock")
        if isinstance(lock, dict) and str(lock.get("source") or "") in {
            "user_request", "explicit_request_text",
        } and str(lock.get("value") or "").casefold() == selected_id.casefold():
            container.pop("transcript_lock", None)
            if container.get("transcript_policy") == "user_locked":
                container.pop("transcript_policy", None)
    final_payload.setdefault("isoform_resolution_notes", {})["inferred_reference_reconciled"] = {
        "discarded_model_accession": old_id,
        "selected_transcript_id": selected_id,
        "source": "resolved_gene_transcript_catalog",
    }


def _resolve_isoform_transcripts(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    allow_interactive: bool = True,
    *,
    user_request: Optional[str] = None,
    user_evidence_text: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    # A confirmed selection takes precedence over any cached inferred reference.
    # Apply before testing the resolution lock or reusing existing entries.
    from aso_agents.clarification_identity import (
        apply_confirmed_transcript_identities, declared_product_scope, unclaimed_products,
    )
    confirmations = _normalize_isoform_transcript_confirmation_items(
        structured_goal.get("isoform_transcript_confirmations")
        or final_payload.get("isoform_transcript_confirmations"))
    for container in (structured_goal, final_payload):
        apply_confirmed_transcript_identities(container, confirmations)
    explicit_context = _ensure_explicit_splice_target_context(structured_goal, final_payload)
    isoform_objectives = structured_goal.get("splice_isoform_objectives") or final_payload.get("splice_isoform_objectives") or []
    preservation_objectives = preservation_resolution_objectives(structured_goal)
    resolution_objectives = [*isoform_objectives, *preservation_objectives]
    product_scope = declared_product_scope(user_request or user_evidence_text, isoform_objectives)
    has_explicit_targets = bool(explicit_context) or bool(structured_goal.get("explicit_splice_targets"))
    if not resolution_objectives and not has_explicit_targets:
        return {}

    existing_isoforms = structured_goal.get("isoform_transcripts")
    if (
        structured_goal.get("isoform_resolution_locked")
        and not product_scope
        and isinstance(existing_isoforms, dict)
        and existing_isoforms
        and all(ref["resolution_status"] == "resolved" for ref in preservation_reference_context(structured_goal, existing_isoforms))
    ):
        verify_catalogs(structured_goal, resolution_objectives, existing_isoforms)
        from aso_agents.exon_nomenclature_context import prepare_goal_exon_nomenclature
        prepare_goal_exon_nomenclature(structured_goal)
        from aso_agents.exon_identity_clarification import require_resolved_exon_identities
        require_resolved_exon_identities(structured_goal)
        splice_plan, splice_comparisons = _compute_splice_site_plan(
            isoform_objectives,
            existing_isoforms,
            structured_goal,
        )
        steric_regions = _compute_steric_regions(splice_plan, existing_isoforms, structured_goal)
        strategy_analysis = _generate_splice_strategy_analysis(
            structured_goal,
            existing_isoforms,
            splice_plan,
            isoform_objectives,
            user_request=user_request,
        )
        result: Dict[str, Any] = {
            "isoform_transcripts": existing_isoforms,
            "splice_site_plan": splice_plan,
        }
        if splice_comparisons:
            result["splice_site_comparisons"] = splice_comparisons
        if steric_regions:
            result["steric_regions"] = steric_regions
        if isinstance(strategy_analysis, dict):
            if strategy_analysis.get("error"):
                result["splice_strategy_analysis_error"] = strategy_analysis
            else:
                result["splice_strategy_analysis"] = strategy_analysis
        final_payload["isoform_resolution"] = result
        return result

    if not resolution_objectives:
        if isinstance(existing_isoforms, dict) and existing_isoforms:
            _apply_explicit_exon_overrides(structured_goal, existing_isoforms)
            from aso_agents.exon_nomenclature_context import prepare_goal_exon_nomenclature
            prepare_goal_exon_nomenclature(structured_goal)
            from aso_agents.exon_identity_clarification import require_resolved_exon_identities
            require_resolved_exon_identities(structured_goal)
            skip_splice_strategy = _should_skip_splice_strategy(structured_goal)
            splice_plan: List[Dict[str, Any]] = []
            splice_comparisons: List[Dict[str, Any]] = []
            steric_regions: Optional[Dict[str, Any]] = None
            strategy_analysis: Optional[Dict[str, Any]] = None
            if not skip_splice_strategy:
                splice_plan, splice_comparisons = _compute_splice_site_plan(
                    [],
                    existing_isoforms,
                    structured_goal,
                )
                steric_regions = _compute_steric_regions(splice_plan, existing_isoforms, structured_goal)
                strategy_analysis = _generate_splice_strategy_analysis(
                    structured_goal,
                    existing_isoforms,
                    splice_plan,
                    [],
                    user_request=user_request,
                )

            result = {
                "isoform_transcripts": _summarize_isoform_transcripts(existing_isoforms),
                "splice_site_plan": splice_plan,
            }
            if splice_comparisons:
                result["splice_site_comparisons"] = splice_comparisons
            if steric_regions:
                result["steric_regions"] = steric_regions
            if isinstance(strategy_analysis, dict):
                if strategy_analysis.get("error"):
                    result["splice_strategy_analysis_error"] = strategy_analysis
                else:
                    result["splice_strategy_analysis"] = strategy_analysis
            final_payload["isoform_resolution"] = result
            return result
        return {}

    if (
        _splice_objectives_are_exon_only_placeholders(structured_goal)
        and not has_explicit_targets
        and not preservation_objectives
        and not (isinstance(existing_isoforms, dict) and existing_isoforms)
    ):
        structured_goal.setdefault("isoform_scope_source", "default_exon_splice_context")
        final_payload["isoform_scope_source"] = structured_goal["isoform_scope_source"]
        return {}

    species = normalize_species(structured_goal.get("species"))
    structured_goal["species"] = species
    gene = structured_goal.get("gene_symbol")
    if not gene:
        print("Gene symbol missing; skipping isoform resolution.")
        return None
    gene_id = structured_goal.get("gene_id")

    try:
        tx_listing = list_transcripts(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception as exc:  # pragma: no cover - network
        print(f"Failed to list transcripts for {gene}: {exc}")
        return None

    if isinstance(tx_listing, dict) and tx_listing.get("error"):
        print(f"Transcript listing error: {tx_listing.get('error')}")
        return None

    transcripts = tx_listing.get("transcripts") or []
    if not transcripts:
        print("No transcripts returned; skipping isoform resolution.")
        return None

    _reconcile_inferred_splice_reference(
        structured_goal,
        final_payload,
        transcripts,
        str(user_evidence_text if user_evidence_text is not None else user_request or ""),
    )
    # The reconciliation can replace an inferred objective identifier. Continue
    # with the updated objective tree rather than the pre-reconciliation alias.
    isoform_objectives = structured_goal.get("splice_isoform_objectives") or []
    resolution_objectives = [*isoform_objectives, *preservation_objectives]

    isoform_transcripts: Dict[str, Dict[str, Any]] = {}
    match_records: Dict[str, Dict[str, Any]] = {}
    recognized_isoforms: Set[str] = set()
    unresolved_details: Dict[str, str] = {}
    resolution_notes = final_payload.setdefault("isoform_resolution_notes", {})
    pending_confirmations: List[Dict[str, Any]] = []
    confirmation_items = _normalize_isoform_transcript_confirmation_items(
        structured_goal.get("isoform_transcript_confirmations")
        or final_payload.get("isoform_transcript_confirmations")
    )
    confirmation_by_isoform = {
        item["isoform_label"]: item for item in confirmation_items if item.get("isoform_label")
    }
    if product_scope:
        ids = next(iter(product_scope.values()))
        catalog = product_catalog(transcripts, ids)
        if not catalog:
            raise RuntimeError("isoform_resolution_failed: each declared product must match exactly "
                               "one transcript in the gene catalog, including any requested version")
        resolution_notes["declared_product_ids"] = list(ids)

    preseeded = structured_goal.get("preseeded_isoform_transcripts") or final_payload.get("preseeded_isoform_transcripts") or {}
    if isinstance(preseeded, dict):
        for iso_label, entry in preseeded.items():
            isoform_transcripts[iso_label] = entry
            recognized_isoforms.add(iso_label)
            match_records[iso_label] = {
                "method": entry.get("metadata", {}).get("source", "preseeded"),
                "confidence": "user_provided",
                "rationale": (
                    f"Derived from SnapGene file {entry.get('metadata', {}).get('snapgene_path')}"
                    if entry.get("metadata", {}).get("snapgene_path")
                    else "Provided via pre-seeded isoform transcript"
                ),
            }
        if preseeded:
            resolution_notes["preseeded_isoforms"] = list(preseeded.keys())

    objective_labels = {
        str(obj.get("isoform_label") or "").strip()
        for obj in resolution_objectives
        if isinstance(obj, dict) and str(obj.get("isoform_label") or "").strip()
    }
    if isinstance(existing_isoforms, dict):
        for iso_label, entry in existing_isoforms.items():
            iso_label_str = str(iso_label).strip()
            if not iso_label_str or iso_label_str not in objective_labels or iso_label_str in isoform_transcripts:
                continue
            if iso_label_str in product_scope:
                # Recheck both membership and delegation against the current
                # request and catalog, including after a resumed clarification.
                continue
            if not isinstance(entry, dict):
                continue
            isoform_transcripts[iso_label_str] = deepcopy(entry)
            metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
            match_records[iso_label_str] = {
                "method": str(metadata.get("source") or "existing_context"),
                "confidence": "resolver_inferred",
                "rationale": "Reused pre-materialized isoform transcript from existing structured goal context.",
            }
            recognized_isoforms.add(iso_label_str)

    def _find_transcript(candidate_id: str) -> Optional[Dict[str, Any]]:
        return _find_transcript_by_id(transcripts, candidate_id)

    def _extract_stable_transcript_id(text: Any) -> Optional[str]:
        if not text:
            return None
        if isinstance(text, str):
            match = re.search(r"(ENS[A-Z]*T\d+(?:\.\d+)?)", text, re.IGNORECASE)
            if match:
                return match.group(1)
            return text.strip() or None
        return None

    def _is_ensembl_transcript_id(text: Any) -> bool:
        return bool(re.fullmatch(r"ENS[A-Z]*T\d+(?:\.\d+)?", str(text or "").strip(), flags=re.IGNORECASE))

    def _looks_like_external_accession(text: Any) -> bool:
        return bool(re.fullmatch(r"(?:N[MR]|X[MR])_\d+(?:\.\d+)?", str(text or "").strip(), flags=re.IGNORECASE))

    def _external_accession_values(objective: Dict[str, Any], isoform_label: Any) -> List[str]:
        values: List[str] = []
        for raw in (
            isoform_label,
            objective.get("transcript_id"),
            objective.get("target_transcript_id"),
            objective.get("transcript"),
            objective.get("reference_accession"),
        ):
            text = str(raw or "").strip()
            if text and text not in values and _looks_like_external_accession(text):
                values.append(text)
        return values

    def _aggregate_isoform_class_reason(objective: Dict[str, Any], isoform_label: Any) -> str:
        if not isinstance(objective, dict):
            return ""
        scope = _normalize_splice_objective_scope(objective.get("objective_scope"))
        aggregate_class = _normalize_splice_aggregate_class(objective.get("aggregate_class"), objective)
        if scope != "aggregate_class" and not aggregate_class:
            return ""
        return (
            "Objective is an aggregate isoform class. Its reference identifies the exon context; "
            "membership remains a qualitative class."
        )

    def _resolution_interval_context() -> List[Dict[str, Any]]:
        intervals: List[Dict[str, Any]] = []

        def _add_interval(raw: Any, *, source: str) -> None:
            if not isinstance(raw, dict):
                return
            chrom = str(raw.get("chrom") or raw.get("seq_region_name") or "").strip()
            strand = str(raw.get("strand") or "").strip()
            try:
                start0 = int(raw.get("start"))
                end0 = int(raw.get("end"))
            except Exception:
                return
            if not chrom or end0 <= start0:
                return
            intervals.append(
                {
                    "chrom": chrom.removeprefix("chr"),
                    "start1": start0 + 1,
                    "end1": end0,
                    "strand": strand,
                    "source": source,
                    "name": raw.get("name") or raw.get("label"),
                }
            )

        for target in final_payload.get("evaluation_targets") or structured_goal.get("evaluation_targets") or []:
            _add_interval(target, source="evaluation_targets")
        for target in structured_goal.get("explicit_splice_targets") or final_payload.get("explicit_splice_targets") or []:
            _add_interval(target, source="explicit_splice_targets")
        for constraint in structured_goal.get("region_constraints") or final_payload.get("region_constraints") or []:
            if not isinstance(constraint, dict):
                continue
            for interval in constraint.get("intervals_bed0_half_open") or []:
                if isinstance(interval, dict):
                    interval_with_strand = dict(interval)
                    interval_with_strand.setdefault("strand", constraint.get("strand"))
                    _add_interval(interval_with_strand, source=str(constraint.get("constraint_id") or "region_constraints"))
        deduped: List[Dict[str, Any]] = []
        seen: Set[Tuple[str, int, int, str]] = set()
        for interval in intervals:
            key = (
                str(interval["chrom"]),
                int(interval["start1"]),
                int(interval["end1"]),
                str(interval.get("strand") or ""),
            )
            if key not in seen:
                seen.add(key)
                deduped.append(interval)
        return deduped

    def _match_external_accession_by_interval_context(accession: str) -> Optional[Dict[str, Any]]:
        if not _looks_like_external_accession(accession):
            return None
        intervals = _resolution_interval_context()
        if not intervals:
            return None
        prefer_terminal = "utr3" in str(structured_goal.get("target_region") or final_payload.get("target_region") or "").lower()
        scored: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
        for tx in transcripts:
            if not isinstance(tx, dict):
                continue
            tx_chrom = str(tx.get("seq_region_name") or "").strip().removeprefix("chr")
            tx_strand = "+" if int(tx.get("strand") or 1) == 1 else "-"
            try:
                tx_start = int(tx.get("start"))
                tx_end = int(tx.get("end"))
            except Exception:
                continue
            terminal_start = tx.get("three_prime_terminal_exon_start")
            terminal_end = tx.get("three_prime_terminal_exon_end")
            try:
                terminal_start_i = int(terminal_start) if terminal_start is not None else None
                terminal_end_i = int(terminal_end) if terminal_end is not None else None
            except Exception:
                terminal_start_i = None
                terminal_end_i = None

            locus_contains = 0
            terminal_contains = 0
            locus_overlaps = 0
            terminal_overlaps = 0
            for interval in intervals:
                if str(interval["chrom"]) != tx_chrom:
                    continue
                interval_strand = str(interval.get("strand") or "").strip()
                if interval_strand in {"+", "-"} and interval_strand != tx_strand:
                    continue
                start1 = int(interval["start1"])
                end1 = int(interval["end1"])
                if tx_start <= start1 and end1 <= tx_end:
                    locus_contains += 1
                if max(tx_start, start1) <= min(tx_end, end1):
                    locus_overlaps += 1
                if terminal_start_i is not None and terminal_end_i is not None:
                    if terminal_start_i <= start1 and end1 <= terminal_end_i:
                        terminal_contains += 1
                    if max(terminal_start_i, start1) <= min(terminal_end_i, end1):
                        terminal_overlaps += 1
            if locus_overlaps <= 0 and terminal_overlaps <= 0:
                continue
            score = (
                terminal_contains * (1000 if prefer_terminal else 300)
                + terminal_overlaps * (100 if prefer_terminal else 30)
                + locus_contains * 40
                + locus_overlaps * 5
                + (50 if bool(tx.get("is_mane_select")) else 0)
                + (25 if bool(tx.get("is_canonical")) else 0)
                + (10 if str(tx.get("biotype") or "") == "protein_coding" else 0)
            )
            evidence = {
                "interval_count": len(intervals),
                "locus_contains": locus_contains,
                "locus_overlaps": locus_overlaps,
                "terminal_contains": terminal_contains,
                "terminal_overlaps": terminal_overlaps,
                "prefer_terminal": prefer_terminal,
            }
            scored.append((score, tx, evidence))
        if not scored:
            return None
        scored.sort(
            key=lambda item: (
                -item[0],
                -int(bool(item[1].get("is_mane_select"))),
                -int(bool(item[1].get("is_canonical"))),
                str(item[1].get("id") or ""),
            )
        )
        _score, tx_record, evidence = scored[0]
        confidence = (
            "high"
            if evidence["terminal_contains"] == evidence["interval_count"]
            else "medium"
            if evidence["locus_contains"] == evidence["interval_count"]
            else "low"
        )
        return {
            "transcript_id": tx_record.get("id"),
            "method": "external_accession_interval_context",
            "confidence": confidence,
            "rationale": (
                f"External accession {accession} did not resolve to an Ensembl transcript ID via xrefs; "
                f"selected {tx_record.get('id')} because the same-gene transcript context covers "
                f"{evidence['terminal_contains']}/{evidence['interval_count']} intervals in the 3' terminal exon "
                f"and {evidence['locus_contains']}/{evidence['interval_count']} intervals in the transcript locus."
            ),
            "interval_context": evidence,
        }

    def _ingest_selection(
        isoform_label: str,
        tx_record: Dict[str, Any],
        *,
        method: str,
        confidence: Optional[str],
        rationale: Optional[str],
        note: Optional[str] = None,
        required_exon_labels: Optional[Set[int]] = None,
        requested_reference_id: Optional[str] = None,
    ) -> bool:
        tx_id = tx_record.get("id") or tx_record.get("transcript_id")
        if not tx_id:
            print(f"Transcript record missing ID for isoform '{isoform_label}'.")
            return False
        try:
            structure = _fetch_transcript_structure(requested_reference_id or tx_id)
        except EnsemblServiceError:
            raise
        except Exception as exc:
            print(f"Error retrieving transcript {tx_id} for '{isoform_label}': {exc}")
            return False

        if requested_reference_id and not _source_identifier_matches(structure, requested_reference_id):
            return False
        if required_exon_labels:
            observed_exons = {
                label
                for exon in structure.get("exons_tx") or []
                if isinstance(exon, dict)
                for label in _normalize_exon_label_collection(exon.get("index"))
            }
            if not required_exon_labels.issubset(observed_exons):
                print(f"Transcript {tx_id} does not contain every requested reference exon.")
                return False
        sites = _extract_splice_sites(structure)
        strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
        isoform_transcripts[isoform_label] = {
            "transcript_id": tx_id,
            **_transcript_reference_identity(structure),
            "metadata": resolved_transcript_metadata(structure, tx_record),
            "sites": sites,
            "exons_tx": structure.get("exons_tx") or [],
            "chrom": structure.get("seq_region_name"),
            "strand": strand_char,
        }
        match_info: Dict[str, Any] = {
            "method": method,
            "confidence": confidence,
            "rationale": rationale,
            "requested_label": isoform_label,
        }
        if note:
            match_info["note"] = note
        if method == "user_provided_transcript_id":
            identifier = isoform_transcripts[isoform_label].get("versioned_id") or tx_id
            resolved = rule_choice(structured_goal, identifier)
            if resolved:
                match_info = {**resolved, "requested_label": isoform_label}
        match_records[isoform_label] = match_info
        recognized_isoforms.add(isoform_label)
        return True

    def _build_isoform_summary(
        isoforms: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        isoform_summary: Dict[str, Dict[str, Any]] = {}
        for label, data in isoforms.items():
            summary = {
                "transcript_id": data["transcript_id"],
                "metadata": data.get("metadata"),
                "chrom": data.get("chrom"),
                "strand": data.get("strand"),
                "exon_count": len(data.get("exons_tx") or []),
            }
            if data.get("exons_tx"):
                summary["exons_tx"] = data.get("exons_tx")
            if data.get("sites"):
                summary["sites"] = data.get("sites")
            if "snapgene_terminal_info" in data:
                summary["snapgene_terminal_info"] = data.get("snapgene_terminal_info")
            if match_records.get(label):
                summary["match_info"] = match_records[label]
            isoform_summary[label] = summary
        return isoform_summary

    def _queue_pending_confirmation(
        isoform_label: str,
        tx_record: Dict[str, Any],
        *,
        method: Optional[str],
        confidence: Optional[str],
        rationale: Optional[str],
        evidence_summary: Optional[str] = None,
        evidence_refs: Optional[List[str]] = None,
        requires_confirmation: Optional[bool] = None,
        error: Optional[str] = None,
    ) -> None:
        tx_id = str(tx_record.get("id") or tx_record.get("transcript_id") or "").strip()
        if not tx_id:
            return
        item: Dict[str, Any] = {
            "isoform_label": isoform_label,
            "suggested_transcript_id": tx_id,
            "method": str(method or "auto").strip() or "auto",
            "confidence": str(confidence or "unknown").strip() or "unknown",
        }
        display_name = str(tx_record.get("display_name") or "").strip()
        description = str(tx_record.get("description") or "").strip()
        if display_name:
            item["display_name"] = display_name
        if description:
            item["description"] = description
        if rationale:
            item["rationale"] = str(rationale).strip()
        if evidence_summary:
            item["evidence_summary"] = str(evidence_summary).strip()
        normalized_evidence_refs = list(
            dict.fromkeys(
                str(value).strip()
                for value in (evidence_refs or [])
                if str(value).strip()
            )
        )
        if normalized_evidence_refs:
            item["evidence_refs"] = normalized_evidence_refs
        if requires_confirmation is not None:
            item["requires_confirmation"] = bool(requires_confirmation)
        if error:
            item["error"] = str(error).strip()
        pending_confirmations.append(item)

    def _prompt_low_confidence_decision(
        isoform_label: str,
        current_record: Dict[str, Any],
        method: str,
        confidence: Optional[str],
        rationale: Optional[str],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str], Optional[str], Optional[str]]:
        tx_id = current_record.get("id") or current_record.get("transcript_id")
        display_name = current_record.get("display_name") or ""
        description = current_record.get("description") or ""
        if tx_id:
            print(f"\nSuggested transcript for '{isoform_label}': {tx_id}")
            if display_name:
                print(f"  Name: {display_name}")
            if description:
                print(f"  Description: {description}")
        print(
            f"\nAuto-match confidence for isoform '{isoform_label}' is {confidence or 'unknown'}."
        )
        if rationale:
            print(f"  Rationale: {rationale}")
        print(
            "Press Enter to accept the auto-match, type 'other' to browse transcripts,"
            " paste a transcript ID to override, or type 'skip' to omit this isoform."
        )

        while True:
            response = input(f"Selection for '{isoform_label}': ").strip()
            if not response:
                print(
                    f"Keeping auto-matched transcript {current_record.get('id')} for '{isoform_label}'."
                )
                return current_record, method, confidence, rationale, "User accepted low-confidence auto match."

            lowered = response.lower()
            if lowered in {"skip", "omit"}:
                return None, None, None, None, "User skipped low-confidence auto match."

            if lowered in {"list", "choose", "pick"}:
                candidate, action = _prompt_transcript_choice(isoform_label, transcripts)
                if action == "back":
                    continue
            else:
                candidate = _find_transcript(response)
                if not candidate:
                    print(
                        "Transcript not recognized. Enter an Ensembl ID, type 'other' to browse,"
                        " or 'skip' to omit."
                    )
                    continue

            if candidate:
                print(f"Selected transcript {candidate.get('id')} for '{isoform_label}'.")
                return (
                    candidate,
                    "interactive",
                    "user_selected",
                    "User selected transcript after low-confidence warning.",
                    None,
                )

    def _prompt_manual_selection(
        isoform_label: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str], Optional[str], Optional[str]]:
        print(
            f"\nProvide a transcript for isoform '{isoform_label}' or choose from the suggestions."
        )
        print("Type 'other' to browse candidates, paste an Ensembl transcript ID, or type 'skip' to omit.")

        while True:
            choice = input(f"Transcript for '{isoform_label}': ").strip()
            if not choice or choice.lower() in {"other", "list", "choose", "pick"}:
                candidate, action = _prompt_transcript_choice(isoform_label, transcripts)
                if action == "back":
                    continue
            elif choice.lower() in {"skip", "omit"}:
                return None, None, None, None, "User skipped manual transcript selection."
            else:
                candidate = _find_transcript(choice)
                if not candidate:
                    print(
                        f"Transcript '{choice}' not found; type 'other' to browse or 'skip' to omit."
                    )
                    continue

            if candidate:
                print(f"Selected transcript {candidate.get('id')} for '{isoform_label}'.")
                return (
                    candidate,
                    "interactive",
                    "user_selected",
                    "User selected transcript manually.",
                    None,
                )

    def _prompt_auto_match_confirmation(
        isoform_label: str,
        tx_record: Dict[str, Any],
        method: str,
        rationale: Optional[str],
        evidence_summary: Optional[str] = None,
    ) -> str:
        tx_id = tx_record.get("id") or tx_record.get("transcript_id") or "unknown"
        display_name = tx_record.get("display_name") or ""
        description = tx_record.get("description") or ""
        print(
            f"\nAuto-matched isoform '{isoform_label}' to transcript {tx_id}"
            f" (method={method})."
        )
        if display_name:
            print(f"  Name: {display_name}")
        if description:
            print(f"  Description: {description}")
        if rationale:
            print(f"  Rationale: {rationale}")
        if evidence_summary:
            print(f"  Evidence: {evidence_summary}")
        print(
            "Use this transcript? Enter 'y' to accept, 'other' to choose another transcript,"
            " 'skip' to omit this isoform for now, or type 'upload' if you'd rather supply a SnapGene file for this isoform."
        )
        while True:
            response = input("Accept this auto-match? [Y/other/upload/skip]: ").strip().lower()
            if not response or response in {"y", "yes"}:
                return "accept"
            if response in {"other", "list", "choose", "pick"}:
                return "list"
            if response in {"upload", "snapgene"}:
                print(
                    "To use a SnapGene reference, rerun goal intake with the .dna/.gb path in your request"
                    " (or set snapgene_path) so it can be ingested automatically."
                )
                return "upload"
            if response in {"skip", "omit"}:
                return "skip"
            print("Please answer 'y' to accept, 'other' to choose manually, 'upload' to supply a SnapGene file, or 'skip' to omit this isoform.")

    transcript_lock = (
        structured_goal.get("transcript_lock")
        if isinstance(structured_goal.get("transcript_lock"), dict)
        else {}
    )
    locked_transcript = str(transcript_lock.get("value") or "").strip()
    locked_transcript_kind = str(transcript_lock.get("kind") or "").strip().lower()
    if (
        str(structured_goal.get("transcript_policy") or "").strip().lower()
        == "user_locked"
        and locked_transcript_kind == "explicit_id"
        and locked_transcript
        # RefSeq accessions use the external mapping and verification path.
        # Comparing them directly with Ensembl IDs creates spurious missing records.
        and not _looks_like_external_accession(locked_transcript)
    ):
        locked_base = locked_transcript.partition(".")[0]
        resolution_label = locked_transcript
        for objective in isoform_objectives:
            if not isinstance(objective, dict):
                continue
            objective_label = str(objective.get("isoform_label") or "").strip()
            objective_identifiers = [
                objective.get("ensembl_transcript_id"),
                objective.get("transcript_id"),
                objective.get("target_transcript_id"),
                objective.get("transcript"),
                objective_label,
            ]
            if any(
                str(value or "").strip().partition(".")[0] == locked_base
                for value in objective_identifiers
                if str(value or "").strip()
            ):
                resolution_label = objective_label or locked_transcript
                break
        locked_candidate = _find_transcript(locked_transcript)
        if locked_candidate:
            if not _ingest_selection(
                resolution_label,
                locked_candidate,
                method="user_provided_transcript_id",
                confidence="user_locked",
                requested_reference_id=locked_transcript,
                rationale=(
                    "The user explicitly locked this transcript as the structural reference "
                    "for splice-site and exon-number resolution."
                ),
                note=(
                    "Resolved by stable transcript ID while retaining the exact user-supplied "
                    "identifier in transcript_lock metadata."
                ),
            ):
                unresolved_details[resolution_label] = (
                    "The user-locked transcript structure could not be retrieved."
                )
        else:
            unresolved_details[resolution_label] = (
                "The user-locked transcript was not present in the resolved gene transcript catalog."
            )

    # Exon-only objectives use the annotated default structural reference when
    # no transcript policy is specified. This also applies to aggregate exon
    # classes: anchoring their coordinates does not assign a representative
    # transcript to either qualitative biological class.
    reference_exons: Set[int] = set()
    reference_exon_only = bool(isoform_objectives)
    for objective in isoform_objectives:
        if not isinstance(objective, dict) or any(
            str(objective.get(key) or "").strip()
            for key in ("transcript_id", "target_transcript_id", "ensembl_transcript_id",
                        "transcript", "reference_accession", "snapgene_path")
        ) or _objective_uses_snapgene(objective, structured_goal):
            reference_exon_only = False
            break
        if _splice_objective_is_exon_only_placeholder(
            objective, default_effect=_default_splice_effect_for_placeholder_check(structured_goal)
        ):
            labels = _normalize_exon_label_collection(objective.get("exon_labels"))
            labels += _normalize_exon_label_collection(objective.get("exon_label"))
        elif _aggregate_isoform_class_reason(objective, objective.get("isoform_label")):
            aggregate = _normalize_splice_aggregate_class(objective.get("aggregate_class"), objective)
            labels = _normalize_exon_label_collection(aggregate.get("exon_label"))
            if aggregate.get("basis") != "exon_presence":
                labels = []
        else:
            labels = []
        if not labels:
            reference_exon_only = False
            break
        reference_exons.update(labels)
    reference_policy = str(structured_goal.get("transcript_policy") or "").strip().lower()
    reference_selection_allowed = reference_policy in {"", "agent_choice", "canonical_transcript"}
    if (
        not isoform_transcripts
        and reference_exon_only
        and not transcript_lock
        and reference_selection_allowed
    ):
        reference = _select_default_splice_context_transcript(transcripts)
        if isinstance(reference, dict) and (
            reference.get("is_mane_select") or reference.get("mane_select") or reference.get("is_canonical")
        ):
            reference_id = str(reference.get("id") or "").strip()
            if _ingest_selection(
                reference_id, reference,
                method="agent_selected_exon_reference",
                confidence="reference_annotation",
                rationale=(
                    "Used the catalog-annotated MANE/Ensembl canonical transcript as the "
                    "structural reference for exon numbering and splice-site coordinates; "
                    "aggregate isoform-class membership remains qualitative."
                ),
                required_exon_labels=reference_exons,
            ):
                resolution_notes["aggregate_exon_reference"] = {
                    "transcript_id": reference_id,
                    "exon_labels": sorted(reference_exons),
                    "source": "ensembl_transcript_catalog",
                    "class_membership_resolved": False,
                }

    for objective in resolution_objectives:
        if not isinstance(objective, dict):
            continue
        isoform_label = str(objective.get("isoform_label") or "").strip()

        aggregate_reason = _aggregate_isoform_class_reason(objective, isoform_label)
        if aggregate_reason:
            aggregate_key = _splice_aggregate_class_key(objective, isoform_label)
            for container in (resolution_notes, structured_goal, final_payload):
                aggregate_classes = container.get("aggregate_isoform_classes")
                if not isinstance(aggregate_classes, dict):
                    aggregate_classes = {}
                    container["aggregate_isoform_classes"] = aggregate_classes
                aggregate_classes[aggregate_key] = aggregate_reason
            continue

        if objective.get("junction_changes"):
            # This product is constructed from its typed changes after its
            # parent reference has been verified. A public accession cannot
            # stand in for the altered exon chain.
            continue

        if not isoform_label:
            continue

        if isoform_label in isoform_transcripts:
            continue
        if _objective_uses_snapgene(objective, structured_goal):
            continue

        candidate = None
        requested_reference_id = None
        method = None
        confidence = None
        rationale = None
        evidence_summary = None
        evidence_refs: List[str] = []
        requires_confirmation = None
        note = None
        skip_isoform = False
        user_confirmed_auto = False
        confirmation = confirmation_by_isoform.get(str(isoform_label))
        declared_ids = product_scope.get(isoform_label, ())
        choices = transcripts
        matching_objective = objective
        if declared_ids:
            choices = unclaimed_products(catalog, product_scope, isoform_label, isoform_transcripts,
                                         pending_confirmations, confirmation_by_isoform)
            matching_objective = {**objective, "product_comparison": product_comparison(catalog, product_scope)}
        if confirmation:
            decision = str(confirmation.get("decision") or "").strip().lower()
            selected_tid = _extract_stable_transcript_id(
                confirmation.get("transcript_id") or confirmation.get("suggested_transcript_id")
            )
            confirmation_note = str(
                confirmation.get("note") or confirmation.get("raw_answer") or ""
            ).strip()
            if decision in {"skip", "omit"}:
                unresolved_details[isoform_label] = "User skipped transcript selection for this isoform."
                continue
            if decision == "upload":
                unresolved_details[isoform_label] = (
                    "User opted to upload SnapGene reference after transcript confirmation."
                )
                continue
            if decision == "delegate":
                candidate = delegated_transcript_candidate(confirmation, transcripts, declared_ids=declared_ids)
                pinned = [_extract_stable_transcript_id(value) for value in (
                    objective.get("ensembl_transcript_id"), objective.get("transcript_id"),
                    objective.get("transcript"), isoform_label)]
                if not candidate or any(_is_ensembl_transcript_id(tid) and not _source_identifier_matches(candidate, tid)
                                        for tid in pinned):
                    _queue_pending_confirmation(
                        isoform_label, {"id": confirmation.get("suggested_transcript_id") or selected_tid},
                        method=confirmation.get("method"), confidence=confirmation.get("confidence"),
                        rationale=confirmation.get("rationale"),
                        error="The delegated choice could not be verified against the current references and request. "
                              "Please specify the reference to use.",
                    )
                    continue
                method = "delegated"
                confidence = confirmation.get("confidence") or "unknown"
                rationale = confirmation.get("rationale") or "Proposed from the current transcript list."
                note = "Provisional choice delegated by the user. Original method: " + str(confirmation.get("method") or "auto")
                requested_reference_id = next((tid for tid in pinned if _is_ensembl_transcript_id(tid) and "." in tid),
                                              confirmation["transcript_id"])
                requires_confirmation = False
            if decision in {"accept", "user_selected"} and selected_tid:
                requested_reference_id = str(selected_tid)
                candidate = _find_transcript(str(selected_tid))
                if candidate:
                    method = "interactive"
                    confidence = "user_selected"
                    rationale = "User confirmed transcript after agent clarification."
                    note = confirmation_note or "Applied from transcript confirmation."
                    user_confirmed_auto = True
                else:
                    fallback_candidate = {
                        "id": selected_tid,
                        "display_name": confirmation.get("display_name"),
                        "description": confirmation.get("description"),
                    }
                    _queue_pending_confirmation(
                        isoform_label,
                        fallback_candidate,
                        method=confirmation.get("method"),
                        confidence=confirmation.get("confidence"),
                        rationale=confirmation.get("rationale"),
                        evidence_summary=confirmation.get("evidence_summary"),
                        evidence_refs=confirmation.get("evidence_refs"),
                        requires_confirmation=confirmation.get("requires_confirmation"),
                        error=(
                            f"Transcript {selected_tid} from the prior clarification was not found in the current transcript list."
                        ),
                    )
                    continue

        if candidate is None:
            explicit_raw = (
                objective.get("ensembl_transcript_id")
                or objective.get("transcript_id")
                or objective.get("transcript")
                or isoform_label
            )
            explicit_tid = _extract_stable_transcript_id(explicit_raw)
            if explicit_tid and _is_ensembl_transcript_id(explicit_tid):
                requested_reference_id = str(explicit_tid)
                candidate = _find_transcript(str(explicit_tid)) or {"id": explicit_tid}
                method = "user_provided_transcript_id"
                confidence = "user_locked"
                rationale = (
                    "The user/request envelope provided an explicit Ensembl transcript ID "
                    f"for isoform '{isoform_label}'."
                )

        if candidate is None:
            external_match = None
            for accession_value in _external_accession_values(objective, isoform_label):
                try:
                    external_match = resolve_external_transcript_accession(
                        accession_value,
                        species=species,
                        candidate_transcripts=transcripts,
                    )
                except (EnsemblServiceError, FrozenDependencyUnavailableError):
                    raise
                except Exception:
                    external_match = None
                if not isinstance(external_match, dict) or not external_match.get("transcript_id"):
                    external_match = _match_external_accession_by_interval_context(accession_value)
                if isinstance(external_match, dict) and external_match.get("transcript_id"):
                    break
            if isinstance(external_match, dict) and external_match.get("transcript_id"):
                match_tid = _extract_stable_transcript_id(external_match.get("transcript_id"))
                if match_tid:
                    candidate = _find_transcript(str(match_tid))
                    if candidate:
                        method = str(external_match.get("method") or "external_accession_xref")
                        confidence = str(external_match.get("confidence") or "high")
                        rationale = str(external_match.get("rationale") or "").strip()
                        requires_confirmation = _transcript_match_requires_confirmation(
                            method=method,
                            confidence=confidence,
                            explicit_flag=False,
                        )
                        print(
                            f"Resolved isoform label '{isoform_label}' to transcript {candidate['id']}"
                            f" via {method} lookup (confidence={confidence})."
                        )
            if candidate is None:
                contrast = product_goals(
                    resolution_objectives, isoform_label, isoform_transcripts, pending_confirmations,
                )
                if contrast:
                    matching_objective = {**matching_objective, "product_goals": contrast}
                match = auto_match_isoform_transcript(
                    gene,
                    isoform_label,
                    choices,
                    objective=matching_objective,
                    species=species,
                )
                if isinstance(match, dict):
                    confidence = match.get("confidence")
                    rationale = match.get("rationale")
                    evidence_summary = match.get("evidence_summary")
                    evidence_refs = (
                        list(match.get("evidence_refs"))
                        if isinstance(match.get("evidence_refs"), list)
                        else []
                    )
                    method = match.get("method") or "auto"
                    requires_confirmation = _transcript_match_requires_confirmation(
                        method=method,
                        confidence=confidence,
                        explicit_flag=match.get("requires_confirmation"),
                    )
                    match_tid_raw = match.get("transcript_id")
                    match_tid = _extract_stable_transcript_id(match_tid_raw)
                    if match_tid:
                        candidate = _find_transcript_by_id(choices, str(match_tid))
                        if candidate:
                            shared = shared_accession_labels(contrast, isoform_label, candidate["id"])
                            if shared and method not in {"direct_id", "user_provided", "interactive", "delegated"}:
                                requires_confirmation = True
                                confidence = "unverified"
                                rationale = (
                                    f"The same transcript accession also appears for {', '.join(shared)}. "
                                    "That accession alone cannot distinguish the requested products. "
                                    "Check the feature that distinguishes them before relying on this choice. "
                                    + str(rationale or "")
                                ).strip()
                            print(
                                f"Auto-matched isoform '{isoform_label}' to transcript {candidate['id']}"
                                f" via {method} lookup (confidence={confidence})."
                            )
                        else:
                            print(
                                f"Auto-matcher suggested transcript {match_tid} for '{isoform_label}',"
                                " but it was not found in the transcript listing."
                            )
        if declared_ids:
            if not candidate or candidate not in choices:
                raise RuntimeError("isoform_resolution_failed: the declared products need a distinct "
                                   f"reference per label. Check the mapping for {isoform_label}.")
            requested_reference_id = next(tid for tid, row in catalog.items() if row == candidate)
            if (method not in {"interactive", "delegated"}
                    and isoform_label.upper() != requested_reference_id):
                # Membership is not evidence that the user assigned this label.
                requires_confirmation = True
                if method == "user_provided_transcript_id":
                    method, confidence = "proposed_mapping", "unverified"
                    rationale = "The request names this transcript but does not assign its product label."
        if candidate and not allow_interactive and method != "interactive" and bool(requires_confirmation):
            _queue_pending_confirmation(
                isoform_label,
                {**candidate, "id": requested_reference_id} if declared_ids else candidate,
                method=method,
                confidence=confidence,
                rationale=rationale,
                evidence_summary=evidence_summary,
                evidence_refs=evidence_refs,
                requires_confirmation=requires_confirmation,
            )
            continue
        if candidate and allow_interactive and method != "interactive" and bool(requires_confirmation):
            decision = _prompt_auto_match_confirmation(
                isoform_label,
                candidate,
                method or "auto",
                rationale,
                evidence_summary=evidence_summary,
            )
            if decision == "accept":
                user_confirmed_auto = True
            elif decision == "upload":
                unresolved_details[isoform_label] = "User opted to upload SnapGene reference after auto-match."
                skip_isoform = True
            elif decision == "skip":
                unresolved_details[isoform_label] = "User skipped transcript selection for this isoform."
                skip_isoform = True
            else:
                candidate = None

        if skip_isoform:
            continue

        if (candidate and allow_interactive and not user_confirmed_auto and method != "delegated"
                and _confidence_requires_confirmation(confidence)):
            candidate, method, confidence, rationale, note = _prompt_low_confidence_decision(
                isoform_label,
                candidate,
                method or "auto",
                confidence,
                rationale,
            )
            if not candidate:
                unresolved_details[isoform_label] = note or "User skipped low-confidence auto match."
                continue

        if not candidate and not allow_interactive:
            unresolved_details[isoform_label] = "Auto-matching failed and interactive prompts are disabled."
            continue

        selection_committed = False
        while not selection_committed:
            if not candidate:
                if not allow_interactive:
                    unresolved_details[isoform_label] = "Transcript resolution unavailable."
                    break
                candidate, method, confidence, rationale, skip_reason = _prompt_manual_selection(
                    isoform_label
                )
                note = None
                if not candidate:
                    if skip_reason:
                        unresolved_details[isoform_label] = skip_reason
                    else:
                        unresolved_details[isoform_label] = "Manual transcript selection aborted."
                    break

            success = _ingest_selection(
                isoform_label,
                candidate,
                method=method or "auto",
                confidence=confidence,
                rationale=rationale,
                note=note,
                requested_reference_id=requested_reference_id,
            )
            if success:
                selection_committed = True
            else:
                if not allow_interactive:
                    unresolved_details[isoform_label] = (
                        "Transcript retrieval failed and interactive prompts are disabled."
                    )
                    break
                print(
                    f"Retrying transcript resolution for isoform '{isoform_label}' after a fetch error."
                )
                candidate = None
                method = "interactive"
                confidence = "user_selected"
                rationale = "Retry after fetch failure."
                note = None

    unresolved_labels = list(unresolved_details.keys())
    if unresolved_labels:
        structured_goal["unresolved_isoforms"] = unresolved_labels
        structured_goal["unresolved_isoform_details"] = unresolved_details
        resolution_notes["unresolved_isoforms"] = unresolved_details
    else:
        structured_goal.pop("unresolved_isoforms", None)
        structured_goal.pop("unresolved_isoform_details", None)
        resolution_notes.pop("unresolved_isoforms", None)

    if pending_confirmations:
        structured_goal["pending_isoform_transcript_confirmations"] = deepcopy(pending_confirmations)
        final_payload["pending_isoform_transcript_confirmations"] = deepcopy(pending_confirmations)
        structured_goal.pop("isoform_resolution_locked", None)
        final_payload.pop("isoform_resolution_locked", None)
        resolution_notes["pending_isoform_transcript_confirmations"] = [
            item.get("isoform_label")
            for item in pending_confirmations
            if isinstance(item, dict) and item.get("isoform_label")
        ]
        result: Dict[str, Any] = {
            "pending_isoform_transcript_confirmations": deepcopy(pending_confirmations),
        }
        isoform_summary = _build_isoform_summary(isoform_transcripts)
        if isoform_summary:
            result["isoform_transcripts"] = isoform_summary
        if unresolved_details:
            result["unresolved_isoforms"] = unresolved_details
        return result

    structured_goal.pop("pending_isoform_transcript_confirmations", None)
    final_payload.pop("pending_isoform_transcript_confirmations", None)
    resolution_notes.pop("pending_isoform_transcript_confirmations", None)

    # A default exon objective still needs its structural reference when a
    # neighboring objective names a particular isoform. Otherwise the unlabeled
    # default is dropped and exon numbering silently follows that other isoform.
    default_objectives = [
        objective for objective in isoform_objectives
        if isinstance(objective, dict)
        and _splice_objective_is_exon_only_placeholder(
            objective, default_effect=_default_splice_effect_for_placeholder_check(structured_goal)
        )
        and not _splice_objective_has_transcript_or_artifact_reference(objective)
    ]
    if (
        default_objectives
        and any(_splice_objective_has_concrete_isoform_scope(obj) for obj in isoform_objectives)
        and not transcript_lock
        and reference_policy in {"", "agent_choice", "canonical_transcript"}
    ):
        reference = _select_default_splice_context_transcript(transcripts)
        if isinstance(reference, dict) and (
            reference.get("is_mane_select") or reference.get("mane_select") or reference.get("is_canonical")
        ):
            reference_id = str(reference.get("id") or "").strip()
            reference_label = next((label for label, entry in isoform_transcripts.items()
                                    if entry.get("transcript_id") == reference_id), reference_id)
            default_exons = {
                exon for objective in default_objectives
                for field in ("exon_labels", "exon_label")
                for exon in _normalize_exon_label_collection(objective.get(field))
            }
            if reference_label in isoform_transcripts or _ingest_selection(
                reference_label, reference,
                method="default_exon_context_reference", confidence="reference_annotation",
                rationale="Resolved the default exon objective against the catalog-annotated structural reference while retaining the separately named isoform objectives.",
                required_exon_labels=default_exons,
            ):
                context_reference = {
                    "isoform_label": reference_label, "transcript_id": reference_id,
                    "exon_labels": sorted(default_exons), "source": "ensembl_transcript_catalog",
                }
                structured_goal["default_exon_context_reference"] = deepcopy(context_reference)
                final_payload["default_exon_context_reference"] = deepcopy(context_reference)
                resolution_notes["default_exon_context_reference"] = context_reference

    if any(isinstance(obj, dict) and obj.get("junction_changes") for obj in isoform_objectives):
        from aso_agents.junction_products import materialize_junction_products
        structured_goal["isoform_transcripts"] = isoform_transcripts
        materialize_junction_products(sys.modules[__name__], structured_goal, final_payload)
        isoform_transcripts = structured_goal["isoform_transcripts"]

    verify_catalogs(structured_goal, resolution_objectives, isoform_transcripts)
    if not isoform_transcripts:
        print("[error] Isoform transcript resolution failed for all objectives; rerun with transcript IDs or SnapGene references.")
        raise RuntimeError("isoform_resolution_failed")

    if unresolved_labels and allow_interactive:
        focus_only = _prompt_yes_no(
            "Some isoforms lack confident transcript matches. Focus only on resolved transcripts?",
            default=True,
        )
        if focus_only:
            filtered_objectives = [
                obj for obj in isoform_objectives if obj.get("isoform_label") in recognized_isoforms
            ]
            if not filtered_objectives:
                print("No isoforms remain after filtering to recognized transcripts.")
                return None
            structured_goal["splice_isoform_objectives"] = filtered_objectives
            final_payload["splice_isoform_objectives"] = filtered_objectives
            isoform_objectives = filtered_objectives
            structured_goal["focus_on_recognized_isoforms"] = True
            print(
                f"[info] Proceeding with {len(filtered_objectives)} isoform(s) that have transcript coverage."
            )
        else:
            print(
                "[warn] Proceeding with all isoforms, including those without resolved transcripts."
            )

    structured_goal["isoform_transcripts"] = isoform_transcripts
    _harmonize_snapgene_transcript(structured_goal)
    harmonized_isoforms = structured_goal.get("isoform_transcripts")
    if isinstance(harmonized_isoforms, dict) and harmonized_isoforms:
        isoform_transcripts = harmonized_isoforms

    _ensure_explicit_splice_target_context(structured_goal, final_payload)
    _apply_explicit_exon_overrides(structured_goal, isoform_transcripts)
    from aso_agents.exon_nomenclature_context import prepare_goal_exon_nomenclature
    prepare_goal_exon_nomenclature(structured_goal)
    from aso_agents.exon_identity_clarification import require_resolved_exon_identities
    require_resolved_exon_identities(structured_goal)
    skip_splice_strategy = _should_skip_splice_strategy(structured_goal)
    splice_plan: List[Dict[str, Any]] = []
    splice_comparisons: List[Dict[str, Any]] = []
    steric_regions: Optional[Dict[str, Any]] = None
    strategy_analysis: Optional[Dict[str, Any]] = None
    if not skip_splice_strategy:
        splice_plan, splice_comparisons = _compute_splice_site_plan(
            isoform_objectives,
            isoform_transcripts,
            structured_goal,
        )
        steric_regions = _compute_steric_regions(splice_plan, isoform_transcripts, structured_goal)
        strategy_analysis = _generate_splice_strategy_analysis(
            structured_goal,
            isoform_transcripts,
            splice_plan,
            isoform_objectives,
            user_request=user_request,
        )

    isoform_summary = _build_isoform_summary(isoform_transcripts)

    result: Dict[str, Any] = {
        "isoform_transcripts": isoform_summary,
        "splice_site_plan": splice_plan,
    }
    if splice_comparisons:
        result["splice_site_comparisons"] = splice_comparisons
    if steric_regions:
        result["steric_regions"] = steric_regions
    if isinstance(strategy_analysis, dict):
        if strategy_analysis.get("error"):
            result["splice_strategy_analysis_error"] = strategy_analysis
        else:
            result["splice_strategy_analysis"] = strategy_analysis
    if unresolved_details:
        result["unresolved_isoforms"] = unresolved_details

    return result


if __name__ == "__main__":
    exit_code = 0
    try:
        session.main()
    except SystemExit as exc:
        code = exc.code
        if code is None:
            exit_code = 0
        elif isinstance(code, int):
            exit_code = code
        else:
            print(code, file=sys.stderr)
            exit_code = 1
    except BaseException:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(exit_code)
