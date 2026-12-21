#!/usr/bin/env python3
"""Run goal intake from the CLI, GUI or a Python caller."""

import os
import sys

# Keep established imports available to callers.
import csv  # noqa: F401
import hashlib  # noqa: F401
import json  # noqa: F401
import subprocess  # noqa: F401
import time  # noqa: F401
from pathlib import Path  # noqa: F401

from agents import Agent, Runner  # noqa: F401
from aso_agents.chemistry_agent import chemistry_agent  # noqa: F401
from aso_agents.cli_progress import TerminalProgress  # noqa: F401
from aso_agents.exon_nomenclature import resolve_transcript_exon_nomenclature_sync  # noqa: F401
from aso_agents.goal_intake_agent import (  # noqa: F401
    binding_site_constraint_repair_agent, goal_intake_agent, goal_intake_clarification_review_agent,
    goal_schema_repair_agent, physical_site_scope_agent,
)
from aso_agents.goal_values import (  # noqa: F401
    has_splice_objective_signal as _has_splice_objective_signal,
    normalize_design_program_site_context as _normalize_design_program_site_context,
    normalize_design_program_site_kind as _normalize_design_program_site_kind,
    normalize_isoform_transcript_confirmation_items as _normalize_isoform_transcript_confirmation_items,
    parse_bool as _coerce_bool, register_pipeline_alert as _register_pipeline_alert,
)
from aso_agents.html_report import build_goal_intake_html_payload, render_goal_intake_html  # noqa: F401
from aso_agents.intake.annotation import (  # noqa: F401
    _annotate_gapmer_off_targets, _build_gapmer_kmer_index_by_len, _collect_junction_off_targets,
    _fetch_genome_slice, _load_gtf_exon_bins, _load_gtf_transcript_exons, _parse_gtf_attributes,
)
from aso_agents.intake.catalog import (  # noqa: F401
    _build_isoform_cdna_sequences, _build_snapgene_transcript_entry, _find_snapgene_isoform_label,
    _normalize_ensembl_gene_id, _pick_canonical_transcript_id, _resolve_gene_id,
    _resolve_patient_reference_fasta,
)
from aso_agents.intake.comparative import (  # noqa: F401
    _annotate_cdna_placement_genomic_context, _annotate_gapmer_conservation,
    _annotate_gapmer_cross_species_matches, _annotate_gapmer_genomic_coords,
    _annotate_steric_cross_species_matches, _avg_bigwig_over_segments,
    _continuous_genomic_span_from_segments, _cross_species_requested_species, _exact_reference_placements,
    _map_cdna_range_to_genomic_segments, _normalize_cross_species_ortholog_candidates,
    _resolve_cross_species_cdna_sequences, _resolve_cross_species_gene_targets,
    _resolve_cross_species_steric_sequences, _strip_cdna_location_columns,
)
from aso_agents.intake.constraints import (  # noqa: F401
    ALLOW_ALL_HOMOPOLYMER_MAX_RUN, _allows_homopolymer_runs, _apply_allow_all_homopolymers,
    _apply_idt_configuration, _chemistry_length_for_label, _chemistry_platform_for_label,
    _coerce_non_negative_int, _coerce_standard_exon_constraint_label, _dedupe_region_rows,
    _ensembl_variant_json, _ensure_homopolymer_constraint, _format_idt_and_synthesis,
    _normalize_chemistry_label, _normalize_exon_label_collection, _normalize_region_constraints,
    _normalize_region_constraints_in_goal, _normalize_region_rows, _normalize_requested_chemistry,
    _region_constraint_exon_label, _resolve_gapmer_chemistry, _variant_in_chemistry_gap,
)
from aso_agents.intake.construction import (  # noqa: F401
    _annotate_gapmer_uniqueness, _build_gapmer_bed_rows, _build_gapmer_program_region_rows,
    _build_program_target_region_rows, _build_steric_program_region_rows,
    _build_steric_program_site_window_rows, _collect_gapmer_region_rows,
    _collect_program_splice_plan_entries, _design_program_goal_copy, _export_gapmer_uniqueness_csv,
    _recover_translation_start_identity_anchor, _resolve_homopolymer_per_base_limits,
    _select_design_program_isoform_label, _site_constraint_coordinate_clarification_payload,
)
from aso_agents.intake.explicit_targets import (  # noqa: F401
    _ensure_explicit_splice_target_context, _ensure_isoform_transcripts_for_target_region,
    _materialize_modified_isoforms_for_explicit_targets,
    _repair_unverified_explicit_target_outside_transcript,
)
from aso_agents.intake.exports import (  # noqa: F401
    ASO_EXCEL_SHEETS, _auto_export_genbank, _extract_requested_binding_limit,
    _extract_requested_gc_bounds, _make_run_dir, _persist_outputs, ROUTER_CSV_DEFAULT_FIELDS,
    _run_splice_strategy_routing, _write_aso_excel, _write_excel_for_results, _write_steric_bed,
    _write_strategy_route_csv,
)
from aso_agents.intake.features import (  # noqa: F401
    _build_exon_constraint_rows, _build_splice_relative_window_rows, _constraint_entries_for_scope,
    _constraint_rows_in_output_space, _materialize_region_constraint_entry,
    _materialize_region_constraints, _resolve_splice_relative_effective_exon,
    _select_constraint_primary_isoform,
)
from aso_agents.intake.html import (  # noqa: F401
    _build_bed_targets_from_rows, _build_pipeline_decisions, _build_targets, _collect_ranked_asos,
    _collect_route_data, _compact_route_goal_for_html, _compact_strategy_routing_for_html,
    _generate_goal_intake_html_report, _load_ranked_asos_csv, _normalize_label,
)
from aso_agents.intake.intake import (  # noqa: F401
    _audit_request_obligations, _find_goal_schema_key_violations, _goal_has_binding_execution_scope,
    _merge_binding_constraint_repair, _normalize_intake_output,
    _normalize_requested_accessibility_provenance, _reconcile_redundant_inline_observations,
    _recover_explicit_physical_site_scope, _remove_unattested_absolute_start_windows,
    _remove_unattested_splice_windows_for_start, _repair_binding_site_constraints_if_needed,
    _repair_binding_site_constraints_sync, _review_goal_intake_clarifications_if_needed,
    _run_goal_intake_agent_once, run_goal_intake_flow, run_goal_intake_step,
)
from aso_agents.intake.motifs import _compute_gene_span, _extract_motif_tiling_request  # noqa: F401
from aso_agents.intake.normalization import (  # noqa: F401
    _coerce_positive_int, _normalize_splice_aggregate_class, _safe_float, _safe_int,
    _splice_aggregate_class_key,
)
from aso_agents.intake.overlap import (  # noqa: F401
    _annotate_tiles_target_feature_overlaps, _apply_region_constraints_to_rows,
    _apply_region_overlap_requirement_guard, _constraints_can_seed_without_base,
    _enforce_motif_target_level_requirement, _enforce_region_constraint_overlap_requirement,
    _infer_aso_overlap_requirement_from_request_text, _overlap_interval_bp,
    _site_constraint_coordinates_required, _target_feature_interval_index, _tile_row_overlap_intervals,
)
from aso_agents.intake.programs import (  # noqa: F401
    _apply_explicit_transcript_lock_from_request_text, ASO_REQUEST_PREFACE,
    CONSTRAINT_OVERLAP_REQUIREMENT_QUESTION, _extract_explicit_transcript_accessions_from_text,
    LOW_CONFIDENCE_LEVELS, MOTIF_TARGET_LEVEL_QUESTION, _normalize_design_programs_in_goal,
    _normalize_isoform_scope_source, _normalize_splice_isoform_objectives_in_goal,
    _normalize_steric_targeting_policy, _remove_unquoted_user_transcript_lock,
    SITE_COORDINATES_REQUIRED_QUESTION,
)
from aso_agents.intake.region_rows import (  # noqa: F401
    _build_cds_bed_rows, _build_translation_start_bed_rows, _build_utr_bed_rows,
    _download_encode_peak_file, _goal_region_constraints, _intersect_bed_rows, _make_steric_bed_rows,
    _materialize_mirna_binding_rows, _materialize_rbp_binding_rows, _normalize_rbp_assay,
    _program_region_constraints, _select_isoform_for_utr, _strand_char, TARGETSCAN_DEFAULT_FILES,
    _targetscan_family_alias_index, TARGETSCAN_RELEASE, TARGETSCAN_SOURCE_BASE,
    TARGETSCAN_SPECIES_TAXON_IDS,
)
from aso_agents.intake.resolution import (  # noqa: F401
    _reconcile_inferred_mane_reference, _reconcile_inferred_splice_reference,
    _resolve_isoform_transcripts,
)
from aso_agents.intake.services import (  # noqa: F401
    auto_match_isoform_transcript, _export_asos_to_genbank, get_gene_transcript_structures,
    get_species_config, list_transcripts, lookup_gene_by_id, lookup_gene_id,
    provider_credentials_available, resolve_external_transcript_accession, resolve_run_path,
    _select_encode_rbp_dataset,
)
from aso_agents.intake.snapgene import (  # noqa: F401
    _apply_patient_reference_from_snapgene_annotations, _detect_snapgene_paths, _objective_uses_snapgene,
    _prepare_snapgene_objectives, _revcomp, _select_snapgene_isoform_labels_with_llm, SNAPGENE_EXTENSIONS,
    snapgene_isoform_mapper_agent, SNAPGENE_PATH_PATTERN,
)
from aso_agents.intake.splice_plan import (  # noqa: F401
    _cached_authoritative_exon_nomenclature_mapping, _compute_native_splice_site_plan,
    _compute_splice_site_plan, _declared_reference_isoform_labels,
    _resolve_authoritative_transcript_exon_ordinal,
)
from aso_agents.intake.splice_sites import (  # noqa: F401
    _apply_explicit_exon_overrides, _build_ambiguous_safeguard_case,
    _build_modified_explicit_target_transcript, _build_safeguard_candidates_by_target,
    _canonical_site_label, _classify_safeguard_candidate_for_target, _default_safeguards_from_candidates,
    _evaluation_targets_are_splice_scoped, _evaluation_targets_to_explicit_splice_targets,
    _explicit_splice_plan_from_targets, _measured_safeguard_site_labels,
    _normalize_explicit_splice_targets, _resolve_explicit_desired_delta, _routing_preservation_context,
    _suggest_safeguard_direction,
)
from aso_agents.intake.strategy import (  # noqa: F401
    _annotate_gapmer_selection_ranks, _coerce_nonnegative_int, _collect_splice_target_exon_effects,
    _compute_steric_regions, _default_splice_context_candidate_order,
    _default_splice_context_transcript_listing, _default_splice_effect_for_placeholder_check,
    _default_splice_objective_pair, _ensure_default_splice_context, _ensure_knockdown_splice_strategy,
    _gapmer_uniqueness_sort_key, _is_terminal_donor, _load_genome_fasta,
    _looks_like_refseq_transcript_accession, _model_attribution_from_trace, _normalize_target_region,
    _resolve_gapmer_uniqueness_context, _resolve_run_splice_eval, _resolve_run_splice_router,
    _resolve_uniqueness_target_label, _seed_default_isoform_objectives,
    _seed_default_splice_context_direction, _select_default_splice_context_transcript,
    _should_seed_default_splice_context, _should_skip_splice_strategy, _splice_effect_from_objective,
    _summarize_steric_program_modes, _supplement_splice_context_from_exon_targets,
    _translation_start_needs_isoform,
)
from aso_agents.intake.strategy_report import _generate_splice_strategy_analysis  # noqa: F401
from aso_agents.intake.terminal import (  # noqa: F401
    _agentic_progress_signature, CLI_SILENT_TOOLS, _CliNarrator,
)
from aso_agents.intake.tile_files import (  # noqa: F401
    _annotate_tile_rows_with_rnafold, _build_cdna_gapmer_tiles, _ensure_tiles_json_rnafold_annotations,
    _map_cdna_bed_rows_to_genomic, _map_genomic_bed_rows_to_cdna, _patient_variant_cdna_projection,
    _write_tiles_json_payload,
)
from aso_agents.intake.transcript_choice import (  # noqa: F401
    _apply_initial_tiling_filters, _build_splice_sites_for_eval, _build_strategy_label_aliases,
    _ensure_isoform_transcripts_for_knockdown, _extract_splice_sites, _fetch_transcript_structure,
    _find_transcript_by_id, _load_all_transcripts_for_gene, _recommend_transcript_for_splice_eval,
    _sanitize_label, _select_primary_transcript,
)
from aso_agents.intake.variants import (  # noqa: F401
    _matching_refseq_transcript_from_vep, _resolve_patient_variant_context, _source_backed_hgvs_query,
)
from aso_agents.markdown_agent import markdown_agent  # noqa: F401
from aso_agents.model_defaults import DEFAULT_MODEL  # noqa: F401
from aso_agents.num_mismatch_agent import num_mismatch_agent  # noqa: F401
from aso_agents.off_target_expression_agent import annotate_off_target_expression  # noqa: F401
from aso_agents.parameter_constraints import (  # noqa: F401
    apply_parameter_constraints_to_goal, _coerce_fraction, filter_tiles_json,
    sequence_passes_homopolymer_limits, _word_to_int,
)
from aso_agents.provider_recovery import ProviderInterruption  # noqa: F401
from aso_agents.report_explainer import (  # noqa: F401
    build_report_explainer_context, report_explainer_is_valid,
)
from aso_agents.snapgene_ingestion import (  # noqa: F401
    ingest_snapgene_file, _write_patient_reference, _write_patient_vcf,
)
from aso_agents.species_config import normalize_species  # noqa: F401
from aso_agents.splice_strategy_agent import (  # noqa: F401
    generate_splice_strategy_report, resolve_ambiguous_safeguards, resolve_mixed_junction_directions,
)
from aso_agents.splicing_agent import evaluate_splice_shifts_on_tiles  # noqa: F401
from aso_agents.tiling_agent import collect_results_json, emit_pipeline_config  # noqa: F401
from aso_agents.transcript_chooser_agent import (  # noqa: F401
    EnsemblServiceError, get_transcript_structure, local_reference_gene_transcripts,
    resolve_ortholog_gene, _source_identifier_matches, _transcript_reference_identity,
)
from aso_agents.transcript_metadata import resolved_transcript_metadata  # noqa: F401


def main(*, argv=None, clarification_resolver=None, result_callback=None, event_callback=None) -> None:
    """Start a terminal or GUI session with the caller's interaction hooks."""
    from aso_agents.intake.cli import main as run

    return run(argv=argv, clarification_resolver=clarification_resolver,
               result_callback=result_callback, event_callback=event_callback)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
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
