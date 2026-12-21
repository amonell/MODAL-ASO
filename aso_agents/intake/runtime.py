"""Explicit intake operations used by pipeline stages and reference resolvers."""

from aso_agents.chemistry_agent import chemistry_agent  # noqa: F401
from aso_agents.goal_values import register_pipeline_alert as _register_pipeline_alert  # noqa: F401
from aso_agents.intake.annotation import (  # noqa: F401
    _annotate_gapmer_off_targets, _build_gapmer_kmer_index_by_len, _fetch_genome_slice,
    _parse_gtf_attributes,
)
from aso_agents.intake.catalog import (  # noqa: F401
    _build_isoform_cdna_sequences, _normalize_ensembl_gene_id, _resolve_gene_id,
    _resolve_patient_reference_fasta,
)
from aso_agents.intake.comparative import (  # noqa: F401
    _annotate_gapmer_conservation, _annotate_gapmer_cross_species_matches,
    _annotate_gapmer_genomic_coords, _annotate_steric_cross_species_matches,
    _continuous_genomic_span_from_segments, _cross_species_requested_species,
    _map_cdna_range_to_genomic_segments, _normalize_cross_species_ortholog_candidates,
    _resolve_cross_species_cdna_sequences, _resolve_cross_species_gene_targets,
    _strip_cdna_location_columns,
)
from aso_agents.intake.constraints import (  # noqa: F401
    _allows_homopolymer_runs, _apply_allow_all_homopolymers, _chemistry_length_for_label,
    _chemistry_platform_for_label, _coerce_non_negative_int, _coerce_standard_exon_constraint_label,
    _dedupe_region_rows, _ensure_homopolymer_constraint, _format_idt_and_synthesis,
    _normalize_region_constraints_in_goal, _normalize_region_rows, _region_constraint_exon_label,
    _resolve_gapmer_chemistry,
)
from aso_agents.intake.construction import (  # noqa: F401
    _annotate_gapmer_uniqueness, _build_gapmer_bed_rows, _build_gapmer_program_region_rows,
    _build_steric_program_region_rows, _collect_gapmer_region_rows, _design_program_goal_copy,
    _export_gapmer_uniqueness_csv, _resolve_homopolymer_per_base_limits,
    _select_design_program_isoform_label, _site_constraint_coordinate_clarification_payload,
)
from aso_agents.intake.explicit_targets import (  # noqa: F401
    _ensure_explicit_splice_target_context, _ensure_isoform_transcripts_for_target_region,
)
from aso_agents.intake.exports import (  # noqa: F401
    _auto_export_genbank, _extract_requested_binding_limit, _extract_requested_gc_bounds, _make_run_dir,
    _persist_outputs, _write_excel_for_results, _write_steric_bed, _write_strategy_route_csv,
)
from aso_agents.intake.features import (  # noqa: F401
    _constraint_entries_for_scope, _constraint_rows_in_output_space, _materialize_region_constraint_entry,
    _materialize_region_constraints, _select_constraint_primary_isoform,
)
from aso_agents.intake.html import _generate_goal_intake_html_report, _normalize_label  # noqa: F401
from aso_agents.intake.intake import (  # noqa: F401
    _audit_request_obligations, _goal_has_binding_execution_scope, _normalize_intake_output,
    _repair_binding_site_constraints_sync, run_goal_intake_step,
)
from aso_agents.intake.normalization import _coerce_positive_int, _safe_float, _safe_int  # noqa: F401
from aso_agents.intake.overlap import (  # noqa: F401
    _annotate_tiles_target_feature_overlaps, _apply_region_constraints_to_rows,
    _constraints_can_seed_without_base, _enforce_motif_target_level_requirement,
    _enforce_region_constraint_overlap_requirement, _infer_aso_overlap_requirement_from_request_text,
    _tile_row_overlap_intervals,
)
from aso_agents.intake.programs import (  # noqa: F401
    _apply_explicit_transcript_lock_from_request_text, _normalize_design_programs_in_goal,
    _normalize_isoform_scope_source, _normalize_steric_targeting_policy,
)
from aso_agents.intake.region_rows import (  # noqa: F401
    _intersect_bed_rows, _make_steric_bed_rows, _strand_char,
)
from aso_agents.intake.resolution import (  # noqa: F401
    _reconcile_inferred_mane_reference, _resolve_isoform_transcripts,
)
from aso_agents.intake.services import (  # noqa: F401
    get_species_config, list_transcripts, lookup_gene_by_id, lookup_gene_id,
)
from aso_agents.intake.snapgene import _prepare_snapgene_objectives, _revcomp  # noqa: F401
from aso_agents.intake.splice_plan import (  # noqa: F401
    _cached_authoritative_exon_nomenclature_mapping, _compute_splice_site_plan,
    _declared_reference_isoform_labels, _resolve_authoritative_transcript_exon_ordinal,
)
from aso_agents.intake.splice_sites import (  # noqa: F401
    _build_modified_explicit_target_transcript, _build_safeguard_candidates_by_target,
    _canonical_site_label, _default_safeguards_from_candidates, _evaluation_targets_are_splice_scoped,
    _evaluation_targets_to_explicit_splice_targets, _measured_safeguard_site_labels,
    _routing_preservation_context,
)
from aso_agents.intake.strategy import (  # noqa: F401
    _annotate_gapmer_selection_ranks, _coerce_nonnegative_int, _compute_steric_regions,
    _ensure_default_splice_context, _ensure_knockdown_splice_strategy, _load_genome_fasta,
    _looks_like_refseq_transcript_accession, _normalize_target_region, _resolve_gapmer_uniqueness_context,
    _resolve_run_splice_eval, _resolve_run_splice_router, _resolve_uniqueness_target_label,
    _seed_default_isoform_objectives,
)
from aso_agents.intake.terminal import _agentic_progress_signature  # noqa: F401
from aso_agents.intake.tile_files import (  # noqa: F401
    _annotate_tile_rows_with_rnafold, _build_cdna_gapmer_tiles, _ensure_tiles_json_rnafold_annotations,
    _map_cdna_bed_rows_to_genomic, _map_genomic_bed_rows_to_cdna, _patient_variant_cdna_projection,
    _write_tiles_json_payload,
)
from aso_agents.intake.transcript_choice import (  # noqa: F401
    _apply_initial_tiling_filters, _build_splice_sites_for_eval, _build_strategy_label_aliases,
    _ensure_isoform_transcripts_for_knockdown, _extract_splice_sites, _fetch_transcript_structure,
    _load_all_transcripts_for_gene, _recommend_transcript_for_splice_eval, _sanitize_label,
    _select_primary_transcript,
)
from aso_agents.intake.variants import _resolve_patient_variant_context  # noqa: F401
from aso_agents.parameter_constraints import (  # noqa: F401
    apply_parameter_constraints_to_goal, filter_tiles_json, sequence_passes_homopolymer_limits,
)
from aso_agents.species_config import normalize_species  # noqa: F401
from aso_agents.transcript_chooser_agent import (  # noqa: F401
    get_transcript_structure, _source_identifier_matches,
)
from aso_agents.transcript_metadata import resolved_transcript_metadata  # noqa: F401
