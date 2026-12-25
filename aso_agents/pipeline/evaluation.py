"""Evaluate supplied sets and preserve their measurements for reporting."""

import json
from copy import deepcopy
from typing import Any, Dict, List, Optional

from . import (
    clarifications as clarification_rules, comparisons as set_comparison,
    design_goals as goal_preparation, outcomes as workflow_outcomes, provided_inputs,
    runtime as runtime_services, scoring as scoring_tools, screening as screening_inputs,
    target_questions, task_graph as task_dependencies, tasks as task_results,
)
from aso_agents.evaluation_evidence import (
    alternative_transcripts_without_exact_binding, annotate_binding_evidence,
    reference_context as evaluation_reference_context,
)
from aso_agents.report_rows import _optional_int
from aso_agents.sequence_orientation import molecule_key, preferred_binding_hits
from aso_agents.species_config import normalize_species


def _evaluate_existing_asos_payload(
    *,
    state: Dict[str, Any],
    request_envelope: Dict[str, Any],
    run_dir: str,
    task_id: str,
    provided_asos_override: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    provided_asos = (deepcopy(provided_asos_override) if provided_asos_override is not None
                     else provided_inputs._normalize_provided_asos(request_envelope))
    if not provided_asos:
        generated_inputs = screening_inputs._generated_evaluation_inputs(state, task_id)
        if generated_inputs.get("error"):
            return generated_inputs
        provided_asos = provided_inputs._normalize_provided_asos({"provided_asos": generated_inputs.get("rows") or []})
    if not provided_asos:
        return {"error": "provided_asos_missing"}

    execution_scope = screening_inputs._complete_task_evaluation_scope(state, request_envelope, run_dir, task_id)
    if execution_scope.get("error"):
        return execution_scope
    request_envelope = execution_scope["context"]
    candidate_run_dirs = task_results._candidate_run_dirs_for_task(state, request_envelope)
    reference_context = goal_preparation._reference_goal_context_for_request(candidate_run_dirs)
    base_goal = reference_context.get("structured_goal") if isinstance(reference_context.get("structured_goal"), dict) else {}
    eval_goal = screening_inputs._overlay_request_context_on_goal(base_goal, request_envelope, str(state.get("request") or ""))
    species = normalize_species(
        request_envelope.get("species")
        or eval_goal.get("species")
        or (base_goal.get("species") if isinstance(base_goal, dict) else None)
        or "human"
    )
    eval_goal["species"] = species
    runtime = runtime_services._goal_runtime_module()
    reconcile_mane = getattr(runtime, "_reconcile_inferred_mane_reference", None)
    if callable(reconcile_mane):
        user_evidence = [str(state.get("request") or "")]
        for answer in clarification_rules._clarification_qa_history(state):
            if answer.get("answer_source") == "external_user":
                user_evidence.append(str(answer.get("answer") or ""))
        reference_note: Dict[str, Any] = {}
        if reconcile_mane(eval_goal, reference_note, "\n".join(user_evidence)):
            note = (reference_note.get("isoform_resolution_notes") or {}).get("mane_reference_attested") or {}
            selected = str(note.get("selected_transcript_id") or "")
            discarded = {
                str(item).casefold() for item in note.get("discarded_model_accessions") or []
                if str(item).strip()
            }
            if selected and discarded:
                def _sync_evaluation_reference(value: Any) -> Any:
                    if isinstance(value, dict):
                        return {key: _sync_evaluation_reference(item) for key, item in value.items()}
                    if isinstance(value, list):
                        return [_sync_evaluation_reference(item) for item in value]
                    return selected if isinstance(value, str) and value.casefold() in discarded else value
                request_envelope = _sync_evaluation_reference(request_envelope)
            request_envelope["transcript_id"] = selected
            if isinstance(eval_goal.get("evaluation_targets"), list):
                request_envelope["evaluation_targets"] = deepcopy(eval_goal["evaluation_targets"])
    evaluation_targets = goal_preparation._normalize_evaluation_targets(
        request_envelope.get("evaluation_targets") or eval_goal.get("evaluation_targets")
    )
    eval_goal["evaluation_targets"] = deepcopy(evaluation_targets)
    isoform_transcripts, all_transcripts_full, catalog_notes = screening_inputs._ensure_eval_transcript_catalog(eval_goal, runtime)
    transcript_id, iso_label, transcript_entry = screening_inputs._choose_eval_transcript(
        eval_goal,
        isoform_transcripts,
        all_transcripts_full,
        runtime,
    )
    from ..evaluation_identity import (
        declared_evaluation_context, bind_primary_evaluation_identity, screening_catalog_labels,
    )
    declared_context, declared_basis = declared_evaluation_context(state, request_envelope, task_id)
    try:
        identity_binding = bind_primary_evaluation_identity(eval_goal, transcript_entry, declared_context)
    except ValueError as exc:
        return {"error": str(exc), "task_type": "evaluate_existing_aso_set",
                "transcript_id": transcript_id, "declared_context_basis": declared_basis}
    identity_binding["declared_context_basis"] = declared_basis
    species = normalize_species(eval_goal.get("species"))
    if identity_binding.get("inherited_identity_changed"):
        loader = getattr(runtime, "_load_all_transcripts_for_gene", None)
        refresh_goal = deepcopy(eval_goal)
        refresh_goal.pop("isoform_transcripts", None)
        refresh_goal.pop("all_transcripts_full", None)
        try:
            refreshed = loader(refresh_goal) if callable(loader) and eval_goal.get("gene_id") else {}
        except Exception as exc:
            refreshed = {}
            catalog_notes.append(f"primary_evaluation_catalog_refresh_failed:{exc}")
        accepted = screening_catalog_labels(refreshed or {}, None, eval_goal, identity_binding)
        # Existing explicitly resolved records retain their version and geometry.
        for label in accepted:
            all_transcripts_full.setdefault(label, deepcopy(refreshed[label]))
        identity_binding["refreshed_catalog_labels"] = sorted(accepted)
    primary_catalog_labels = screening_catalog_labels(
        {**all_transcripts_full, **isoform_transcripts}, iso_label, eval_goal, identity_binding,
    )
    eval_goal["isoform_transcripts"] = {label: deepcopy(entry) for label, entry in
        {**all_transcripts_full, **isoform_transcripts}.items() if label in primary_catalog_labels}
    eval_goal["all_transcripts_full"] = deepcopy(eval_goal["isoform_transcripts"])
    identity_binding["screening_catalog_labels"] = sorted(primary_catalog_labels)
    from ..evaluation_feature_identity import resolve_evaluation_target_identities
    evaluation_targets = resolve_evaluation_target_identities(
        evaluation_targets, {**all_transcripts_full, **isoform_transcripts}, transcript_id,
        resolver=getattr(runtime, "_cached_authoritative_exon_nomenclature_mapping", None),
    )
    eval_goal["evaluation_targets"] = deepcopy(evaluation_targets)
    load_genome = getattr(runtime, "_load_genome_fasta", None)
    genome = None
    if callable(load_genome):
        try:
            genome = load_genome(species)
        except Exception:
            genome = None

    from ..design_review import current
    if reviewer := current():
        reviewer.plan(run_dir, eval_goal, supplied=True)
        provided_asos = reviewer.choose(provided_asos, title="ASOs for evaluation")

    patient_reference_fasta = None
    patient_ref_payload = eval_goal.get("patient_reference") if isinstance(eval_goal.get("patient_reference"), dict) else None
    if isinstance(patient_ref_payload, dict):
        patient_reference_fasta = patient_ref_payload.get("fasta_path")
    if not patient_reference_fasta:
        resolve_patient_reference_fasta = getattr(runtime, "_resolve_patient_reference_fasta", None)
        if callable(resolve_patient_reference_fasta):
            try:
                patient_reference_fasta = resolve_patient_reference_fasta(eval_goal)
            except Exception:
                patient_reference_fasta = None

    build_cdna = getattr(runtime, "_build_isoform_cdna_sequences", None)
    mapping_catalog = {**all_transcripts_full, **isoform_transcripts}
    from ..dependency_references import requested_dependency_contexts, merge_reference_catalog
    dependency_contexts, reference_context_coverage = requested_dependency_contexts(
        candidate_run_dirs, request_envelope, goal_preparation._reference_goal_context_for_request, normalize_species)
    dependency_catalog_sources = []
    for dependency in dependency_contexts:
        dependency_goal = deepcopy(dependency['structured_goal'])
        if dependency.get('run_dir') == reference_context.get('run_dir'):
            incoming = {**all_transcripts_full, **isoform_transcripts}
        else:
            dependency_isoforms, dependency_all, dependency_notes = screening_inputs._ensure_eval_transcript_catalog(dependency_goal, runtime)
            incoming = {**dependency_all, **dependency_isoforms}
            catalog_notes.extend(dependency_notes)
        merge_reference_catalog(mapping_catalog, incoming, dependency_goal, normalize_species)
        dependency_catalog_sources.append({'run_dir': dependency.get('run_dir'),
            'species': dependency_goal.get('species'), 'gene_symbol': dependency_goal.get('gene_symbol'),
            'gene_id': dependency_goal.get('gene_id'), 'catalog_labels': list(incoming)})
    cdna_source = mapping_catalog
    cdna_map = {}
    if callable(build_cdna) and isinstance(cdna_source, dict) and cdna_source:
        try:
            cdna_map = build_cdna(cdna_source, species, reference_fasta=patient_reference_fasta) or {}
        except Exception:
            cdna_map = {}

    trace_context = None
    for candidate in candidate_run_dirs:
        collected = set_comparison._collect_generated_stage_sets(candidate)
        if any(collected.get("sources", {}).values()):
            trace_context = {"run_dir": candidate, **collected}
            break
    reference_candidate_rows = set_comparison._collect_generated_candidate_rows(str(trace_context.get("run_dir"))) if isinstance(trace_context, dict) and trace_context.get("run_dir") else []

    request_text = str(state.get("request") or "")
    request_classifications = task_dependencies._normalize_text_list(request_envelope.get("request_classifications"))
    splice_related = bool(
        str(eval_goal.get("intent") or "").strip().lower() == "splice_modulation"
        or any(item.lower() in {"splice_modification", "splice_modulation"}
               for item in request_classifications)
        or any(target.get("desired_delta") not in (None, "", "unspecified")
               or target.get("desired_outcome") not in (None, "", "unspecified")
               for target in evaluation_targets if isinstance(target, dict))
    )
    from ..transcript_reference import catalog_genomes
    genomes_by_label = catalog_genomes(mapping_catalog, species, runtime, patient_reference_fasta)
    primary_reference_entry = mapping_catalog.get(iso_label) or transcript_entry or {}
    primary_reference_binding = primary_reference_entry.get("reference_binding") or {}
    primary_reference_species = primary_reference_binding.get("species") or species
    target_context_text = goal_preparation._stringify_request_context(eval_goal.get("target_context"))
    rows: List[Dict[str, Any]] = []
    splice_groups: Dict[str, Dict[str, Any]] = {}
    limitations: List[str] = []
    for coverage in reference_context_coverage:
        if coverage['status'] != 'resolved':
            limitations.append('Requested dependency reference is unavailable: ' + json.dumps(coverage['requested_identity'], sort_keys=True))
    near_match_budget = len(provided_asos) if len(provided_asos) <= 20 else 0
    near_match_skipped_count = 0

    for row in provided_asos:
        entry = dict(row)
        entry["species"] = species
        entry["gene_symbol"] = str(eval_goal.get("gene_symbol") or "").strip() or None
        entry["target_context"] = target_context_text
        entry["normalized_sequence"] = str(entry.get("sequence") or "")
        confirmation = (state.get("provided_sequence_role_confirmations") or {}).get(molecule_key(entry))
        if isinstance(confirmation, dict):
            entry["sequence_role_confirmation"] = deepcopy(confirmation)
        mapping_hits = screening_inputs._build_sequence_mapping_hits(
            entry=entry,
            isoform_transcripts=mapping_catalog,
            cdna_map=cdna_map if isinstance(cdna_map, dict) else {},
            runtime=runtime,
            species=species,
            preferred_transcript_id=transcript_id,
            genome=genome,
            genomes_by_label=genomes_by_label,
        )
        reference_hits = workflow_outcomes._match_reference_candidate_rows(entry, reference_candidate_rows)
        entry["reference_candidate_hits"] = reference_hits[:8]
        entry["reference_candidate_hit_count"] = len(reference_hits)
        binding_hits = preferred_binding_hits(entry, mapping_hits)
        binding_reference_hits = preferred_binding_hits(entry, reference_hits)
        # Keep both search hypotheses, but never use a sense match as evidence
        # for the supplied physical ASO without the user's role confirmation.
        entry["mapping_hits"] = mapping_hits
        entry["mapping_hit_count"] = len(mapping_hits)
        entry["binding_hit_count"] = len(binding_hits)
        preferred_hit = binding_hits[0] if binding_hits else {}
        preferred_reference_hit = binding_reference_hits[0] if binding_reference_hits else {}
        if preferred_hit:
            entry["mapping_status"] = "mapped"
            entry["comparison_sequence"] = str(preferred_hit.get("matched_target_sequence") or entry.get("comparison_sequence") or entry.get("sequence") or "")
            entry["normalized_sequence"] = entry["comparison_sequence"]
            entry["transcript_id"] = str(preferred_hit.get("transcript_id") or "").strip() or None
            entry["isoform_label"] = str(preferred_hit.get("isoform_label") or "").strip() or None
            entry["mapping_scope"] = str(preferred_hit.get("mapping_scope") or "").strip() or None
            entry["cdna_start"] = preferred_hit.get("cdna_start")
            entry["cdna_end"] = preferred_hit.get("cdna_end")
            entry["locus_relative_start"] = preferred_hit.get("locus_relative_start")
            entry["locus_relative_end"] = preferred_hit.get("locus_relative_end")
            if isinstance(preferred_hit.get("locus_span"), dict):
                entry["locus_span"] = deepcopy(preferred_hit["locus_span"])
            entry["genomic_segments"] = deepcopy(preferred_hit.get("genomic_segments") or [])
            entry["strand"] = preferred_hit.get("strand")
            if isinstance(preferred_hit.get("genomic_span"), dict):
                entry["genomic_span"] = deepcopy(preferred_hit["genomic_span"])
            for field in ("phastcons", "phylop"):
                if preferred_hit.get(field) is not None:
                    entry[field] = preferred_hit.get(field)
        elif preferred_reference_hit:
            entry["mapping_status"] = "matched_reference_candidate"
            entry["comparison_sequence"] = str(preferred_reference_hit.get("matched_target_sequence") or entry.get("comparison_sequence") or entry.get("sequence") or "")
            entry["normalized_sequence"] = entry["comparison_sequence"]
            entry["transcript_id"] = transcript_id
            entry["isoform_label"] = iso_label
            chrom = str(
                preferred_reference_hit.get("Chrom")
                or preferred_reference_hit.get("chrom")
                or preferred_reference_hit.get("chr")
                or ""
            ).strip()
            start_raw = preferred_reference_hit.get("Start") or preferred_reference_hit.get("start") or preferred_reference_hit.get("start_bp")
            end_raw = preferred_reference_hit.get("End") or preferred_reference_hit.get("end") or preferred_reference_hit.get("end_bp")
            try:
                span_start = int(start_raw)
                span_end = int(end_raw)
            except Exception:
                span_start = None
                span_end = None
            if span_start is not None and span_end is not None:
                if str(start_raw) == str(preferred_reference_hit.get("start_bp") or ""):
                    span_start += 1
                entry["genomic_segments"] = [{"chrom": chrom, "start": int(span_start), "end": int(span_end)}] if chrom else []
                entry["genomic_span"] = {
                    "chrom": chrom or None,
                    "start": int(span_start),
                    "end": int(span_end),
                    "length": abs(int(span_end) - int(span_start)) + 1,
                }
            entry["strand"] = preferred_reference_hit.get("Strand") or preferred_reference_hit.get("strand")
            if preferred_reference_hit.get("Phastcon") is not None:
                try:
                    entry["phastcons"] = float(preferred_reference_hit.get("Phastcon"))
                except Exception:
                    pass
            if preferred_reference_hit.get("PhyloP") is not None or preferred_reference_hit.get("phylop") is not None:
                try:
                    entry["phylop"] = float(preferred_reference_hit.get("PhyloP") or preferred_reference_hit.get("phylop"))
                except Exception:
                    pass
            primary_label = (
                preferred_reference_hit.get("primary_label")
                or preferred_reference_hit.get("selected_label")
                or preferred_reference_hit.get("shared_context_label")
            )
            primary_direction = preferred_reference_hit.get("primary_direction") or preferred_reference_hit.get("selected_direction")
            entry["splice_eval_summary"] = {
                **screening_inputs._splice_summary_from_scored_row(preferred_reference_hit),
                "primary_label": primary_label,
                "primary_direction": primary_direction,
            }
            entry["stage_results"] = {
                **(entry.get("stage_results") if isinstance(entry.get("stage_results"), dict) else {}),
                "mapping": {"status": "pass", "reason_code": "matched_reference_candidate"},
            }
        else:
            entry["mapping_status"] = "unmapped"
            entry["genomic_segments"] = []
            entry["strand"] = None

        if trace_context and provided_inputs._entry_sequence_variants(entry):
            entry.update(workflow_outcomes._sequence_stage_trace(entry, trace_context.get("stage_sets") or {}, stage_sources=trace_context.get('sources')))
        else:
            entry["stage_presence"] = {}
            entry["stage_matches"] = {}
            entry["first_drop_stage"] = ""
            entry["first_drop_reason"] = "no_generated_reference_context"
            entry["terminal_classification"] = "no_generated_reference_context"
            entry["terminal_status"] = "no_generated_reference_context"
            entry["entered_pipeline"] = False
            entry["stage_results"] = {
                "normalization": {"status": "pass"},
                "mapping": {"status": "pass" if preferred_hit else "fail"},
                "region_membership": {"status": "not_run"},
                "sequence_filters": {"status": "not_run"},
                "expression_annotation": {"status": "not_run"},
                "splice_eval": {"status": "not_run"},
                "uniqueness_scoring": {"status": "not_run"},
                "routing_eligibility": {"status": "not_run"},
                "ranking": {"status": "not_run"},
            }
        entry["near_match_search"] = {"status": "not_run", "reason": "exact_binding_mapping_available"}
        if preferred_reference_hit and not preferred_hit:
            stage_results = entry.get("stage_results") if isinstance(entry.get("stage_results"), dict) else {}
            mapping_stage = stage_results.get("mapping") if isinstance(stage_results.get("mapping"), dict) else {}
            mapping_stage["status"] = "pass"
            mapping_stage["reason_code"] = "matched_reference_candidate"
            stage_results["mapping"] = mapping_stage
            # A matching sequence establishes the mapping. Only the matched
            # record's own prediction can establish a completed splice check.
            stage_results["splice_eval"] = screening_inputs._splice_stage_from_scored_row(preferred_reference_hit)
            entry["stage_results"] = stage_results
        alternative_contexts = alternative_transcripts_without_exact_binding(
            mapping_catalog, [*binding_hits, *binding_reference_hits]
        )
        if (not preferred_hit and not preferred_reference_hit) or alternative_contexts:
            if near_match_budget > 0:
                near_matches = screening_inputs._best_locus_near_matches(
                    entry=entry,
                    isoform_transcripts=mapping_catalog,
                    runtime=runtime,
                    genome=genome,
                    preferred_transcript_id=transcript_id,
                    genomes_by_label=genomes_by_label,
                )
                from ..mapping_evidence import cdna_near_matches
                mature_matches = cdna_near_matches(entry, mapping_catalog, cdna_map,
                    getattr(runtime, "_map_cdna_range_to_genomic_segments", None), transcript_id)
                near_matches = mature_matches + near_matches
                entry["near_match_search"] = {
                    "status": "performed",
                    "rna_contexts": (["mature_spliced_cdna"] if cdna_map else []) +
                                    (["unspliced_transcript_locus_pre_mrna"] if any(value is not None for value in genomes_by_label.values()) else []),
                    "orientations": ["input_sequence", "reverse_complement"],
                    "cdna_tied_position_limit_per_transcript_orientation": 5,
                    "locus_tied_position_limit_per_transcript_orientation": 1,
                    "retained_locus_transcripts_per_orientation": 5,
                    "requested_locus_transcript_retained_separately": True,
                    "mismatch_metric": "ungapped Hamming distance over the full oligo length",
                    "indels_searched": False, "genome_wide_search": False,
                    "alternative_transcripts_without_exact_binding": alternative_contexts,
                }
                near_match_budget -= 1
            else:
                near_matches = []
                near_match_skipped_count += 1
                entry["near_match_skipped_reason"] = "large_provided_aso_set"
                entry["near_match_search"] = {"status": "not_run", "reason": "large_provided_aso_set"}
            entry["near_match_candidates"] = near_matches
        else:
            entry["near_match_candidates"] = []

        if splice_related and preferred_hit and bool(preferred_hit.get("is_contiguous_genomic_span")):
            row_transcript_id = str(preferred_hit.get("transcript_id") or "").strip()
            if row_transcript_id:
                group = splice_groups.setdefault(
                    row_transcript_id,
                    {
                        "entries": [],
                        "isoform_label": preferred_hit.get("isoform_label"),
                        "transcript_id": row_transcript_id,
                    },
                )
                group["entries"].append(entry)
        elif splice_related and preferred_hit and not bool(preferred_hit.get("is_contiguous_genomic_span")):
            screening_inputs._record_provided_splice_skip(entry, "discontinuous_genomic_mapping")
            limitations.append(
                f"{entry.get('name') or entry.get('aso_id')}: mapping spans discontinuous genomic segments, so splice scoring was skipped."
            )
        elif splice_related and not preferred_hit and not preferred_reference_hit:
            screening_inputs._record_provided_splice_skip(entry, "no_exact_binding_mapping")
            near_matches = entry.get("near_match_candidates") if isinstance(entry.get("near_match_candidates"), list) else []
            if near_matches:
                best_near = near_matches[0] if isinstance(near_matches[0], dict) else {}
                mismatch_count = best_near.get("mismatch_count")
                transcript_text = str(best_near.get("transcript_id") or "").strip()
                limitations.append(
                    f"{entry.get('name') or entry.get('aso_id')}: no exact match was found across the annotated transcript pre-mRNA locus, so splice scoring was skipped. Near-match candidates have explicit orientation hypotheses; same-strand similarity alone does not establish binding of a supplied antisense oligo."
                )
            elif entry.get("near_match_skipped_reason") == "large_provided_aso_set":
                limitations.append(
                    f"{entry.get('name') or entry.get('aso_id')}: no exact transcript-locus match was found, so splice scoring was skipped; exhaustive near-match scanning was skipped for this large provided-ASO table."
                )
            else:
                limitations.append(
                    f"{entry.get('name') or entry.get('aso_id')}: transcript mapping was not found across the annotated transcript pre-mRNA locus, so splice scoring was skipped."
                )
        orientation_interpretation = provided_inputs._provided_aso_orientation_interpretation(entry)
        if orientation_interpretation:
            entry["orientation_interpretation"] = orientation_interpretation
        rows.append(entry)

    if splice_related and splice_groups:
        from ..request_variant_file import from_user_request
        request_calls = from_user_request(target_questions._user_authored_request_text(state.get("request")), eval_goal)
        output_dir = task_results._task_output_dir(run_dir, task_id)
        build_splice_sites = getattr(runtime, "_build_splice_sites_for_eval", None)
        isoform_catalog = mapping_catalog
        for group_number, (group_transcript_id, group) in enumerate(splice_groups.items(), 1):
            group_entries = group.get("entries") if isinstance(group.get("entries"), list) else []
            if not group_entries:
                continue
            local_iso_label = str(group.get("isoform_label") or "").strip() or None
            local_transcript_entry = None
            if local_iso_label and isinstance(isoform_catalog.get(local_iso_label), dict):
                local_transcript_entry = isoform_catalog.get(local_iso_label)
            elif isinstance(isoform_catalog.get(group_transcript_id), dict):
                local_transcript_entry = isoform_catalog.get(group_transcript_id)
            local_goal = deepcopy(eval_goal)
            local_binding = (local_transcript_entry or {}).get("reference_binding") or {}
            local_goal["species"] = local_binding.get("species") or species
            local_patient_reference = patient_reference_fasta if local_binding.get("patient_reference_applied") else None
            local_goal["transcript_policy"] = "user_locked"
            local_goal["transcript_lock"] = {"kind": "explicit_id", "value": group_transcript_id}
            if local_transcript_entry and local_iso_label:
                local_goal["isoform_transcripts"] = {local_iso_label: deepcopy(local_transcript_entry)}
            splice_sites = []
            if callable(build_splice_sites):
                try:
                    splice_sites = build_splice_sites(local_goal, local_iso_label, window_bp=10) or []
                except Exception:
                    splice_sites = []
            splice_sites, site_scope = screening_inputs._provided_splice_site_context(
                local_transcript_entry, group_transcript_id, splice_sites,
                evaluation_targets, group_entries,
            )
            for entry in group_entries:
                entry.setdefault("splice_eval_summary", {})["site_search_scope"] = deepcopy(site_scope)
            if not splice_sites:
                for entry in group_entries:
                    screening_inputs._record_provided_splice_skip(entry, "splice_site_context_unavailable")
                    entry["splice_eval_summary"]["site_search_scope"] = deepcopy(site_scope)
                limitations.append(f"{group_transcript_id}: no compatible splice-site coordinates were available for scoring.")
                continue
            splice_sites_json = json.dumps({"sites": splice_sites}, ensure_ascii=False) if splice_sites else None

            tiles_rows: List[Dict[str, Any]] = []
            submitted = []
            for entry in group_entries:
                genomic_span = entry.get("genomic_span") if isinstance(entry.get("genomic_span"), dict) else {}
                chrom = str(genomic_span.get("chrom") or "").strip()
                start = genomic_span.get("start")
                end = genomic_span.get("end")
                if not chrom or not isinstance(start, int) or not isinstance(end, int):
                    screening_inputs._record_provided_splice_skip(entry, "missing_genomic_span")
                    entry["splice_eval_summary"]["site_search_scope"] = deepcopy(site_scope)
                    continue
                name = str(entry.get("aso_id") or entry.get("name") or "").strip() or f"aso_{len(tiles_rows)+1}"
                tiles_rows.append(
                    {
                        "name": name,
                        "input_row_id": entry.get("input_row_id"),
                        "Chrom": chrom,
                        "Start": int(start) - 1,
                        "End": int(end),
                        "Strand": entry.get("strand") or "+",
                        "Sequence": entry.get("comparison_sequence") or entry.get("sequence"),
                    }
                )
                submitted.append(entry)
            if not tiles_rows:
                continue
            tiles_payload = {"rows": tiles_rows, "schema": {"columns": {}}}
            # The scorer writes fixed basenames next to its input. Keep each
            # transcript's complete and filtered tables in its own directory.
            group_dir = output_dir if len(splice_groups) == 1 else output_dir / f"splice_group_{group_number}"
            group_dir.mkdir(parents=True, exist_ok=True)
            tiles_json_path = group_dir / f"{task_id}_{group_transcript_id}_splice_tiles.json"
            tiles_json_path.write_text(json.dumps(tiles_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            splice_eval = scoring_tools._run_splice_eval_on_tiles_json(
                initial_tiles_path=str(tiles_json_path),
                structured_goal=local_goal,
                transcript_id=group_transcript_id,
                patient_reference_fasta=local_patient_reference,
                splice_sites_json=splice_sites_json,
                runtime=runtime,
                request_calls=request_calls.for_binding(local_binding) if request_calls is not None else None,
            )
            if splice_eval.get("error"):
                limitations.append(f"{group_transcript_id}: splice evaluation failed ({splice_eval.get('error')}).")
                for entry in submitted:
                    entry["splice_eval_summary"]["splice_eval_status"] = "failed"
                    entry["stage_results"]["splice_eval"] = screening_inputs._splice_stage_from_scored_row(entry["splice_eval_summary"])
                continue
            skipped_count = _optional_int(splice_eval.get("skipped_count"))
            result_count = _optional_int(splice_eval.get("count")) or _optional_int(splice_eval.get("evaluated"))
            if skipped_count:
                denominator = f"/{result_count}" if result_count else ""
                limitations.append(
                    f"{group_transcript_id}: splice evaluation skipped {skipped_count}{denominator} submitted ASOs; consult each ASO's recorded splice_eval_skip_reason and site_search_scope."
                )
            from ..supplied_splice_results import supplied_splice_results
            predictions, warnings = supplied_splice_results(tiles_rows, splice_eval, group_transcript_id)
            limitations.extend(f"{group_transcript_id} · {note}" for note in warnings)
            for entry, (record, membership) in zip(submitted, predictions, strict=True):
                summary = (screening_inputs._splice_summary_from_scored_row(record) if record is not None else
                           {"splice_eval_status": "unavailable", "splice_eval_skip_reason": "no_verified_result"})
                summary["site_search_scope"] = deepcopy(site_scope)
                if membership is not None:
                    summary["parameter_filter_status"] = membership
                entry["splice_eval_summary"] = summary
                entry["stage_results"]["splice_eval"] = screening_inputs._splice_stage_from_scored_row(summary)

    provided_aso_scoring = screening_inputs._score_provided_asos_with_existing_pipeline(
        rows=rows,
        eval_goal=eval_goal,
        cdna_map={label: sequence for label, sequence in cdna_map.items() if label in primary_catalog_labels}
                 if isinstance(cdna_map, dict) else {},
        iso_label=iso_label,
        runtime=runtime,
        run_dir=run_dir,
        task_id=task_id,
        splice_related=splice_related,
        reference_transcript_id=transcript_id,
    )
    requested_sites = screening_inputs._filter_splice_sites_by_targets(
        screening_inputs._build_transcript_splice_sites_for_eval(transcript_entry), evaluation_targets
    )
    from ..mapping_evidence import (
        requested_feature_membership, annotate_reference_junctions,
        supplied_molecule_sequence_metrics, principal_reference_exon_membership,
    )
    feature_targets = evaluation_targets or ([{"exon_label":eval_goal.get("exon_label"), "transcript_id":transcript_id}] if eval_goal.get("exon_label") else [])
    # These are canonical validated biological target objects, whose contract is
    # one-based inclusive. Keep the standalone geometry helper strict for raw input.
    feature_targets = [{**target, "coordinate_system": target.get("coordinate_system") or "1based_inclusive"}
                       for target in feature_targets if isinstance(target, dict)]
    from ..reference_provenance import evaluation_catalog_provenance
    # This attests each alignment's exact reference identity and exon geometry.
    # Membership must be computed afterwards or valid primary alignments appear
    # unresolved despite the geometry being present in the delivered payload.
    reference_catalog = evaluation_catalog_provenance(mapping_catalog, cdna_map, rows,
        task_results._task_output_dir(run_dir, task_id, request_envelope=request_envelope))
    for entry in rows:
        entry.update(supplied_molecule_sequence_metrics(entry.get("sequence")))
        entry["principal_reference_exon_membership"] = principal_reference_exon_membership(
            entry, transcript_id,
        )
        annotate_binding_evidence(entry, requested_sites, transcript_id)
        entry["requested_feature_membership"] = requested_feature_membership(
            entry, feature_targets, transcript_entry, transcript_id, catalog=mapping_catalog,
        )
        annotate_reference_junctions(entry, mapping_catalog)
    if isinstance(provided_aso_scoring, dict):
        off_target_result = provided_aso_scoring.get("off_target_mapping")
        if isinstance(off_target_result, dict) and off_target_result.get("error"):
            limitations.append(f"Provided-ASO exact off-target scoring failed ({off_target_result.get('error')}).")
        uniqueness_result = provided_aso_scoring.get("isoform_uniqueness")
        if isinstance(uniqueness_result, dict):
            if uniqueness_result.get("error"):
                limitations.append(f"Provided-ASO isoform uniqueness scoring failed ({uniqueness_result.get('error')}).")
            elif str(uniqueness_result.get("status") or "").strip().lower() == "not_run":
                reason = str(uniqueness_result.get("reason") or "not_available").strip()
                limitations.append(f"Provided-ASO isoform uniqueness scoring was not run ({reason}).")
        ranking_result = provided_aso_scoring.get("selection_ranking")
        if isinstance(ranking_result, dict) and ranking_result.get("error"):
            limitations.append(f"Provided-ASO normal ranking failed ({ranking_result.get('error')}).")

    payload = {
        "task_type": "evaluate_existing_aso_set",
        "execution_scope": {key: execution_scope[key] for key in ("status", "receipt_path")},
        "reference_catalog": reference_catalog,
        "request_summary": request_envelope.get("request_summary"),
        "provided_aso_count": len(rows),
        "provided_asos": rows,
        "evaluation_targets": evaluation_targets,
        "reference_context_run_dir": reference_context.get("run_dir"),
        "reference_context_coverage": reference_context_coverage,
        "dependency_catalog_sources": dependency_catalog_sources,
        "generated_reference_run_dir": trace_context.get("run_dir") if isinstance(trace_context, dict) else None,
        "generated_reference_sources": trace_context.get("sources") if isinstance(trace_context, dict) else {},
        "context_summary": {
            "gene_symbol": str(eval_goal.get("gene_symbol") or "").strip() or None,
            "gene_id": str(eval_goal.get("gene_id") or "").strip() or None,
            "species": species,
            "transcript_id": transcript_id,
            "isoform_label": iso_label,
            "target_context": target_context_text,
            "primary_identity_binding": identity_binding,
            **evaluation_reference_context(
                runtime_services.get_species_config(primary_reference_species), genomes_by_label.get(iso_label), transcript_id, primary_reference_entry,
                request_envelope.get("transcript_id")
                or next((t.get("transcript_id") for t in evaluation_targets if t.get("transcript_id")), None)
                or (eval_goal.get("transcript_lock") or {}).get("value"),
                patient_reference_fasta if primary_reference_binding.get("patient_reference_applied") else None,
                searched_cdna=bool(cdna_map),
                searched_premrna=any(value is not None for value in genomes_by_label.values()),
            ),
        },
        "mapping_strategy": {
            "searched_spliced_cdna": bool(cdna_map),
            "searched_transcript_premrna_locus": any(value is not None for value in genomes_by_label.values()),
            "reference_searches": {label: {
                "reference_binding": item.get("reference_binding"),
                "mature_cdna_searched": label in cdna_map,
                "premrna_searched": genomes_by_label.get(label) is not None,
                "sequence_resolution_error": item.get("sequence_resolution_error"),
                "genomic_reference_resolution_error": item.get("genomic_reference_resolution_error"),
            } for label, item in mapping_catalog.items()},
            "reference_scope": "Organism, assembly and sequence evidence are per transcript. Context summary and off-target gene screening describe the primary request organism; do not extend those results to other organisms. An unavailable reference has unknown binding, not a negative result.",
            "preferred_transcript_id": transcript_id,
            "transcript_catalog_size": len(mapping_catalog) if isinstance(mapping_catalog, dict) else 0,
        },
        "catalog_notes": catalog_notes,
        "limitations": limitations,
        "splice_related_request": splice_related,
        "provided_aso_scoring": provided_aso_scoring,
    }
    if near_match_skipped_count:
        payload["near_match_scanning"] = {
            "skipped_unmapped_entries": near_match_skipped_count,
            "reason": "large_provided_aso_set",
        }
    if not cdna_map:
        payload["limitations"].append("Transcript cDNA context was unavailable, so mapping-dependent evaluation may be incomplete.")
    from ..oligoai import evaluate_candidates, target_references
    # Preserve the original physical input and existing mapping. OligoAI only
    # admits independently attested supported chemistry and an exact target site.
    try:
        references = target_references(eval_goal, runtime, catalog=mapping_catalog,
                                      cdna=cdna_map, genomes=genomes_by_label)
    except Exception:
        references = []
    oligoai_evaluation = evaluate_candidates(rows, eval_goal, task_results._task_output_dir(run_dir, task_id),
                                          references=references, runtime=runtime)
    if oligoai_evaluation:
        payload["oligoai_evaluation"] = oligoai_evaluation
    return payload
