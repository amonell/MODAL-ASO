"""Interpret design outcomes, candidate counts and filtering history."""

from copy import deepcopy
from typing import Any, Dict, List, Optional, Set

from . import (
    comparisons as set_comparison, jobs as design_jobs, orthologs as ortholog_selection, provided_inputs,
    recommendations as panel_review, stage as stage_control,
)
from aso_agents.species_config import normalize_species


def _reference_preflight_skip_from_goal_context(
    final_payload: Dict[str, Any],
    structured_goal: Dict[str, Any],
) -> Dict[str, Any]:
    for payload in (final_payload, structured_goal):
        if not isinstance(payload, dict):
            continue
        skip_record = payload.get("reference_preflight_skip")
        if not isinstance(skip_record, dict):
            continue
        status = str(skip_record.get("status") or "").strip().lower()
        reason = str(skip_record.get("reason") or "").strip()
        if status == "skipped" or reason:
            return deepcopy(skip_record)
    return {}


def _reference_preflight_skip_summary(skip_record: Dict[str, Any]) -> str:
    if not isinstance(skip_record, dict) or not skip_record:
        return ""
    preflight = skip_record.get("preflight") if isinstance(skip_record.get("preflight"), dict) else {}
    species = [
        str(item).strip()
        for item in preflight.get("requested_species") or []
        if str(item).strip()
    ]
    requirements = [
        str(item).strip()
        for item in preflight.get("missing_requirements") or []
        if str(item).strip()
    ]
    parts = ["Design was skipped because reference preflight was skipped by user request"]
    if species:
        parts.append(f"for {', '.join(species)}")
    if requirements:
        parts.append(f"with unresolved requirement(s): {', '.join(requirements)}")
    return " ".join(parts) + "."


def _classify_design_outcome(
    *,
    child_run_dir: str,
    task_context: Optional[Dict[str, Any]],
    child_status: str,
    generated_artifacts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    child_run_dir = str(child_run_dir or "").strip()
    generated_artifacts = generated_artifacts if isinstance(generated_artifacts, dict) else {}
    context = stage_control._goal_payload_context(child_run_dir) if child_run_dir else {}
    final_payload = context.get("final_payload") if isinstance(context.get("final_payload"), dict) else {}
    structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    task_context = task_context if isinstance(task_context, dict) else {}
    reference_skip = _reference_preflight_skip_from_goal_context(final_payload, structured_goal)

    generated_payload = panel_review._load_generated_set_payload(generated_artifacts.get("generated_aso_set_json"))
    generated_rows = generated_payload.get("rows") if isinstance(generated_payload.get("rows"), list) else []
    eligibility_filters = (
        generated_payload.get("eligibility_filters")
        if isinstance(generated_payload.get("eligibility_filters"), list)
        else []
    )
    cross_species_filter = next(
        (
            item
            for item in eligibility_filters
            if isinstance(item, dict) and str(item.get("name") or "").strip() == "cross_species_exact_match"
        ),
        {},
    )
    if not generated_payload and child_run_dir:
        generated_rows = [panel_review._normalized_generated_candidate_row(row) for row in set_comparison._collect_generated_candidate_rows(child_run_dir)]
    sequences = {
        str(row.get("sequence") or row.get("Sequence") or "").strip().upper()
        for row in generated_rows
        if isinstance(row, dict) and str(row.get("sequence") or row.get("Sequence") or "").strip()
    }
    candidate_count = len(generated_rows)
    unique_sequence_count = len(sequences)
    modalities = ortholog_selection._requested_design_modalities(structured_goal, final_payload, child_run_dir)

    execution_failures: List[Dict[str, str]] = []
    for modality in ("gapmer", "steric"):
        jobs = design_jobs._get_design_jobs(final_payload, modality)
        for job in jobs:
            if not design_jobs._design_job_is_skipped(job):
                continue
            reason_code = design_jobs._design_job_empty_reason_code(job)
            if reason_code not in {
                "constraints_exhausted",
                "user_skipped",
                "not_applicable",
                "verified_no_ortholog",
            }:
                execution_failures.append(
                    {
                        "modality": modality,
                        "job_id": str(job.get("job_id") or ""),
                        "reason_code": reason_code,
                        "reason": design_jobs._design_job_skip_reason(job),
                    }
                )

    required_evidence: List[str] = []
    missing_required_evidence: List[str] = []
    evidence_details: Dict[str, Any] = {}
    markers = stage_control._artifact_markers_for_run(child_run_dir) if child_run_dir else {}
    if reference_skip:
        required_evidence.append("reference_preflight")
        missing_required_evidence.append("reference_preflight")
        preflight = reference_skip.get("preflight") if isinstance(reference_skip.get("preflight"), dict) else {}
        evidence_details["reference_preflight"] = {
            "status": "skipped",
            "reason": str(reference_skip.get("reason") or "").strip(),
            "requested_species": [
                str(item).strip()
                for item in preflight.get("requested_species") or []
                if str(item).strip()
            ],
            "missing_requirements": [
                str(item).strip()
                for item in preflight.get("missing_requirements") or []
                if str(item).strip()
            ],
        }

    if "splice_mod" in modalities:
        try:
            splice_eval_required = bool(child_run_dir and stage_control._resolve_run_splice_eval(child_run_dir))
        except Exception:
            splice_eval_required = False
        try:
            routing_required = bool(child_run_dir and stage_control._resolve_run_splice_router(child_run_dir))
        except Exception:
            routing_required = False
        if splice_eval_required:
            required_evidence.append("splice_eval")
            if not markers.get("has_splice_eval"):
                missing_required_evidence.append("splice_eval")
        if routing_required:
            required_evidence.append("splice_routing")
            route_count = ortholog_selection._route_candidate_count(child_run_dir, final_payload)
            evidence_details["splice_routing_candidate_count"] = route_count
            if not markers.get("has_routing"):
                missing_required_evidence.append("splice_routing")
            elif route_count == 0:
                missing_required_evidence.append("splice_routing_candidates")

    cross_species = ortholog_selection._cross_species_required(task_context, structured_goal)
    species = panel_review._requested_species_from_contexts(task_context, structured_goal)
    # Record observations for optional preferences as well as hard requirements.
    # Filter passing_count is eligibility, not conservation, when required=False.
    from ..report_explainer import _cross_species_report_evidence
    conservation = _cross_species_report_evidence(
        [{"required": cross_species,
          "requested_species": species or cross_species_filter.get("requested_species")}],
        generated_rows,
    )
    if conservation["active"]:
        evidence_details["conservation_observations"] = conservation
    if cross_species:
        required_evidence.append("cross_species_exact_match")
        passes = [ortholog_selection._row_cross_species_pass(row) for row in generated_rows if isinstance(row, dict)]
        checked = [value for value in passes if value is not None]
        checked_count = int(cross_species_filter.get("checked_count") or len(checked))
        passing_count = int(
            cross_species_filter.get("passing_count")
            or sum(1 for value in checked if value is True)
        )
        required_count = int(
            cross_species_filter.get("total_count")
            or candidate_count
        )
        species_status = (
            cross_species_filter.get("species_status")
            if isinstance(cross_species_filter.get("species_status"), dict)
            else {}
        )
        species_errors = (
            cross_species_filter.get("species_errors")
            if isinstance(cross_species_filter.get("species_errors"), dict)
            else {}
        )
        verified_no_ortholog_species = [
            str(item).strip()
            for item in cross_species_filter.get("verified_no_ortholog_species") or []
            if str(item).strip()
        ]
        row_match_species: Set[str] = set()
        for row in generated_rows:
            matches = row.get("cross_species_matches") if isinstance(row, dict) else None
            if isinstance(matches, dict):
                row_match_species.update(str(key).strip() for key in matches if str(key).strip())
        evidenced_species = set(species_status) | set(species_errors) | set(verified_no_ortholog_species) | row_match_species
        missing_species_evidence = [species_key for species_key in species if species_key not in evidenced_species]
        evidence_details["cross_species"] = {
            "requested_species": species,
            "checked_candidate_count": checked_count,
            "passing_candidate_count": passing_count,
            "required_for_candidate_count": required_count,
            "species_status": deepcopy(species_status),
            "species_errors": deepcopy(species_errors),
            "verified_no_ortholog_species": verified_no_ortholog_species,
            "missing_species_evidence": missing_species_evidence,
        }
        filter_status = str(cross_species_filter.get("status") or "").strip().lower()
        if missing_species_evidence or filter_status == "incomplete" or (
            candidate_count > 0
            and not cross_species_filter
            and (len(checked) < candidate_count or any(value is not True for value in checked))
        ):
            missing_required_evidence.append("cross_species_exact_match")

        if candidate_count > 0:
            required_evidence.append("multi_species_off_target_context")
            status_by_species: Dict[str, str] = {}
            mappings: List[Dict[str, Any]] = []
            for result_key in ("gapmer_tiling_results", "tiling_results"):
                result = final_payload.get(result_key)
                if isinstance(result, dict) and isinstance(result.get("off_target_mapping"), dict):
                    mappings.append(result["off_target_mapping"])
                initial = result.get("initial_filtering") if isinstance(result, dict) else None
                if isinstance(initial, dict) and isinstance(initial.get("off_target_mapping"), dict):
                    mappings.append(initial["off_target_mapping"])
            for by_job_key in ("gapmer_tiling_results_by_job", "steric_tiling_results_by_job"):
                by_job = final_payload.get(by_job_key)
                if not isinstance(by_job, dict):
                    continue
                for result in by_job.values():
                    if isinstance(result, dict) and isinstance(result.get("off_target_mapping"), dict):
                        mappings.append(result["off_target_mapping"])
            for mapping in mappings:
                statuses = mapping.get("status_by_species") if isinstance(mapping.get("status_by_species"), dict) else {}
                for species_key, status in statuses.items():
                    status_by_species[str(species_key)] = str(status)
            required_screen_species = list(dict.fromkeys(
                [normalize_species(structured_goal.get("species"))]
                + [normalize_species(key) for key in structured_goal.get("off_target_species") or []]))
            evidence_details["multi_species_off_target_context"] = {
                "requested_species": species,
                "required_screen_species": required_screen_species,
                "status_by_species": status_by_species,
            }
            complete_statuses = {"complete", "not_applicable_no_ortholog"}
            if any(status_by_species.get(species_key) not in complete_statuses for species_key in required_screen_species):
                missing_required_evidence.append("multi_species_off_target_context")

    child_status_norm = str(child_status or "").strip().lower()
    if reference_skip:
        outcome_status = "skipped"
    elif child_status_norm and child_status_norm not in {"run_complete", "completed", "report_ready"}:
        outcome_status = "failed"
    elif execution_failures:
        outcome_status = "failed"
    elif missing_required_evidence:
        outcome_status = "completed_missing_required_evidence"
    elif candidate_count <= 0:
        outcome_status = "completed_no_candidates"
    else:
        outcome_status = "completed_with_candidates"

    no_candidate_reason = ""
    failure_reason = ""
    if reference_skip:
        no_candidate_reason = _reference_preflight_skip_summary(reference_skip)
    elif execution_failures:
        failure_reason = "Design execution did not reach candidate generation: " + "; ".join(
            f"{item['modality']}:{item['reason_code']} ({item['reason']})"
            for item in execution_failures
        )
    elif candidate_count <= 0:
        verified_no_ortholog = [
            str(item)
            for item in cross_species_filter.get("verified_no_ortholog_species") or []
            if str(item).strip()
        ]
        if not verified_no_ortholog:
            preflight = (
                final_payload.get("cross_species_preflight")
                if isinstance(final_payload.get("cross_species_preflight"), dict)
                else {}
            )
            verified_no_ortholog = [
                str(item)
                for item in preflight.get("verified_no_ortholog_species") or []
                if str(item).strip()
            ]
        if verified_no_ortholog:
            no_candidate_reason = (
                "No eligible cross-species ASO target exists because Ensembl homology resolution "
                f"found no ortholog in: {', '.join(verified_no_ortholog)}."
            )
        elif (
            cross_species
            and str(cross_species_filter.get("status") or "").strip().lower() == "complete"
            and int(cross_species_filter.get("total_count") or 0) > 0
            and int(cross_species_filter.get("passing_count") or 0) == 0
        ):
            no_candidate_reason = "No candidate had an exact target-sequence match in every requested species."
        else:
            no_candidate_reason = ortholog_selection._design_no_candidate_reason(final_payload)

    return {
        "outcome_status": outcome_status,
        "candidate_count": candidate_count,
        "unique_sequence_count": unique_sequence_count,
        "modalities_requested": modalities,
        "required_evidence": sorted(set(required_evidence)),
        "missing_required_evidence": sorted(set(missing_required_evidence)),
        "evidence_details": evidence_details,
        "no_candidate_reason": no_candidate_reason,
        "failure_reason": failure_reason,
        "execution_failures": execution_failures,
        "reference_preflight_skip": deepcopy(reference_skip) if reference_skip else {},
        "cross_species_required": cross_species,
        "requested_species": species,
        "artifacts": {
            key: value
            for key, value in generated_artifacts.items()
            if key in {"generated_aso_set_json", "generated_filter_trace_json"} and value
        },
    }


def _match_reference_candidate_rows(
    entry: Dict[str, Any],
    candidate_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    sequence = str(entry.get("sequence") or "").strip().upper()
    reverse_complement = str(entry.get("reverse_complement_sequence") or "").strip().upper()
    if not sequence:
        return []
    matches: List[Dict[str, Any]] = []
    for row in candidate_rows:
        row_sequence = str(row.get("Sequence") or row.get("sequence") or row.get("seq") or "").strip().upper()
        if not row_sequence:
            continue
        if row_sequence == sequence:
            match = dict(row)
            match["match_orientation"] = "input_sequence"
            match["matched_target_sequence"] = row_sequence
            matches.append(match)
        elif reverse_complement and row_sequence == reverse_complement:
            match = dict(row)
            match["match_orientation"] = "reverse_complement"
            match["matched_target_sequence"] = row_sequence
            matches.append(match)
    matches.sort(
        key=lambda row: (
            0 if str(row.get("match_orientation") or "") == "input_sequence" else 1,
            0 if "strategy_routes" in str(row.get("_source_path") or "") else 1,
        )
    )
    return matches


def _sequence_stage_trace(entry: Dict[str, Any], stage_sets: Dict[str, Set[str]], *, stage_sources=None) -> Dict[str, Any]:
    order = ["raw_generated", "initial_filter", "scored", "final_output"]
    variants = provided_inputs._entry_sequence_variants(entry)
    presence: Dict[str, bool] = {}
    matched_variants: Dict[str, Dict[str, str]] = {}
    for stage in order:
        sequence_set = stage_sets.get(stage) or set()
        match = provided_inputs._match_entry_against_sequence_set(entry, sequence_set)
        presence[stage] = (bool(match.get('matched'))
                           if stage_sources is None or stage_sources.get(stage) else None)
        if match.get("matched"):
            matched_variants[stage] = {
                "sequence": str(match.get("matched_sequence") or ""),
                "orientation": str(match.get("match_orientation") or ""),
            }
    expression_set = stage_sets.get("expression_annotation") or set()
    expression_match = provided_inputs._match_entry_against_sequence_set(entry, expression_set)
    presence['expression_annotation'] = (bool(expression_match.get('matched'))
        if stage_sources is None or stage_sources.get('expression_annotation') else None)
    if expression_match.get("matched"):
        matched_variants["expression_annotation"] = {
            "sequence": str(expression_match.get("matched_sequence") or ""),
            "orientation": str(expression_match.get("match_orientation") or ""),
        }
    first_drop = ""
    terminal = 'trace_incomplete'
    if presence["final_output"]:
        terminal = "final_output"
    elif presence["scored"]:
        if presence['final_output'] is False:
            terminal = "not_selected_final_output"
            first_drop = "final_output"
    elif presence["initial_filter"]:
        if presence['scored'] is False:
            terminal = "filtered_during_scoring_or_ranking"
            first_drop = "scored"
    elif presence["raw_generated"]:
        if presence['initial_filter'] is False:
            terminal = "filtered_during_initial_filter"
            first_drop = "initial_filter"
    elif presence['raw_generated'] is False:
        terminal = "not_generated_by_search_space"
        first_drop = "raw_generated"
    stage_results = {
        "normalization": {"status": "pass"},
        "mapping": {"status": "not_applicable"},
        "region_membership": {"status": "pass" if any(presence[stage] is True for stage in order)
                              else "fail" if presence['raw_generated'] is False else 'unknown'},
        "sequence_filters": {
            "status": "pass" if presence["initial_filter"] or presence["scored"] or presence["final_output"] else (
                "fail" if presence['raw_generated'] and presence['initial_filter'] is False
                else 'unknown' if presence['raw_generated'] else "not_run")
        },
        "expression_annotation": {
            "status": (
                "pass"
                if presence["expression_annotation"]
                else "fail"
                if expression_set and presence["initial_filter"]
                else 'unknown' if presence['expression_annotation'] is None else "not_run"
            )
        },
        "splice_eval": {"status": "not_run"},
        "uniqueness_scoring": {
            "status": "pass" if presence["scored"] or presence["final_output"] else (
                "fail" if presence['initial_filter'] and presence['scored'] is False
                else 'unknown' if presence['initial_filter'] else "not_run")
        },
        "routing_eligibility": {
            "status": "pass" if presence["final_output"] else ("not_run" if not presence["scored"]
                      else "fail" if presence['final_output'] is False else 'unknown')
        },
        "ranking": {
            "status": "pass" if presence["final_output"] else ("not_run" if not presence["scored"]
                      else "fail" if presence['final_output'] is False else 'unknown')
        },
    }
    reason_lookup = {
        "final_output": "sequence_present_in_final_output",
        "not_selected_final_output": "sequence_passed_scoring_but_not_final_selection",
        "filtered_during_scoring_or_ranking": "sequence_removed_before_or_during_scoring",
        "filtered_during_initial_filter": "sequence_failed_initial_filters",
        "not_generated_by_search_space": "sequence_not_present_in_generated_search_space",
        'trace_incomplete': 'required_stage_inventory_unavailable',
    }
    return {
        "stage_presence": presence,
        "stage_matches": matched_variants,
        "first_drop_stage": first_drop,
        "terminal_classification": terminal,
        "entered_pipeline": (True if any(presence[stage] is True for stage in order)
                             else False if presence['raw_generated'] is False else None),
        'stage_inventory_availability': {stage: presence.get(stage) is not None for stage in [*order, 'expression_annotation']},
        "first_drop_reason": reason_lookup.get(terminal, terminal),
        "terminal_status": terminal,
        "stage_results": stage_results,
        "sequence_variants": variants,
    }
