"""Validate a request and resolve the selected references and sites."""

from copy import deepcopy
from typing import Any, Dict

from . import (
    checkpoints as checkpoint_store, design_goals as goal_preparation, references as reference_checks,
    runtime as runtime_services, stage as stage_control, state as run_state, tiling as tiling_tools,
)
from .answers import _record_clarification
from .checkpoints import _merge_missing_canonical_goal_fields
from .clarifications import _clarification_qa_history, _normalize_questions_input
from .expression import (
    _offtarget_expression_target_context, _target_context_clarification_question,
    _target_context_validation_issue,
)
from .programs import _design_programs
from .report_tools import _request_exon_identity_clarification
from .route_sites import _seed_explicit_coordinate_splice_resolution
from .runtime import _coerce_bool
from .state import (
    _ensembl_resolution_failure_details, _is_retryable_ensembl_service_error, _state_path_to_obj,
)
from .target_questions import (
    _apply_candidate_count_from_request_text_to_goal, _apply_request_splice_relative_window_programs,
    _merge_design_objective_preseed, _nonstandard_splice_coordinate_clarification_payload,
    _per_site_targeting_clarification_questions, _request_coordinate_preseed_if_available,
)
from .task_graph import _normalize_task_type_value
from .tasks import _apply_clarification_request_to_state
from agents import function_tool
from aso_agents.goal_values import (
    has_splice_objective_signal as _has_splice_objective_signal,
    normalize_isoform_transcript_confirmation_items as _normalize_isoform_transcript_confirmation_items,
)
from aso_agents.species_config import normalize_species
from aso_agents.transcript_chooser_agent import EnsemblServiceError


@function_tool
def tool_validate_goal_schema(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic goal tool: validate structured goal schema and required fields."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_validate_goal_schema",
        stage_name="intake",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="intake",
        invalidation_default_summary="Goal schema validation rerun requested; downstream outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    context = tiling_tools._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    request_envelope = context["request_envelope"]
    design_tasks = [
        task for task in request_envelope.get("tasks") or []
        if isinstance(task, dict)
        and _normalize_task_type_value(task.get("task_type")) == "design_new_asos"
    ]
    if len(design_tasks) == 1:
        task_context = design_tasks[0].get("context")
        task_goal = (
            task_context.get("structured_goal")
            if isinstance(task_context, dict)
            and isinstance(task_context.get("structured_goal"), dict)
            else {}
        )
        if task_goal:
            # The save path already fills omissions from this task-local goal.
            # Reconcile the in-memory object too, before checking required
            # fields, so validation cannot reject a field it then persists.
            merged_goal = _merge_missing_canonical_goal_fields(
                structured_goal, task_goal,
            )
            if merged_goal != structured_goal:
                structured_goal.clear()
                structured_goal.update(merged_goal)
                final_payload["structured_goal"] = structured_goal
                checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    if not structured_goal:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_validate_goal_schema",
            stage_name="intake",
            phase="tool_validate_goal_failed",
            error_kind="tool_validate_goal_failed",
            error_message="structured_goal_missing",
            fatal=True,
            details={"run_dir": run_dir},
        )
    if goal_preparation._restore_design_objective_preseed_to_payload(
        structured_goal,
        final_payload,
        state.get("design_objective_preseed"),
    ):
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    request_coordinate_preseed = _request_coordinate_preseed_if_available(state, structured_goal)
    if request_coordinate_preseed:
        state["design_objective_preseed"] = _merge_design_objective_preseed(
            state.get("design_objective_preseed"),
            request_coordinate_preseed,
        )
        state["request_extracted_design_objective_preseed"] = deepcopy(request_coordinate_preseed)
        if goal_preparation._restore_design_objective_preseed_to_payload(
            structured_goal,
            final_payload,
            state.get("design_objective_preseed"),
        ):
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        run_state._save_state(state_path, state, snapshot_reason="request_coordinate_preseed_applied")
    coordinate_clarification = _nonstandard_splice_coordinate_clarification_payload(state, structured_goal)
    if coordinate_clarification:
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        pending_coordinate_questions = _normalize_questions_input(coordinate_clarification.get("questions"))
        clarification = state.get("clarification")
        if not isinstance(clarification, dict):
            clarification = {"isoform_scope_confirmed": False}
            state["clarification"] = clarification
        clarification["kind"] = str(coordinate_clarification.get("clarification_kind") or "goal_intake").strip().lower() or "goal_intake"
        clarification["reason"] = str(coordinate_clarification.get("reason") or "").strip()
        clarification["restart_stage"] = str(coordinate_clarification.get("restart_stage") or "intake").strip().lower() or "intake"
        clarification["context"] = str(coordinate_clarification.get("context") or "").strip()
        clarification["why_this_matters"] = str(coordinate_clarification.get("why_this_matters") or "").strip()
        clarification["recommendation"] = str(coordinate_clarification.get("recommendation") or "").strip()
        clarification["requested_at"] = run_state._timestamp()
        clarification["questions_count"] = len(pending_coordinate_questions)
        state["pending_questions"] = pending_coordinate_questions
        state["pending_clarification_restart_stage"] = clarification["restart_stage"]
        state["pending_clarification_issue_summary"] = clarification["reason"]
        run_state._save_state(state_path, state, snapshot_reason="nonstandard_splice_coordinate_clarification_pending")
        return _record_clarification(
            from_execution=True,
            state_path=state_path,
            questions=pending_coordinate_questions,
            reason=str(coordinate_clarification.get("reason") or "").strip(),
            clarification_kind=str(coordinate_clarification.get("clarification_kind") or "goal_intake").strip(),
            restart_stage=str(coordinate_clarification.get("restart_stage") or "intake").strip(),
            context=str(coordinate_clarification.get("context") or "").strip(),
            why_this_matters=str(coordinate_clarification.get("why_this_matters") or "").strip(),
            recommendation=str(coordinate_clarification.get("recommendation") or "").strip(),
        )

    if _apply_candidate_count_from_request_text_to_goal(state, structured_goal, final_payload):
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        run_state._save_state(state_path, state, snapshot_reason="request_candidate_count_normalized")

    per_site_questions = _per_site_targeting_clarification_questions(state, structured_goal)
    if per_site_questions:
        context_issue_for_per_site = _target_context_validation_issue(structured_goal)
        pending_questions = list(per_site_questions)
        if context_issue_for_per_site:
            validation = {
                "ok": False,
                "missing_fields": ["target_context"],
                "issues": [context_issue_for_per_site],
                "validated_at": run_state._timestamp(),
            }
            final_payload["goal_schema_validation"] = validation
            structured_goal["goal_schema_validation"] = validation
            pending_questions = _normalize_questions_input(
                [_target_context_clarification_question(structured_goal)] + pending_questions
            )
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        clarification = state.get("clarification")
        if not isinstance(clarification, dict):
            clarification = {"isoform_scope_confirmed": False}
            state["clarification"] = clarification
        clarification["kind"] = "goal_intake"
        clarification["reason"] = (
            "target_context_missing_and_per_site_targeting_scope_ambiguous"
            if context_issue_for_per_site
            else "per_site_targeting_scope_ambiguous"
        )
        clarification["restart_stage"] = "intake"
        if context_issue_for_per_site:
            clarification["context"] = (
                "The request is missing a user-supplied biological target context and also asks for a per-site "
                "candidate count without fully defining the distinct target sites and windows."
            )
            clarification["why_this_matters"] = (
                "Target context controls expression-aware off-target interpretation, and site definitions control "
                "which biological splice routes are tiled and ranked."
            )
            clarification["recommendation"] = (
                "Provide the biological context plus the site classes and windows before launching the design pipeline."
            )
        else:
            clarification["context"] = (
                "The request asks for a per-site candidate count, but the distinct target sites and windows "
                "are not defined tightly enough for route-specific ASO design."
            )
            clarification["why_this_matters"] = (
                "Different site definitions can produce different biological routes; guessing can miss targetable "
                "motifs or rank broad, weak, or irrelevant regions."
            )
            clarification["recommendation"] = "Define the site classes and windows before launching the design pipeline."
        clarification["requested_at"] = run_state._timestamp()
        clarification["questions_count"] = len(pending_questions)
        state["pending_questions"] = list(pending_questions)
        state["pending_clarification_restart_stage"] = "intake"
        state["pending_clarification_issue_summary"] = clarification["reason"]
        state["status"] = "needs_user_input"
        state["phase"] = "awaiting_clarification"
        state["last_error"] = None
        run_state._mark_last_tool(state, "tool_validate_goal_schema", "ok")
        run_state._event(state, "awaiting_clarification", "Clarification requested (target context and/or per-site targeting scope).")
        run_state._save_state(state_path, state, snapshot_reason="per_site_targeting_clarification_pending")
        return {
            "status": "ok",
            "state_path": str(_state_path_to_obj(state_path)),
            "run_dir": run_dir,
            "needs_user_input": True,
            "questions": list(pending_questions),
            "reason": clarification["reason"],
            "clarification_kind": "goal_intake",
            "context": clarification["context"],
            "why_this_matters": clarification["why_this_matters"],
            "recommendation": clarification["recommendation"],
        }

    applied_splice_relative_windows = _apply_request_splice_relative_window_programs(state, structured_goal, final_payload)
    if applied_splice_relative_windows:
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        run_state._save_state(state_path, state, snapshot_reason="per_site_window_program_preseed_applied")

    target_context = _offtarget_expression_target_context(structured_goal)
    if target_context and not str(structured_goal.get("target_context") or "").strip():
        structured_goal["target_context"] = target_context
        final_payload["target_context"] = target_context
    if target_context:
        expression_settings = structured_goal.get("off_target_expression")
        if not isinstance(expression_settings, dict):
            expression_settings = {}
        expression_settings.setdefault("target_context", target_context)
        structured_goal["off_target_expression"] = expression_settings
        final_payload["off_target_expression"] = deepcopy(expression_settings)
    context_issue = _target_context_validation_issue(structured_goal)
    if context_issue:
        validation = {
            "ok": False,
            "missing_fields": ["target_context"],
            "issues": [context_issue],
            "validated_at": run_state._timestamp(),
        }
        final_payload["goal_schema_validation"] = validation
        structured_goal["goal_schema_validation"] = validation
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        question = _target_context_clarification_question(structured_goal)
        clarification = state.get("clarification")
        if not isinstance(clarification, dict):
            clarification = {"isoform_scope_confirmed": False}
            state["clarification"] = clarification
        clarification["kind"] = "goal_intake"
        clarification["reason"] = context_issue
        clarification["restart_stage"] = "intake"
        clarification["context"] = (
            "The design pipeline requires a user-supplied biological target context before it can select "
            "expression data or interpret off-target expression risk."
        )
        clarification["why_this_matters"] = (
            "Off-target expression annotation and target-context interpretation depend on the tissue, "
            "cell type, disease, model system, or an explicitly requested broad baseline context."
        )
        clarification["recommendation"] = (
            "Provide a tissue and/or cell type, plus disease/model/experimental system if relevant, or explicitly state a broad baseline context."
        )
        clarification["suggested_answers"] = [
            "human dermal fibroblasts in progeria",
            "human hepatocytes in liver",
            "mouse motor neurons in SMA model",
        ]
        clarification["requested_at"] = run_state._timestamp()
        clarification["questions_count"] = 1
        state["pending_questions"] = [question]
        state["pending_clarification_restart_stage"] = "intake"
        state["pending_clarification_issue_summary"] = context_issue
        state["status"] = "needs_user_input"
        state["phase"] = "awaiting_clarification"
        state["last_error"] = None
        run_state._mark_last_tool(state, "tool_validate_goal_schema", "ok")
        run_state._event(state, "awaiting_clarification", "Clarification requested (target_context).")
        run_state._save_state(state_path, state, snapshot_reason="target_context_clarification_pending")
        return {
            "status": "ok",
            "state_path": str(_state_path_to_obj(state_path)),
            "run_dir": run_dir,
            "needs_user_input": True,
            "questions": [question],
            "reason": context_issue,
            "clarification_kind": "goal_intake",
            "context": clarification["context"],
            "why_this_matters": clarification["why_this_matters"],
            "recommendation": clarification["recommendation"],
            "suggested_answers": clarification["suggested_answers"],
        }

    required_fields = ["intent", "species"]
    missing_fields = [field for field in required_fields if not str(structured_goal.get(field) or "").strip()]
    patient_variant = (
        structured_goal.get("patient_variant")
        if isinstance(structured_goal.get("patient_variant"), dict)
        else {}
    )
    source_resolvable_variant = bool(
        str(patient_variant.get("notation") or "").strip()
        and str(patient_variant.get("kind") or "").strip()
    )
    if not (
        str(structured_goal.get("gene_symbol") or "").strip()
        or str(structured_goal.get("gene_id") or "").strip()
        or source_resolvable_variant
    ):
        missing_fields.append("gene_symbol_or_gene_id")
    gapmer_only = (
        not _design_programs(structured_goal, "steric")
        and str(structured_goal.get("intent") or "").strip().lower() == "knockdown"
        and _coerce_bool(structured_goal.get("run_splice_router")) is False
        and _coerce_bool(structured_goal.get("run_splice_eval")) is False
    )
    if gapmer_only and not _design_programs(structured_goal, "gapmer"):
        missing_fields.append("executable_gapmer_design_program")
    validation = {
        "ok": len(missing_fields) == 0,
        "missing_fields": missing_fields,
        "validated_at": run_state._timestamp(),
    }
    final_payload["goal_schema_validation"] = validation
    structured_goal["goal_schema_validation"] = validation
    run_dir, payload, structured_goal, final_payload, _renamed, state_path = checkpoint_store._maybe_rename_run_dir_with_gene(
        state=state,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
        reason="goal_schema_validation",
        state_path=state_path,
    )
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    if missing_fields:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_validate_goal_schema",
            stage_name="intake",
            phase="tool_validate_goal_failed",
            error_kind="tool_validate_goal_failed",
            error_message="structured_goal_missing_required_fields",
            fatal=True,
            details={"run_dir": run_dir, "missing_fields": missing_fields},
        )
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_validate_goal_schema",
        status="goal_schema_ready",
        phase="goal_schema_ready",
        message="Structured goal schema validated.",
        snapshot_reason="tool_validate_goal_complete",
        extra={"validation": validation},
    )


@function_tool
def tool_resolve_isoforms_and_sites(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic goal tool: resolve transcript/isoform context and splice-site planning metadata."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_resolve_isoforms_and_sites",
        stage_name="resolution",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="resolution",
        invalidation_default_summary="Resolution rerun requested; downstream outputs invalidated.",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    context = tiling_tools._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    if not structured_goal:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_resolve_isoforms_and_sites",
            stage_name="resolution",
            phase="tool_resolve_isoforms_failed",
            error_kind="tool_resolve_isoforms_failed",
            error_message="structured_goal_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )
    from ..reference_setup import inspect_resolution_references
    from ..runtime_warnings import emit_warning
    previous_reference_setup = state.get("reference_setup") or {}
    reference_setup = {}
    for species_key in reference_checks._preflight_species_keys(structured_goal):
        check = inspect_resolution_references(species_key)
        reference_setup[species_key] = check
        if check["message"] and previous_reference_setup.get(species_key) != check:
            emit_warning(check["message"])
            run_state._event(state, "reference_setup", check["message"], level="warning")
    if reference_setup != previous_reference_setup:
        state["reference_setup"] = reference_setup
        run_state._save_state(state_path, state, snapshot_reason="reference_setup_checked")
    if goal_preparation._restore_design_objective_preseed_to_payload(
        structured_goal,
        final_payload,
        state.get("design_objective_preseed"),
    ):
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    normalized_isoform_objectives = goal_preparation._normalized_design_objective_preseed(structured_goal).get("splice_isoform_objectives")
    if isinstance(normalized_isoform_objectives, list) and normalized_isoform_objectives:
        if structured_goal.get("splice_isoform_objectives") != normalized_isoform_objectives:
            structured_goal["splice_isoform_objectives"] = deepcopy(normalized_isoform_objectives)
            final_payload["splice_isoform_objectives"] = deepcopy(normalized_isoform_objectives)
            final_payload["structured_goal"] = structured_goal
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    runtime = runtime_services._goal_runtime_module()
    apply_explicit_transcript_lock = getattr(runtime, "_apply_explicit_transcript_lock_from_request_text", None)
    if callable(apply_explicit_transcript_lock):
        try:
            changed = apply_explicit_transcript_lock(
                structured_goal,
                str(state.get("request") or payload.get("request") or ""),
                final_payload,
            )
        except Exception:
            changed = False
        if changed:
            final_payload["structured_goal"] = structured_goal
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    verified_user_evidence = [str(state.get("request") or payload.get("request") or "")]
    for answer in _clarification_qa_history(state):
        if answer.get("answer_source") == "external_user":
            verified_user_evidence.append(str(answer.get("answer") or ""))
    from ..intron_window_requirements import bind_missing_intron_windows
    overlap_from_request = getattr(runtime, "_infer_aso_overlap_requirement_from_request_text", None)
    window_evidence = "\n".join(verified_user_evidence)
    window_resolution = bind_missing_intron_windows(
        structured_goal, window_evidence,
        overlap_from_request(window_evidence) if callable(overlap_from_request) else None,
    )
    if window_resolution.get("changed"):
        final_payload["structured_goal"] = structured_goal
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    elif window_resolution.get("status") == "needs_clarification":
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        clarification_request = {
            "kind": "goal_intake", "restart_stage": "intake",
            "questions": window_resolution["questions"],
            "reason": window_resolution["reason"],
            "context": "The intron event and the ASO binding windows are separate requirements.",
            "why_this_matters": "A default search window could select ASOs outside the region you requested.",
        }
        state["pending_questions"] = list(clarification_request["questions"])
        state["status"] = "needs_user_input"
        state["phase"] = "awaiting_clarification"
        state["last_error"] = None
        _apply_clarification_request_to_state(state, clarification_request)
        run_state._mark_last_tool(state, "tool_resolve_isoforms_and_sites", "ok")
        run_state._event(state, "awaiting_clarification", "Clarification requested (intron binding windows).")
        run_state._save_state(state_path, state, snapshot_reason="intron_window_clarification_pending")
        return {"status": "ok", "state_path": str(_state_path_to_obj(state_path)),
                "run_dir": run_dir, "needs_user_input": True,
                "clarification_kind": clarification_request["kind"],
                **{key: clarification_request[key] for key in
                   ("questions", "reason", "context", "why_this_matters")}}
    normalize_target_region = getattr(runtime, "_normalize_target_region", None)
    if callable(normalize_target_region):
        normalized_region = normalize_target_region(structured_goal.get("target_region"))
        if normalized_region:
            structured_goal["target_region"] = normalized_region
            final_payload["target_region"] = normalized_region
    seed_default_isoform_objectives = getattr(runtime, "_seed_default_isoform_objectives", None)
    if callable(seed_default_isoform_objectives):
        try:
            seed_default_isoform_objectives(structured_goal)
        except Exception:
            pass
        isoform_scope_source = str(structured_goal.get("isoform_scope_source") or "").strip()
        if isoform_scope_source:
            final_payload["isoform_scope_source"] = isoform_scope_source
        seeded_objectives = structured_goal.get("splice_isoform_objectives")
        if isinstance(seeded_objectives, list) and seeded_objectives:
            final_payload["splice_isoform_objectives"] = deepcopy(seeded_objectives)
    enforce_motif_target_level = getattr(runtime, "_enforce_motif_target_level_requirement", None)
    if callable(enforce_motif_target_level):
        try:
            enforce_motif_target_level(structured_goal, final_payload)
        except Exception:
            pass
    enforce_overlap_requirement = getattr(runtime, "_enforce_region_constraint_overlap_requirement", None)
    if callable(enforce_overlap_requirement):
        try:
            enforce_overlap_requirement(
                structured_goal,
                final_payload,
                request_text=str(state.get("request") or payload.get("request") or ""),
            )
        except Exception:
            pass

    resolve_patient_variant = getattr(runtime, "_resolve_patient_variant_context", None)
    if isinstance(structured_goal.get("patient_variant"), dict) and callable(resolve_patient_variant):
        try:
            variant_resolution = resolve_patient_variant(structured_goal, final_payload)
        except Exception as exc:
            permanent_ensembl_error = bool(
                isinstance(exc, EnsemblServiceError)
                and not _is_retryable_ensembl_service_error(exc)
            )
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_resolve_isoforms_and_sites",
                stage_name="resolution",
                phase="tool_resolve_isoforms_failed",
                error_kind="tool_resolve_isoforms_failed",
                error_message=f"patient_variant_resolution_failed: {exc}",
                details=_ensembl_resolution_failure_details(exc, run_dir),
                fatal=permanent_ensembl_error,
            )
        variant_status = str((variant_resolution or {}).get("status") or "").strip().lower()
        if variant_status and variant_status != "resolved":
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            return _record_clarification(
                from_execution=True,
                state_path=state_path,
                questions=[
                    "The supplied patient or target-sequence variant could not be mapped unambiguously. "
                    "Please confirm its exact HGVS notation or genomic assembly, chromosome, position, reference allele, and mutant allele."
                ],
                reason=str((variant_resolution or {}).get("reason") or "patient_variant_resolution_incomplete"),
                clarification_kind="goal_intake",
                # Rebuild the typed identity from the answer before resolving it.
                # Resolution alone reloads the same unresolved intake fields.
                restart_stage="intake",
                context="Variant identity must resolve to one gene and an exact reference/mutant sequence before variant-aware sequence construction.",
                why_this_matters=(
                    "An unresolved or conflicting variant could create the wrong sequence context, place candidates at the wrong locus, or reverse target and non-target alleles when selectivity is requested."
                ),
                recommendation="Confirm the source notation or coordinate tuple; the pipeline will then revalidate it against Ensembl VEP.",
            )
        if variant_status == "resolved":
            final_payload["patient_variant_resolution"] = deepcopy(variant_resolution)
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    resolve_gene_id = getattr(runtime, "_resolve_gene_id", None)
    if callable(resolve_gene_id):
        try:
            resolved_gene_id = resolve_gene_id(structured_goal, final_payload, allow_interactive=False)
        except Exception as exc:
            permanent_ensembl_error = bool(
                isinstance(exc, EnsemblServiceError)
                and not _is_retryable_ensembl_service_error(exc)
            )
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_resolve_isoforms_and_sites",
                stage_name="resolution",
                phase="tool_resolve_isoforms_failed",
                error_kind="tool_resolve_isoforms_failed",
                error_message=f"gene_resolution_failed: {exc}",
                details=_ensembl_resolution_failure_details(exc, run_dir),
                fatal=permanent_ensembl_error,
            )
        if not str(resolved_gene_id or "").strip():
            requested_gene = str(structured_goal.get("gene_symbol") or "the requested gene").strip()
            requested_species = normalize_species(structured_goal.get("species") or "human")
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            return _record_clarification(
                from_execution=True,
                state_path=state_path,
                questions=[
                    f"I could not resolve {requested_gene!r} as a {requested_species} Ensembl gene. "
                    "Which exact gene symbol or Ensembl gene ID should I use?"
                ],
                reason="The design pipeline cannot safely select transcripts or target regions without an exact gene.",
                clarification_kind="goal_intake",
                restart_stage="intake",
                context=f"Unresolved gene identifier: {requested_gene!r} ({requested_species}).",
                why_this_matters=(
                    "Continuing would risk designing against the wrong gene or producing empty target regions."
                ),
                recommendation="Provide the exact official gene symbol or an Ensembl gene ID.",
            )

    reconcile_mane = getattr(runtime, "_reconcile_inferred_mane_reference", None)
    if callable(reconcile_mane):
        try:
            reference_changed = reconcile_mane(
                structured_goal,
                final_payload,
                "\n".join(verified_user_evidence),
            )
        except Exception as exc:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_resolve_isoforms_and_sites",
                stage_name="resolution",
                phase="tool_resolve_isoforms_failed",
                error_kind="tool_resolve_isoforms_failed",
                error_message=f"reference_policy_resolution_failed: {exc}",
                details={"run_dir": run_dir},
            )
        if reference_changed:
            note = (final_payload.get("isoform_resolution_notes") or {}).get("mane_reference_attested") or {}
            selected = str(note.get("selected_transcript_id") or "")
            discarded = {
                str(item).casefold()
                for item in note.get("discarded_model_accessions") or []
                if str(item).strip()
            }
            if selected and discarded:
                def _sync_mane_reference(value: Any) -> Any:
                    if isinstance(value, dict):
                        return {key: _sync_mane_reference(item) for key, item in value.items()}
                    if isinstance(value, list):
                        return [_sync_mane_reference(item) for item in value]
                    return selected if isinstance(value, str) and value.casefold() in discarded else value

                if isinstance(payload.get("request_envelope"), dict):
                    payload["request_envelope"] = _sync_mane_reference(payload["request_envelope"])
                for key in ("request_envelope", "canonical_request_envelope", "task_contexts", "task_graph", "task_validation"):
                    if key in state:
                        state[key] = _sync_mane_reference(state[key])
                run_state._save_state(state_path, state, snapshot_reason="mane_reference_reconciled")
            final_payload["structured_goal"] = structured_goal
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    from ..translation_start_contract import canonicalize_translation_start_program_windows
    if canonicalize_translation_start_program_windows(
        structured_goal, user_evidence_text="\n".join(verified_user_evidence),
    ):
        # A single-task envelope duplicates the parsed goal outside the goal
        # payload. Keep that copy aligned before region assembly reads it.
        def _sync_single_task_envelope(envelope: Any) -> None:
            if not isinstance(envelope, dict):
                return
            tasks = envelope.get("tasks")
            if not isinstance(tasks, list) or len(tasks) != 1 or not isinstance(tasks[0], dict):
                return
            context = tasks[0].get("context")
            if isinstance(context, dict):
                context["structured_goal"] = deepcopy(structured_goal)
                if context.get("transcript_id") and structured_goal.get("transcript_id"):
                    context["transcript_id"] = structured_goal["transcript_id"]

        for envelope in (payload.get("request_envelope"), state.get("request_envelope"),
                         state.get("canonical_request_envelope"), state.get("task_graph")):
            _sync_single_task_envelope(envelope)
        task_contexts = state.get("task_contexts")
        if isinstance(task_contexts, dict) and len(task_contexts) == 1:
            context = next(iter(task_contexts.values()))
            if isinstance(context, dict):
                context["structured_goal"] = deepcopy(structured_goal)
                if context.get("transcript_id") and structured_goal.get("transcript_id"):
                    context["transcript_id"] = structured_goal["transcript_id"]
        final_payload["structured_goal"] = structured_goal
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        run_state._save_state(state_path, state, snapshot_reason="translation_start_region_reconciled")

    prepare_snapgene = getattr(runtime, "_prepare_snapgene_objectives", None)
    if callable(prepare_snapgene):
        try:
            supplied_reference_result = prepare_snapgene(
                structured_goal,
                final_payload,
                run_dir,
                user_request="\n".join(verified_user_evidence),
            )
        except Exception as exc:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_resolve_isoforms_and_sites",
                stage_name="resolution",
                phase="tool_resolve_isoforms_failed",
                error_kind="tool_resolve_isoforms_failed",
                error_message=f"snapgene_preparation_failed: {exc}",
                details=_ensembl_resolution_failure_details(exc, run_dir),
            )

        reference_question = (supplied_reference_result or {}).get("clarification_request")
        if reference_question:
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            _apply_clarification_request_to_state(state, reference_question)
            state.update(pending_questions=reference_question["questions"],
                         status="needs_user_input", phase="awaiting_clarification")
            run_state._mark_last_tool(state, "tool_resolve_isoforms_and_sites", "ok")
            run_state._save_state(state_path, state, snapshot_reason="supplied_reference_background_requested")
            return {"status": "needs_user_input", "needs_user_input": True,
                    "state_path": state_path, "run_dir": run_dir,
                    "questions": reference_question["questions"],
                    "clarification_kind": reference_question["kind"],
                    "clarification_request": reference_question}

    explicit_coordinate_resolution = _seed_explicit_coordinate_splice_resolution(
        structured_goal,
        final_payload,
        runtime,
    )
    if explicit_coordinate_resolution:
        for key, value in explicit_coordinate_resolution.items():
            structured_goal[key] = value
            final_payload[key] = deepcopy(value)
        structured_goal["isoform_resolution_locked"] = True
        final_payload["isoform_resolution_locked"] = True
        run_dir, payload, structured_goal, final_payload, _renamed, state_path = checkpoint_store._maybe_rename_run_dir_with_gene(
            state=state,
            payload=payload,
            structured_goal=structured_goal,
            final_payload=final_payload,
            reason="resolution",
            state_path=state_path,
        )
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._promote_atomic_status(
            state_path=state_path,
            tool_name="tool_resolve_isoforms_and_sites",
            status="resolution_ready",
            phase="resolution_ready",
            message="Explicit coordinate splice target resolved without requiring transcript scope.",
            snapshot_reason="tool_resolve_explicit_coordinate_splice_target_complete",
            extra={
                "splice_site_count": len(structured_goal.get("splice_site_plan") or []),
                "requires_transcript_scope": False,
            },
        )

    from ..transcript_rules import resolve_transcript_rule
    try:
        rule_resolution = resolve_transcript_rule(
            runtime, structured_goal, final_payload, "\n".join(verified_user_evidence))
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state, state_path=state_path, tool_name="tool_resolve_isoforms_and_sites",
            stage_name="resolution", phase="tool_resolve_isoforms_failed",
            error_kind="tool_resolve_isoforms_failed",
            error_message=f"transcript_rule_resolution_failed: {exc}",
            details=_ensembl_resolution_failure_details(exc, run_dir))
    if rule_resolution["status"] == "needs_clarification":
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return _record_clarification(
            from_execution=True,
            state_path=state_path, questions=rule_resolution["questions"],
            reason="The transcript selection rule needs a unique annotated reference.",
            clarification_kind="goal_intake", restart_stage="intake")
    if rule_resolution["status"] == "resolved":
        for envelope in (payload.get("request_envelope"), state.get("request_envelope"),
                         state.get("canonical_request_envelope"), state.get("task_graph")):
            tasks = envelope.get("tasks") if isinstance(envelope, dict) else None
            if isinstance(tasks, list) and len(tasks) == 1 and isinstance(tasks[0], dict):
                context = tasks[0].get("context")
                if isinstance(context, dict):
                    context["structured_goal"] = deepcopy(structured_goal)
                    context["transcript_id"] = structured_goal["transcript_id"]
        contexts = state.get("task_contexts")
        if isinstance(contexts, dict) and len(contexts) == 1:
            context = next(iter(contexts.values()))
            if isinstance(context, dict):
                context["structured_goal"] = deepcopy(structured_goal)
                context["transcript_id"] = structured_goal["transcript_id"]
        final_payload["structured_goal"] = structured_goal
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        run_state._save_state(state_path, state, snapshot_reason="transcript_rule_resolved")

    resolve_isoforms = getattr(runtime, "_resolve_isoform_transcripts", None)
    if not callable(resolve_isoforms):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_resolve_isoforms_and_sites",
            stage_name="resolution",
            phase="tool_resolve_isoforms_failed",
            error_kind="tool_resolve_isoforms_failed",
            error_message="runtime_resolve_isoforms_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )
    try:
        resolution = resolve_isoforms(
            structured_goal,
            final_payload,
            allow_interactive=False,
            user_request=str(state.get("request") or ""),
            user_evidence_text="\n".join(verified_user_evidence),
        )
    except Exception as exc:
        from ..exon_identity_clarification import ExonIdentityClarification
        if isinstance(exc, ExonIdentityClarification):
            return _request_exon_identity_clarification(state_path, run_dir, payload, structured_goal, final_payload, exc)
        from ..design_event_consistency import ExonConversionConflict
        if isinstance(exc, ExonConversionConflict):
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            return _record_clarification(
                from_execution=True,
                state_path=state_path,
                questions=[exc.question()],
                reason=exc.reason,
                clarification_kind="goal_intake",
                restart_stage="intake",
                context="The resolved transcript structures do not support one consistent interpretation of the requested exon event.",
                why_this_matters="The physical exon determines which junctions are tiled and scored.",
                recommendation="Specify the intended exon interval or correct the reference/event definition.",
            )
        from ..annotation_catalog import AnnotationCatalogError
        if isinstance(exc, AnnotationCatalogError):
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            return _record_clarification(
                from_execution=True,
                state_path=state_path,
                questions=[f"{exc} Which corrected file or transcript reference should I use?"],
                reason=str(exc), clarification_kind="goal_intake", restart_stage="intake",
                context="The requested transcript and its supplied annotation must describe the same record.",
                why_this_matters="A different reference can change the interpretation of the request.",
                recommendation="Check the supplied catalog and the version of each transcript ID.",
            )
        if "isoform_resolution_failed" in str(exc):
            gene = str(structured_goal.get("gene_symbol") or structured_goal.get("gene_id") or "the target gene").strip()
            exon_label = structured_goal.get("exon_label")
            if exon_label in (None, "", [], {}):
                objectives = structured_goal.get("splice_isoform_objectives")
                if isinstance(objectives, list):
                    for objective in objectives:
                        if isinstance(objective, dict) and objective.get("exon_label") not in (None, "", [], {}):
                            exon_label = objective.get("exon_label")
                            break
            exon_text = f" exon {exon_label}" if isinstance(exon_label, int) else f" {exon_label}" if str(exon_label or "").strip() else ""
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            questions = [
                (
                    f"Which transcript or isoform IDs should define the {gene}{exon_text} splice objective? "
                    "Provide Ensembl transcript IDs and the intended direction, for example which isoform/transcript should decrease "
                    "and which should increase."
                )
            ]
            clarification_request = {
                "kind": "isoform_transcript_scope",
                "reason": "Transcript/isoform scope is required before splice-site mapping can safely continue.",
                "restart_stage": "resolution",
                "questions": questions,
                "context": (
                    "The current splice objective does not identify resolvable transcript or isoform labels, "
                    "so the pipeline cannot map exon numbering and splice junctions safely."
                ),
                "why_this_matters": "Transcript choice changes exon numbering, junction coordinates, route justification, and ASO ranking.",
                "recommendation": "Provide the relevant Ensembl transcript IDs, or attach/provide a SnapGene reference for the isoform.",
            }
            state["pending_questions"] = list(questions)
            state["status"] = "needs_user_input"
            state["phase"] = "awaiting_clarification"
            state["last_error"] = None
            _apply_clarification_request_to_state(state, clarification_request)
            run_state._mark_last_tool(state, "tool_resolve_isoforms_and_sites", "ok")
            run_state._event(state, "awaiting_clarification", "Clarification requested (isoform transcript scope).")
            run_state._save_state(state_path, state, snapshot_reason="isoform_transcript_scope_clarification_pending")
            return {
                "status": "ok",
                "state_path": str(_state_path_to_obj(state_path)),
                "run_dir": run_dir,
                "needs_user_input": True,
                "questions": list(questions),
                "reason": clarification_request["reason"],
                "clarification_kind": clarification_request["kind"],
                "context": clarification_request["context"],
                "why_this_matters": clarification_request["why_this_matters"],
                "recommendation": clarification_request["recommendation"],
            }
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_resolve_isoforms_and_sites",
            stage_name="resolution",
            phase="tool_resolve_isoforms_failed",
            error_kind="tool_resolve_isoforms_failed",
            error_message=f"isoform_resolution_failed: {exc}",
            details=_ensembl_resolution_failure_details(exc, run_dir),
        )

    if resolution is None:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_resolve_isoforms_and_sites",
            stage_name="resolution",
            phase="tool_resolve_isoforms_failed",
            error_kind="tool_resolve_isoforms_failed",
            error_message="isoform_resolution_unavailable",
            details={"run_dir": run_dir},
        )
    if isinstance(resolution, dict):
        for key, value in resolution.items():
            structured_goal[key] = value
            final_payload[key] = value
    reconciliation = (final_payload.get("isoform_resolution_notes") or {}).get(
        "inferred_reference_reconciled"
    )
    if isinstance(reconciliation, dict):
        discarded = str(reconciliation.get("discarded_model_accession") or "").casefold()
        selected = str(reconciliation.get("selected_transcript_id") or "")
        if discarded and selected:
            def _replace_stale_reference(value: Any) -> Any:
                if isinstance(value, dict):
                    return {key: _replace_stale_reference(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [_replace_stale_reference(item) for item in value]
                return selected if isinstance(value, str) and value.casefold() == discarded else value

            # The task envelope has its own context fields outside structured_goal.
            # Keep those fields aligned with the verified reference before the
            # payload is saved and downstream tasks read them.
            if isinstance(payload.get("request_envelope"), dict):
                payload["request_envelope"] = _replace_stale_reference(payload["request_envelope"])

    pending_transcript_confirmations = _normalize_isoform_transcript_confirmation_items(
        structured_goal.get("pending_isoform_transcript_confirmations")
        or final_payload.get("pending_isoform_transcript_confirmations")
    )
    if pending_transcript_confirmations:
        structured_goal.pop("isoform_resolution_locked", None)
        final_payload.pop("isoform_resolution_locked", None)
        run_dir, payload, structured_goal, final_payload, _renamed, state_path = checkpoint_store._maybe_rename_run_dir_with_gene(
            state=state,
            payload=payload,
            structured_goal=structured_goal,
            final_payload=final_payload,
            reason="resolution",
            state_path=state_path,
        )
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._promote_atomic_status(
            state_path=state_path,
            tool_name="tool_resolve_isoforms_and_sites",
            status="resolution_ready",
            phase="resolution_ready",
            message="Transcript/isoform resolution paused for user confirmation of auto-matched transcripts.",
            snapshot_reason="tool_resolve_isoforms_pending_confirmation",
            extra={
                "pending_isoform_transcript_confirmations": len(pending_transcript_confirmations),
            },
        )

    # Resolve the complete reference before constructing a conditional PTC
    # splice plan. A plan built from candidate exons is not a transcript catalog.
    ensure_default_splice_context = getattr(runtime, "_ensure_default_splice_context", None)
    if callable(ensure_default_splice_context):
        from ..transcript_choice import RequestedTranscriptUnavailable
        try:
            default_splice_context = ensure_default_splice_context(
                structured_goal,
                final_payload,
                user_request=str(state.get("request") or ""),
            )
        except RequestedTranscriptUnavailable as exc:
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            return _record_clarification(
                from_execution=True,
                state_path=state_path,
                questions=[f"{exc} Which transcript identifier and version should I use?"],
                reason=str(exc), clarification_kind="goal_intake", restart_stage="intake",
                context="The selected reference must match the transcript specified in the request.",
                why_this_matters="Exon numbering can differ between transcripts.",
                recommendation="Check the identifier, version and annotation release, or supply a reference file.",
            )
        except Exception as exc:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_resolve_isoforms_and_sites",
                stage_name="resolution",
                phase="tool_resolve_isoforms_failed",
                error_kind="tool_resolve_isoforms_failed",
                error_message=f"default_splice_context_failed: {exc}",
                details={"run_dir": run_dir},
            )
        if isinstance(default_splice_context, dict):
            for key, value in default_splice_context.items():
                structured_goal[key] = value
                final_payload[key] = value

    ensure_knockdown_splice_strategy = getattr(runtime, "_ensure_knockdown_splice_strategy", None)
    if callable(ensure_knockdown_splice_strategy):
        try:
            knockdown_resolution = ensure_knockdown_splice_strategy(
                structured_goal,
                final_payload,
                user_request=str(state.get("request") or ""),
            )
        except Exception as exc:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_resolve_isoforms_and_sites",
                stage_name="resolution",
                phase="tool_resolve_isoforms_failed",
                error_kind="tool_resolve_isoforms_failed",
                error_message=f"knockdown_splice_strategy_failed: {exc}",
                details={"run_dir": run_dir},
            )
        if isinstance(knockdown_resolution, dict):
            for key, value in knockdown_resolution.items():
                structured_goal[key] = value
                final_payload[key] = value

    needs_isoform_context = bool(
        _has_splice_objective_signal(structured_goal)
        or (isinstance(structured_goal.get("explicit_splice_targets"), list) and structured_goal.get("explicit_splice_targets"))
    )
    resolved_isoforms = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    if needs_isoform_context and not resolved_isoforms:
        structured_goal.pop("isoform_resolution_locked", None)
        final_payload.pop("isoform_resolution_locked", None)
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_resolve_isoforms_and_sites",
            stage_name="resolution",
            phase="tool_resolve_isoforms_failed",
            error_kind="tool_resolve_isoforms_failed",
            error_message="isoform_transcripts_missing_after_resolution",
            details={
                "run_dir": run_dir,
                "unresolved_isoforms": structured_goal.get("unresolved_isoforms"),
                "unresolved_isoform_details": structured_goal.get("unresolved_isoform_details"),
            },
        )

    structured_goal["isoform_resolution_locked"] = True
    final_payload["isoform_resolution_locked"] = True
    run_dir, payload, structured_goal, final_payload, _renamed, state_path = checkpoint_store._maybe_rename_run_dir_with_gene(
        state=state,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
        reason="resolution",
        state_path=state_path,
    )
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    from ..splice_priority_scope import product_reference_limit
    limit = product_reference_limit(structured_goal)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_resolve_isoforms_and_sites",
        status="resolution_ready",
        phase="resolution_ready",
        message=limit["message"] if limit else "Transcript/isoform resolution completed.",
        snapshot_reason="tool_resolve_isoforms_complete",
        extra={
            **({"product_reference_limit": limit} if limit else {}),
            "isoform_count": len(structured_goal.get("isoform_transcripts") or {})
            if isinstance(structured_goal.get("isoform_transcripts"), dict)
            else 0,
        },
    )
