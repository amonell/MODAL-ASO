"""Prepare chemistry profiles and reconcile explicit requirements for each job."""

import json
import re
from copy import deepcopy
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    jobs as design_jobs, model_calls, planning_agents, programs as program_rules,
    runtime as runtime_services,
)
from .runtime import _coerce_positive_int
from agents import Agent, Runner
from aso_agents.async_utils import run_async_from_sync
from aso_agents.structured_model_output import load_model_json


def _chemistry_recommendation_payload(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    recommendation = value.get("recommendation")
    if isinstance(recommendation, dict):
        return recommendation
    return value


def _normalized_chemistry_label(value: Any) -> str:
    from aso_chemistry import require_native_linkage_identity
    require_native_linkage_identity(value)
    from aso_chemistry import chemistry_label
    recommendation = _chemistry_recommendation_payload(value)
    label = value if isinstance(value, str) else (
        recommendation.get("CHEMISTRY") or recommendation.get("chemistry")
        or recommendation.get("profile") or recommendation.get("name")
    )
    return chemistry_label(label) or ""


def _chemistry_platform(value: Any) -> str:
    recommendation = _chemistry_recommendation_payload(value)
    platform = str(recommendation.get("platform") or "").strip()
    if platform:
        return platform
    label = _normalized_chemistry_label(value)
    runtime = runtime_services._goal_runtime_module()
    platform_fn = getattr(runtime, "_chemistry_platform_for_label", None)
    if callable(platform_fn):
        try:
            return str(platform_fn(label) or "")
        except Exception:
            pass
    from aso_chemistry import gapmer_architecture, STERIC_SUGARS
    if gapmer_architecture(label):
        return "gapmer"
    if label in STERIC_SUGARS:
        return "steric_blocker"
    return ""


def _chemistry_length(value: Any) -> Optional[int]:
    recommendation = _chemistry_recommendation_payload(value)
    length = _coerce_positive_int(recommendation.get("length"))
    if length is not None:
        return length
    label = _normalized_chemistry_label(value)
    runtime = runtime_services._goal_runtime_module()
    length_fn = getattr(runtime, "_chemistry_length_for_label", None)
    if callable(length_fn):
        try:
            return _coerce_positive_int(length_fn(label))
        except Exception:
            return None
    from aso_chemistry import gapmer_architecture, STERIC_SUGARS
    architecture = gapmer_architecture(label)
    if architecture:
        return architecture.length
    if label in STERIC_SUGARS:
        return 20
    return None


def _chemistry_group_id(value: Any) -> str:
    label = _normalized_chemistry_label(value) or _chemistry_platform(value) or "chemistry"
    length = _chemistry_length(value)
    parts = [label]
    if length is not None:
        parts.append(str(length))
    return re.sub(r"[^a-z0-9]+", "_", "_".join(parts).lower()).strip("_") or "chemistry"


def _chemistry_payload_from_label(
    label: Any,
    *,
    rationale: str = "",
    source: str = "",
) -> Dict[str, Any]:
    normalized = _normalized_chemistry_label(label)
    if not normalized:
        return {}
    recommendation: Dict[str, Any] = {
        "CHEMISTRY": normalized,
        "platform": _chemistry_platform(normalized),
        "length": _chemistry_length(normalized),
    }
    if rationale:
        recommendation["rationale"] = rationale
    payload: Dict[str, Any] = {"recommendation": recommendation}
    if source:
        payload["source"] = source
    return payload


def _canonicalize_chemistry_payload(value: Any, *, source_hint: str = "") -> Dict[str, Any]:
    from aso_chemistry import canonical_chemistry_configuration
    recommendation = canonical_chemistry_configuration(value)
    if not recommendation:
        return {}
    payload = {"recommendation": recommendation}
    source = source_hint or (str(value.get("source") or "").strip() if isinstance(value, dict) else "")
    if source:
        payload["source"] = source
    if isinstance(value, dict) and isinstance(value.get("chemical_requirements"), list):
        from ..chemical_requirements import require_native_requirement_capabilities, requirement_configuration_errors
        requirements = value["chemical_requirements"]
        require_native_requirement_capabilities(requirements)
        errors = requirement_configuration_errors(requirements, recommendation)
        if errors:
            raise ValueError("; ".join(errors))
        payload["chemical_requirements"] = deepcopy(requirements)
    if isinstance(value, dict) and isinstance(value.get("mechanism_review"), dict):
        from ..chemistry_mechanism import recommendation_digest
        if value["mechanism_review"].get("recommendation_sha256") == recommendation_digest(payload):
            payload["mechanism_review"] = deepcopy(value["mechanism_review"])
    return payload


def _fallback_chemistry_payload(modality: str, goal: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    deferred = _unselected_chemistry_payload(goal)
    if deferred:
        return deferred
    constraints = (goal or {}).get("constraints") or {}
    if (goal or {}).get("chemistry") or (isinstance(constraints, dict) and constraints.get("chemistry")):
        raise ValueError("Explicit chemistry could not be resolved. Retain its description for clarification; a default would change the requested molecule.")
    modality_norm = str(modality or "").strip().lower()
    intent = str((goal or {}).get("intent") or "").strip().lower() if isinstance(goal, dict) else ""
    if modality_norm == "gapmer" or intent == "knockdown":
        return _chemistry_payload_from_label(
            "5-10-5",
            rationale="Default gapmer chemistry applied because no explicit per-program chemistry was available.",
            source="fallback",
        )
    return _chemistry_payload_from_label(
        "steric-hindrance",
        rationale="Default steric blocker chemistry applied because no explicit per-program chemistry was available.",
        source="fallback",
    )


def _requested_oligo_length(goal: Optional[Dict[str, Any]]) -> Optional[int]:
    if not isinstance(goal, dict):
        return None
    candidates: List[Any] = []
    for container in (
        goal,
        goal.get("constraints") if isinstance(goal.get("constraints"), dict) else {},
        goal.get("sequence_constraints") if isinstance(goal.get("sequence_constraints"), dict) else {},
        goal.get("candidate_parameters") if isinstance(goal.get("candidate_parameters"), dict) else {},
        goal.get("chemistry") if isinstance(goal.get("chemistry"), dict) else {},
    ):
        if not isinstance(container, dict):
            continue
        for key in (
            "aso_length_nt",
            "oligo_length_nt",
            "length_nt",
            "tile_length",
            "tile_len",
            "aso_length",
            "oligo_length",
            "length",
            "chemistry_length",
        ):
            if key in container:
                candidates.append(container.get(key))
        recommendation = container.get("recommendation")
        if isinstance(recommendation, dict):
            for key in ("length", "length_nt", "aso_length_nt", "oligo_length_nt"):
                if key in recommendation:
                    candidates.append(recommendation.get(key))
    for candidate in candidates:
        length = _coerce_positive_int(candidate)
        if length is not None:
            return length
    return None


def _has_chemistry_policy_conflict(goal: Any) -> bool:
    return (
        isinstance(goal, dict)
        and goal.get("chemistry_policy") == "leave_unspecified"
        and bool(goal.get("chemistry"))
        and _normalized_chemistry_label(goal["chemistry"]) != "unspecified"
    )


def _chemistry_policy_conflicts(structured_goal: Any) -> Dict[str, Dict[str, Any]]:
    """Identify contradictory declarations without choosing the user's intent.

    Check each declaration scope independently. A program's explicit chemistry
    overrides an inherited deferral, and a program's deferral clears inherited
    chemistry; those supported overrides are not contradictions.
    """
    if not isinstance(structured_goal, dict):
        return {}
    scopes = [("", structured_goal)]
    programs = structured_goal.get("design_programs")
    if isinstance(programs, list):
        scopes.extend((f"design_programs[{index}].", program)
                      for index, program in enumerate(programs)
                      if isinstance(program, dict))
    conflicts = {}
    for prefix, scope in scopes:
        if _has_chemistry_policy_conflict(scope):
            policy_path = prefix + "chemistry_policy"
            conflicts[policy_path] = {
                "reason": (
                    "Explicit chemistry conflicts with leave_unspecified in the same scope. "
                    "Resolve from user evidence: preserve requested chemistry when selection "
                    "is allowed, or remove unsupported chemistry when the user explicitly "
                    "defers it. Do not silently choose between these instructions."
                ),
                "chemistry_path": prefix + "chemistry",
                "policy_path": policy_path,
                "explicit_chemistry": deepcopy(scope["chemistry"]),
            }
    return conflicts


def _unselected_chemistry_payload(goal: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Honor a typed nonselection instruction, separately from missing input."""
    if not isinstance(goal, dict) or goal.get("chemistry_policy") != "leave_unspecified":
        return {}
    if _has_chemistry_policy_conflict(goal):
        raise ValueError("Explicit chemistry conflicts with chemistry_policy=leave_unspecified; resolve the goal before design.")
    return {"recommendation": {
        "CHEMISTRY": "unspecified", "platform": "",
        "length": _requested_oligo_length(goal) or 20,
        "rationale": "Base-sequence design only; chemical architecture and synthesis platform remain unspecified as requested.",
    }, "source": "explicit_chemistry_policy"}


def _apply_requested_length_to_chemistry_payload(
    payload: Dict[str, Any],
    requested_length: Optional[int],
) -> Dict[str, Any]:
    if not isinstance(payload, dict) or not requested_length:
        return payload
    from aso_chemistry import gapmer_architecture
    architecture = gapmer_architecture(_normalized_chemistry_label(payload))
    profile_length = architecture.length if architecture else None
    if profile_length is not None and profile_length != requested_length:
        raise ValueError(
            f"Selected gapmer architecture requires {profile_length} nt, but the requested "
            f"oligo length is exactly {requested_length} nt. Resolve this chemistry/length "
            "conflict before constructing molecules; do not silently relabel the architecture."
        )
    patched = deepcopy(payload)
    recommendation = patched.setdefault("recommendation", {})
    if not isinstance(recommendation, dict):
        recommendation = {}
        patched["recommendation"] = recommendation
    existing_length = _coerce_positive_int(recommendation.get("length"))
    if existing_length is not None and existing_length != requested_length:
        patched["requested_length_override"] = {
            "requested_length_nt": requested_length,
            "model_recommended_length_nt": existing_length,
        }
    recommendation["length"] = requested_length
    return patched


def _design_goal_for_program(
    structured_goal: Dict[str, Any],
    program: Optional[Dict[str, Any]],
    runtime: Any,
) -> Dict[str, Any]:
    design_program_goal_copy = getattr(runtime, "_design_program_goal_copy", None)
    if callable(design_program_goal_copy) and isinstance(program, dict):
        try:
            goal = design_program_goal_copy(structured_goal, program)
        except Exception:
            goal = deepcopy(structured_goal)
    else:
        goal = deepcopy(structured_goal)
    if not isinstance(goal, dict):
        goal = deepcopy(structured_goal)
    goal.pop("design_programs", None)
    return goal


@lru_cache(maxsize=64)
def _record_chemical_requirements(
    recording_input_json: str, recorder_identity: Tuple[str, ...], run_agent: Any,
) -> str:
    """Reuse validated source extraction; JSON keeps cached results immutable."""
    from ..chemical_requirements import chemical_requirement_agent, validate_requirement_response
    from ..chemistry_contracts import ChemistryResolutionError
    recording_input = json.loads(recording_input_json)
    sources = recording_input["sources"]
    recorder = planning_agents._agent_with_strict_output_schema(chemical_requirement_agent,
        schema_name="aso_chemical_requirements", schema=recording_input["output_schema"])
    for recording_attempt in range(3):
        recorded = run_async_from_sync(lambda: run_agent(
            recorder, input=json.dumps(recording_input, ensure_ascii=False), max_steps=6))
        try:
            requirements = validate_requirement_response(
                load_model_json(recorded.final_output) if isinstance(recorded.final_output, str) else recorded.final_output,
                sources)
            return json.dumps(requirements, ensure_ascii=False)
        except Exception as exc:
            if recording_attempt == 2:
                raise ChemistryResolutionError("chemistry_requirements_unresolved: " + str(exc)) from exc
            recording_input["output_contract_feedback"] = {"previous_response": recorded.final_output, "error": str(exc)}


def _run_chemistry_agent_for_goal(chemistry_agent_obj: Any, goal: Dict[str, Any]) -> Dict[str, Any]:
    from aso_chemistry import require_native_linkage_identity, native_chemistry_contract
    require_native_linkage_identity(goal)
    deferred = _unselected_chemistry_payload(goal)
    if deferred:
        return deferred
    if chemistry_agent_obj is None or not isinstance(goal, dict):
        return {}
    from ..chemistry_contracts import (
        chemistry_contract_errors, chemistry_selection_schema, compile_chemistry_proposal,
        ChemistryResolutionError, UnsupportedChemistryError,
    )
    from ..chemistry_mechanism import (
        chemistry_mechanism_audit_agent, chemistry_mechanism_errors, recommendation_digest,
        chemistry_finding_adjudicator, finding_adjudication_schema, adjudication_contract_errors,
        mechanism_audit_schema,
    )
    requested_length = _requested_oligo_length(goal)
    from ..chemical_requirements import (chemistry_review_goal, requirement_sources, requirement_schema,
        chemical_requirement_agent, require_native_requirement_capabilities,
        requirement_configuration_errors)
    sources = requirement_sources(goal)
    requirements = []
    if sources:
        recording_input = {"sources": sources, "output_schema": requirement_schema(sources)}
        recorder_identity = (str(chemical_requirement_agent.instructions),
            repr(chemical_requirement_agent.model), repr(chemical_requirement_agent.model_settings),
            repr(runtime_services.get_provider_config(require_credentials=False)))
        requirements = json.loads(_record_chemical_requirements(
            json.dumps(recording_input, ensure_ascii=False), recorder_identity, Runner.run))
        try:
            require_native_requirement_capabilities(requirements)
        except ValueError as exc:
            raise UnsupportedChemistryError(str(exc)) from exc
    schema = chemistry_selection_schema(requested_length)
    if isinstance(chemistry_agent_obj, Agent):
        chemistry_agent_obj = planning_agents._agent_with_strict_output_schema(
            chemistry_agent_obj, schema_name="aso_chemical_architecture", schema=schema)
    native_contract = native_chemistry_contract()
    review_goal = chemistry_review_goal(goal)
    prompt: Dict[str, Any] = {"structured_goal": review_goal,
                              "exact_requested_length_nt": requested_length,
                              "recorded_chemical_requirements": requirements,
                              "native_chemistry_contract": native_contract,
                              "output_schema": schema}
    history = []
    canonical = None
    audit_feedback = None
    for attempt in range(3):
        errors = []
        if canonical is None:
            try:
                chem_task = run_async_from_sync(lambda: Runner.run(
                    chemistry_agent_obj, input=json.dumps(prompt, ensure_ascii=False), max_steps=6,
                ))
            except Exception as exc:
                raise ChemistryResolutionError("chemistry_selection_call_failed: " + type(exc).__name__) from exc
            raw = chem_task.final_output
            try:
                chem_payload = json.loads(raw) if isinstance(raw, str) else raw
            except (TypeError, ValueError):
                chem_payload = {}
            selection_proposal = deepcopy(chem_payload)
            try:
                chem_payload = compile_chemistry_proposal(chem_payload)
                errors = chemistry_contract_errors(chem_payload, requested_length, native_modality=goal.get("modality"), native_design=True)
                if not errors:
                    errors.extend(requirement_configuration_errors(requirements, chem_payload["recommendation"]))
            except ChemistryResolutionError:
                raise
            except (ValueError, TypeError) as exc:
                errors = [str(exc)]
            if not errors and _normalized_chemistry_label(chem_payload) == "unspecified":
                errors.append("Chemistry nonselection requires an explicit leave_unspecified goal policy.")
        if not errors:
            if canonical is None:
                canonical = _canonicalize_chemistry_payload(chem_payload, source_hint="chemistry_agent")
            review_evidence = {"selection_proposal": selection_proposal,
                               "native_chemistry_contract": native_contract}
            adjudication = None
            try:
                audit_schema = mechanism_audit_schema(canonical)
                audit_agent = planning_agents._agent_with_strict_output_schema(
                    chemistry_mechanism_audit_agent,
                    schema_name="aso_chemistry_mechanism_findings",
                    schema=audit_schema,
                )
                audit_input = {"structured_goal": review_goal, "chemistry": canonical,
                               **review_evidence,
                               "output_schema": audit_schema}
                if audit_feedback is not None:
                    audit_input["output_contract_feedback"] = audit_feedback
                audit = run_async_from_sync(lambda: Runner.run(
                    audit_agent,
                    input=json.dumps(audit_input, ensure_ascii=False),
                    max_steps=6,
                ))
                errors = chemistry_mechanism_errors(audit.final_output, canonical)
                try:
                    body = load_model_json(audit.final_output) if isinstance(audit.final_output, str) else audit.final_output
                except (TypeError, ValueError):
                    body = None
                if errors and not all(error.startswith("Mechanism consistency:") for error in errors):
                    # A malformed checker response says nothing about the proposal.
                    # Repair the checker within the SAME three-attempt budget,
                    # preserving the selected chemistry and its exact rationale.
                    history.append({"attempt": attempt + 1, "stage": "mechanism_check_contract",
                                    "validation_errors": list(errors)})
                    audit_feedback = {"attempt": attempt + 1, "previous_response": audit.final_output,
                                      "validation_errors": list(errors)}
                    continue
                issues = body.get("issues") if isinstance(body, dict) else None
                # Only structurally valid, source-quoted findings are eligible
                # for adjudication; malformed checks cannot certify a proposal.
                if (errors and isinstance(issues, list) and issues
                        and all(error.startswith("Mechanism consistency:") for error in errors)):
                    adjudication_schema = finding_adjudication_schema(issues)
                    judge = planning_agents._agent_with_strict_output_schema(chemistry_finding_adjudicator,
                        schema_name="aso_chemistry_finding_adjudication", schema=adjudication_schema)
                    adjudication = run_async_from_sync(lambda: model_calls._run_schema_validated_agent_once(
                        agent=judge, prompt=json.dumps({"structured_goal": review_goal, "chemistry": canonical,
                            **review_evidence,
                            "issues": issues, "output_schema": adjudication_schema}, ensure_ascii=False),
                        schema=adjudication_schema, error_prefix="chemistry_finding_adjudication",
                        contract_validator=lambda result: model_calls._json_schema_validation_errors(result, adjudication_schema)
                            or adjudication_contract_errors(result, issues)))
                    if adjudication.get("error"):
                        raise ValueError(str(adjudication))
                    errors = ["Mechanism consistency: " + issues[item["finding_index"]]["reason"]
                              for item in adjudication["decisions"] if item["decision"] == "uphold"]
            except Exception as exc:
                # An unavailable checker is not evidence that the completed
                # chemistry proposal should be regenerated for a better answer.
                raise ChemistryResolutionError("chemistry_mechanism_check_unavailable: " + type(exc).__name__) from exc
            if not errors:
                if requirements:
                    canonical["chemical_requirements"] = deepcopy(requirements)
                canonical["mechanism_review"] = {
                    "recommendation_sha256": recommendation_digest(canonical),
                    "check": "same_model_mechanism_consistency",
                    "independent_validation": False,
                    "review_evidence": deepcopy(review_evidence),
                }
                if adjudication is not None:
                    canonical["mechanism_review"]["finding_adjudication"] = adjudication
                return canonical
        history.append({"attempt": attempt + 1, "validation_errors": list(errors)})
        prompt["output_contract_feedback"] = {
            "attempt": attempt + 1, "previous_response": raw,
            "compiled_recommendation": deepcopy(canonical),
            "validation_errors": errors,
            "instruction": "Repair these exact chemistry/length/scope/mechanism conflicts in place. "
                           "Retain compatible decisions and return the complete recommendation JSON.",
        }
        canonical = None
        audit_feedback = None
    raise ChemistryResolutionError("chemistry_contract_unresolved: " + json.dumps(history, ensure_ascii=False))


def _assign_job_chemistry(job: Optional[Dict[str, Any]], chemistry_payload: Any) -> None:
    if not isinstance(job, dict):
        return
    canonical = _canonicalize_chemistry_payload(chemistry_payload)
    if not canonical:
        for key in ("chemistry", "chemistry_label", "chemistry_platform", "chemistry_length", "chemistry_group_id"):
            job.pop(key, None)
        return
    job["chemistry"] = deepcopy(canonical)
    job["chemistry_label"] = _normalized_chemistry_label(canonical)
    job["chemistry_platform"] = _chemistry_platform(canonical)
    job["chemistry_length"] = _chemistry_length(canonical)
    job["chemistry_group_id"] = _chemistry_group_id(canonical)


def _build_modality_chemistry_summary(
    modality: str,
    programs: List[Dict[str, Any]],
    by_program: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    program_summaries: List[Dict[str, Any]] = []
    signatures: Set[Tuple[str, str, Optional[int]]] = set()
    first_payload: Dict[str, Any] = {}
    for program in programs:
        program_id = str(program.get("program_id") or "").strip()
        if not program_id:
            continue
        payload = _canonicalize_chemistry_payload(by_program.get(program_id))
        if not payload:
            continue
        if not first_payload:
            first_payload = payload
        label = _normalized_chemistry_label(payload)
        platform = _chemistry_platform(payload)
        length = _chemistry_length(payload)
        signatures.add((label, platform, length))
        summary = {
            "program_id": program_id,
            "label": program.get("label"),
            "chemistry": label,
            "platform": platform,
            "length": length,
        }
        source = str(payload.get("source") or "").strip()
        if source:
            summary["source"] = source
        program_summaries.append({key: value for key, value in summary.items() if value not in (None, "", [], {})})
    if not program_summaries:
        return {}
    summary: Dict[str, Any] = {
        "modality": modality,
        "program_count": len(program_summaries),
        "mixed": len(signatures) > 1,
        "programs": program_summaries,
    }
    if len(signatures) == 1 and isinstance(first_payload.get("recommendation"), dict):
        summary["recommendation"] = deepcopy(first_payload.get("recommendation"))
    return summary


def _ensure_program_chemistry_profiles(
    *,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    modality: str = "",
) -> Dict[str, Any]:
    runtime = runtime_services._goal_runtime_module()
    chemistry_agent_obj = getattr(runtime, "chemistry_agent", None)
    existing_profiles = (
        final_payload.get("chemistry_profiles")
        if isinstance(final_payload.get("chemistry_profiles"), dict)
        else structured_goal.get("chemistry_profiles")
    )
    profiles = deepcopy(existing_profiles) if isinstance(existing_profiles, dict) else {}
    by_program = profiles.get("by_program") if isinstance(profiles.get("by_program"), dict) else {}
    by_modality = profiles.get("by_modality") if isinstance(profiles.get("by_modality"), dict) else {}
    current_chemistry = structured_goal.get("chemistry")
    if "goal_chemistry_input" not in profiles:
        profiles["goal_chemistry_input"] = deepcopy(current_chemistry)
    elif current_chemistry not in (
        profiles.get("goal_chemistry_input"), profiles.get("goal_chemistry_summary")
    ):
        # A changed explicit input invalidates selections made from the old one.
        profiles["goal_chemistry_input"] = deepcopy(current_chemistry)
        by_program, by_modality = {}, {}
    input_goal = deepcopy(structured_goal)
    if profiles["goal_chemistry_input"] is None:
        input_goal.pop("chemistry", None)
    else:
        input_goal["chemistry"] = deepcopy(profiles["goal_chemistry_input"])
    # The top-level selected chemistry is a presentation summary. It must never
    # become a new input to a sibling program, including one of the same modality.
    input_goal.pop("chemistry_profiles", None)

    modalities: List[str] = []
    if modality:
        modalities = [str(modality).strip().lower()]
    else:
        seen_modalities: Set[str] = set()
        for program in program_rules._design_programs(structured_goal):
            program_modality = program_rules._program_modality(program)
            if program_modality and program_modality not in seen_modalities:
                seen_modalities.add(program_modality)
                modalities.append(program_modality)
        for candidate in ("steric", "gapmer"):
            if candidate not in seen_modalities and design_jobs._get_design_jobs(final_payload, candidate):
                seen_modalities.add(candidate)
                modalities.append(candidate)

    for modality_key in modalities:
        programs = program_rules._design_programs(structured_goal, modality_key)
        for program in programs:
            program_id = str(program.get("program_id") or "").strip()
            if not program_id:
                continue
            goal_for_program = _design_goal_for_program(input_goal, program, runtime)
            payload = _unselected_chemistry_payload(goal_for_program) or _canonicalize_chemistry_payload(by_program.get(program_id))
            if not payload:
                payload = _canonicalize_chemistry_payload(program.get("chemistry"), source_hint="program_configured")
                if not payload:
                    payload = _canonicalize_chemistry_payload(goal_for_program.get("chemistry"), source_hint="goal_configured")
                if not payload:
                    payload = _run_chemistry_agent_for_goal(chemistry_agent_obj, goal_for_program)
                if not payload:
                    payload = _fallback_chemistry_payload(modality_key, goal_for_program)
            if payload:
                if not goal_for_program:
                    goal_for_program = _design_goal_for_program(input_goal, program, runtime)
                requested_length = _requested_oligo_length(goal_for_program) or _requested_oligo_length(structured_goal)
                payload = _apply_requested_length_to_chemistry_payload(payload, requested_length)
                from aso_chemistry import require_chemistry_length, require_modality_chemistry
                require_chemistry_length(_normalized_chemistry_label(payload), _chemistry_length(payload))
                require_modality_chemistry(modality_key, _normalized_chemistry_label(payload))
                by_program[program_id] = deepcopy(payload)

        modality_summary = _build_modality_chemistry_summary(modality_key, programs, by_program)
        if not modality_summary:
            default_payload = _unselected_chemistry_payload(input_goal) or _canonicalize_chemistry_payload(input_goal.get("chemistry"), source_hint="goal_configured")
            if not default_payload:
                default_payload = _run_chemistry_agent_for_goal(chemistry_agent_obj, input_goal)
            if not default_payload:
                default_payload = _fallback_chemistry_payload(modality_key, input_goal)
            modality_summary = {
                "modality": modality_key,
                "program_count": 0,
                "mixed": False,
            }
            if isinstance(default_payload.get("recommendation"), dict):
                modality_summary["recommendation"] = deepcopy(default_payload.get("recommendation"))
        by_modality[modality_key] = modality_summary

        jobs = design_jobs._get_design_jobs(final_payload, modality_key)
        fallback_payload = _canonicalize_chemistry_payload(input_goal.get("chemistry"), source_hint="goal_configured")
        for job in jobs:
            program = design_jobs._design_program_for_job(structured_goal, modality_key, job)
            payload = {}
            if isinstance(program, dict):
                program_id = str(program.get("program_id") or "").strip()
                if program_id:
                    payload = _canonicalize_chemistry_payload(by_program.get(program_id))
            if not payload:
                payload = _canonicalize_chemistry_payload(job.get("chemistry"), source_hint="job_configured")
            if not payload:
                recommendation = modality_summary.get("recommendation") if isinstance(modality_summary, dict) else None
                if isinstance(recommendation, dict):
                    payload = {"recommendation": deepcopy(recommendation), "source": "modality_default"}
            if not payload:
                payload = fallback_payload or _fallback_chemistry_payload(modality_key, input_goal)
            _assign_job_chemistry(job, payload)

    profiles["by_program"] = by_program
    profiles["by_modality"] = by_modality

    selected_payload = _unselected_chemistry_payload(structured_goal) or _canonicalize_chemistry_payload(structured_goal.get("chemistry"), source_hint="goal_configured")
    if not selected_payload:
        for program in program_rules._design_programs(structured_goal):
            program_id = str(program.get("program_id") or "").strip()
            if not program_id:
                continue
            selected_payload = _canonicalize_chemistry_payload(by_program.get(program_id))
            if selected_payload:
                break
    if not selected_payload and len(by_modality) == 1:
        only_summary = next(iter(by_modality.values()))
        recommendation = only_summary.get("recommendation") if isinstance(only_summary, dict) else None
        if isinstance(recommendation, dict):
            selected_payload = {"recommendation": deepcopy(recommendation), "source": "modality_default"}
    resolved_lengths = {_chemistry_length(value) for value in by_program.values() if _chemistry_length(value)}
    if selected_payload and len(resolved_lengths) == 1:
        selected_payload = _apply_requested_length_to_chemistry_payload(selected_payload, next(iter(resolved_lengths)))
    if selected_payload:
        structured_goal["chemistry"] = deepcopy(selected_payload)
        final_payload["chemistry"] = deepcopy(selected_payload)
    profiles["goal_chemistry_summary"] = deepcopy(structured_goal.get("chemistry"))
    structured_goal["chemistry_profiles"] = deepcopy(profiles)
    final_payload["chemistry_profiles"] = deepcopy(profiles)
    return profiles
