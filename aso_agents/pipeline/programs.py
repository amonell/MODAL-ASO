"""Interpret design programs, objectives, fallback rules and routing policies."""

import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from . import runtime as runtime_services
from .runtime import _coerce_bool
from aso_agents.goal_values import (
    has_splice_objective_signal as _has_splice_objective_signal,
    normalize_design_program_site_kind as _normalize_design_program_site_kind,
)
from aso_agents.objective_roles import explicit_biological_role
from aso_agents.route_outcomes import primary_viability


def _design_jobs_key(modality: str) -> str:
    return f"{str(modality or '').strip().lower()}_design_jobs"


def _design_results_key(modality: str) -> str:
    modality_key = str(modality or "").strip().lower()
    if modality_key == "gapmer":
        return "gapmer_tiling_results_by_job"
    return "steric_tiling_results_by_job"


def _program_modality(program: Any) -> str:
    if not isinstance(program, dict):
        return ""
    return str(program.get("modality") or "").strip().lower()


def _design_programs(structured_goal: Optional[Dict[str, Any]], modality: str = "") -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    raw_programs = structured_goal.get("design_programs")
    if not isinstance(raw_programs, list):
        return []
    modality_norm = str(modality or "").strip().lower()
    programs: List[Dict[str, Any]] = []
    for idx, program in enumerate(raw_programs, start=1):
        if not isinstance(program, dict):
            continue
        program_modality = _program_modality(program)
        if modality_norm and program_modality != modality_norm:
            continue
        program_copy = dict(program)
        if not str(program_copy.get("program_id") or "").strip():
            program_copy["program_id"] = f"{program_modality or modality_norm or 'program'}_{idx:02d}"
        if not str(program_copy.get("label") or "").strip():
            fallback_label = program_copy.get("objective") or program_copy.get("program_id")
            if fallback_label:
                program_copy["label"] = str(fallback_label)
        inferred_site_kind = _infer_design_program_site_kind(program_copy)
        if inferred_site_kind and not str(program_copy.get("site_kind") or "").strip():
            program_copy["site_kind"] = inferred_site_kind
        programs.append(program_copy)
    return programs


def _design_program_modalities(structured_goal: Optional[Dict[str, Any]]) -> Set[str]:
    return {
        _program_modality(program)
        for program in _design_programs(structured_goal)
        if _program_modality(program)
    }


def _design_programs_are_gapmer_only(structured_goal: Optional[Dict[str, Any]]) -> bool:
    modalities = _design_program_modalities(structured_goal)
    return bool(modalities) and "gapmer" in modalities and "steric" not in modalities


def _isoform_objective_label(objective: Optional[Dict[str, Any]]) -> str:
    if not isinstance(objective, dict):
        return ""
    return str(
        objective.get("isoform_label")
        or objective.get("transcript_label")
        or objective.get("transcript_id")
        or ""
    ).strip()


def _looks_like_direct_isoform_identifier(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    if text.upper().startswith("SNAPGENE::"):
        return True
    base = text.split(".", 1)[0]
    return bool(re.fullmatch(r"(?:ENS[A-Z]*T\d+|N[MR]_\d+|X[MR]_\d+)", base, flags=re.IGNORECASE))


def _normalize_steric_targeting_policy(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "explicit": "explicit_user_region",
        "explicit_user": "explicit_user_region",
        "explicit_region": "explicit_user_region",
        "specific": "explicit_user_region",
        "specific_region": "explicit_user_region",
        "user_region": "explicit_user_region",
        "user_specified": "explicit_user_region",
        "explicit_user_site_window": "explicit_user_region",
        "user_site_window": "explicit_user_region",
        "site_window": "explicit_user_region",
        "default": "default_exploratory",
        "exploratory": "default_exploratory",
        "default_explore": "default_exploratory",
        "exploratory_default": "default_exploratory",
        "auto_explore": "default_exploratory",
        "derived": "exploratory_derived",
        "derived_exploratory": "exploratory_derived",
        "auto_derived": "exploratory_derived",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in {"explicit_user_region", "default_exploratory", "exploratory_derived"} else ""


def _infer_design_program_site_kind(program: Any) -> str:
    if not isinstance(program, dict):
        return ""
    explicit = _normalize_design_program_site_kind(program.get("site_kind") or program.get("site"))
    if explicit:
        return explicit
    fields = (
        "program_id",
        "label",
        "job_id",
        "job_label",
        "route_id",
        "objective",
        "target_region",
        "site_context",
        "target_site",
        "description",
        "notes",
    )
    text = " ".join(str(program.get(key) or "") for key in fields).lower()
    if not text.strip():
        return ""
    acceptor_signal = bool(
        re.search(r"\bacceptor\b|\b3ss\b|3\s*['’]?\s*splice|splice\s*acceptor", text)
    )
    donor_signal = bool(
        re.search(r"\bdonor\b|\b5ss\b|5\s*['’]?\s*splice|splice\s*donor", text)
    )
    if acceptor_signal and donor_signal:
        return "both"
    if acceptor_signal:
        return "acceptor"
    if donor_signal:
        return "donor"
    return ""


def _steric_targeting_policy(
    request_meta: Optional[Dict[str, Any]],
    *,
    fallback_goal: Optional[Dict[str, Any]] = None,
) -> str:
    if isinstance(request_meta, dict):
        for key in ("targeting_policy", "steric_targeting_policy"):
            normalized = _normalize_steric_targeting_policy(request_meta.get(key))
            if normalized:
                return normalized
    if isinstance(fallback_goal, dict):
        for key in ("steric_targeting_policy", "targeting_policy"):
            normalized = _normalize_steric_targeting_policy(fallback_goal.get(key))
            if normalized:
                return normalized
    return ""


def _steric_program_has_explicit_region_fields(program: Optional[Dict[str, Any]]) -> bool:
    from . import stage as stage_control
    if not isinstance(program, dict):
        return False
    if stage_control._normalize_target_region(program.get("target_region")):
        return True
    region_constraints = program.get("region_constraints")
    if isinstance(region_constraints, list) and region_constraints:
        return True
    explicit_targets = program.get("explicit_splice_targets")
    return bool(isinstance(explicit_targets, list) and explicit_targets)


def _normalize_isoform_objective_direction(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "up": "increase",
        "increase_abundance": "increase",
        "promote": "increase",
        "higher": "increase",
        "down": "decrease",
        "decrease_abundance": "decrease",
        "reduce": "decrease",
        "lower": "decrease",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in {"increase", "decrease"} else ""


def _normalize_isoform_objective_role(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "bad": "pathogenic",
        "disease": "pathogenic",
        "harmful": "pathogenic",
        "deleterious": "pathogenic",
        "unwanted": "pathogenic",
        "desired": "beneficial",
        "protective": "beneficial",
        "good": "beneficial",
        "background": "context",
        "neutral": "context",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in {"beneficial", "pathogenic", "context"} else ""


def _has_explicit_decrease_signal_for_isoform(
    structured_goal: Optional[Dict[str, Any]],
    isoform_label: str,
) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    isoform_label_norm = str(isoform_label or "").strip()
    if not isoform_label_norm:
        return False

    for hint in structured_goal.get("site_direction_hints") or []:
        if not isinstance(hint, dict):
            continue
        hint_label = _isoform_objective_label(hint)
        if hint_label != isoform_label_norm:
            continue
        desired_delta = _normalize_isoform_objective_direction(hint.get("desired_delta") or hint.get("direction"))
        if desired_delta == "decrease":
            return True

    for target in structured_goal.get("explicit_splice_targets") or []:
        if not isinstance(target, dict):
            continue
        target_label = _isoform_objective_label(target)
        if target_label != isoform_label_norm:
            continue
        desired_delta = _normalize_isoform_objective_direction(target.get("desired_delta") or target.get("direction"))
        if desired_delta == "decrease":
            return True

    return False


def _splice_switch_gapmer_target_has_direct_signal(
    structured_goal: Optional[Dict[str, Any]],
    objective: Optional[Dict[str, Any]],
) -> bool:
    isoform_label = _isoform_objective_label(objective)
    if not isoform_label:
        return False
    if _has_explicit_decrease_signal_for_isoform(structured_goal, isoform_label):
        return True
    if _looks_like_direct_isoform_identifier(isoform_label):
        return True
    if isinstance(objective, dict):
        for key in ("transcript_id", "transcript_label"):
            if _looks_like_direct_isoform_identifier(objective.get(key)):
                return True
    return False


def _splice_modulation_isoform_conversion_policy(
    structured_goal: Optional[Dict[str, Any]],
    raw_programs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    from . import stage as stage_control
    policy = {
        "enabled": False,
        "priority": "",
        "mechanism_specified": False,
        "objective_count": 0,
    }
    if not isinstance(structured_goal, dict):
        return policy
    intent = str(structured_goal.get("intent") or "").strip().lower()
    if intent != "splice_modulation":
        return policy

    objectives = (
        structured_goal.get("splice_isoform_objectives")
        if isinstance(structured_goal.get("splice_isoform_objectives"), list)
        else []
    )
    distinct_labels: Set[str] = set()
    increase_count = 0
    decrease_count = 0
    for objective in objectives:
        if not isinstance(objective, dict):
            continue
        label = str(
            objective.get("isoform_label")
            or objective.get("transcript_label")
            or objective.get("transcript_id")
            or ""
        ).strip()
        if label:
            distinct_labels.add(label)
        direction = _normalize_isoform_objective_direction(
            objective.get("desired_abundance") or objective.get("direction") or objective.get("goal")
        )
        if direction == "increase":
            increase_count += 1
        elif direction == "decrease":
            decrease_count += 1

    if len(distinct_labels) < 2 or increase_count == 0 or decrease_count == 0:
        return policy

    mechanism_specified = False
    if str(structured_goal.get("mechanism") or "").strip():
        mechanism_specified = True
    elif _coerce_bool((structured_goal.get("junction_gapmers") or {}).get("enabled")) is True:
        mechanism_specified = True
    else:
        programs = raw_programs if isinstance(raw_programs, list) else []
        for program in programs:
            if not isinstance(program, dict):
                continue
            modality = _program_modality(program)
            if modality == "gapmer":
                mechanism_specified = True
                break
            if modality == "steric":
                program_policy = _steric_targeting_policy(program, fallback_goal=structured_goal)
                if program_policy and program_policy != "default_exploratory":
                    mechanism_specified = True
                    break
                if _steric_program_has_explicit_region_fields(program):
                    mechanism_specified = True
                    break
        if not mechanism_specified:
            top_level_policy = _steric_targeting_policy(None, fallback_goal=structured_goal)
            explicit_targets = structured_goal.get("explicit_splice_targets")
            if top_level_policy == "explicit_user_region":
                mechanism_specified = True
            elif stage_control._normalize_target_region(structured_goal.get("target_region")):
                mechanism_specified = True
            elif isinstance(explicit_targets, list) and explicit_targets:
                mechanism_specified = True

    policy["enabled"] = True
    policy["priority"] = "secondary" if mechanism_specified else "primary"
    policy["mechanism_specified"] = mechanism_specified
    policy["objective_count"] = len(distinct_labels)
    return policy


def _splice_switching_gapmer_targets(
    structured_goal: Optional[Dict[str, Any]],
    *,
    require_direct_signal: bool = False,
) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    objectives = (
        structured_goal.get("splice_isoform_objectives")
        if isinstance(structured_goal.get("splice_isoform_objectives"), list)
        else []
    )
    targets: List[Dict[str, Any]] = []
    seen_labels: Set[str] = set()
    for objective in objectives:
        if not isinstance(objective, dict):
            continue
        if objective.get("objective_scope") in {"default_exon_context", "aggregate_class"}:
            # A structural reference locates an exon; its inclusion direction
            # does not authorize depletion of the whole reference transcript.
            # Aggregate classes need their own explicitly scoped design program.
            continue
        isoform_label = _isoform_objective_label(objective)
        if not isoform_label or isoform_label in seen_labels:
            continue
        direction = _normalize_isoform_objective_direction(
            objective.get("desired_abundance") or objective.get("direction") or objective.get("goal")
        )
        role = _normalize_isoform_objective_role(objective.get("role"))
        if direction != "decrease" and role != "pathogenic":
            continue
        if require_direct_signal and not _splice_switch_gapmer_target_has_direct_signal(structured_goal, objective):
            continue
        seen_labels.add(isoform_label)
        targets.append(
            {
                "isoform_label": isoform_label,
                "direction": direction or "decrease",
                "role": role or "context",
                "rationale": str(objective.get("rationale") or "").strip(),
            }
        )
    return targets


def _isoform_resolution_status_by_label(
    structured_goal: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, str], bool]:
    """Return resolution status for isoform labels known to the current goal."""
    statuses: Dict[str, str] = {}
    if not isinstance(structured_goal, dict):
        return statuses, False

    isoform_transcripts = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    for label, entry in isoform_transcripts.items():
        label_text = str(label or "").strip()
        if label_text:
            statuses[label_text] = "resolved"
        if isinstance(entry, dict):
            transcript_id = str(entry.get("transcript_id") or entry.get("id") or "").strip()
            if transcript_id:
                statuses.setdefault(transcript_id, "resolved")

    pending_items = (
        structured_goal.get("pending_isoform_transcript_confirmations")
        if isinstance(structured_goal.get("pending_isoform_transcript_confirmations"), list)
        else []
    )
    for item in pending_items:
        if not isinstance(item, dict):
            continue
        label = str(item.get("isoform_label") or "").strip()
        if label and label not in statuses:
            statuses[label] = "pending"

    unresolved = structured_goal.get("unresolved_isoforms")
    unresolved_details = (
        structured_goal.get("unresolved_isoform_details")
        if isinstance(structured_goal.get("unresolved_isoform_details"), dict)
        else {}
    )
    unresolved_labels: Set[str] = set()
    if isinstance(unresolved, dict):
        unresolved_labels.update(str(label).strip() for label in unresolved.keys() if str(label).strip())
        unresolved_details = {**unresolved, **unresolved_details}
    elif isinstance(unresolved, list):
        unresolved_labels.update(str(label).strip() for label in unresolved if str(label).strip())
    for label in unresolved_details.keys():
        label_text = str(label or "").strip()
        if label_text:
            unresolved_labels.add(label_text)
    for label in unresolved_labels:
        if statuses.get(label) == "resolved":
            continue
        detail = str(unresolved_details.get(label) or "").strip().lower()
        statuses[label] = "skipped" if "skip" in detail or "omit" in detail else "unresolved"

    confirmations = (
        structured_goal.get("isoform_transcript_confirmations")
        if isinstance(structured_goal.get("isoform_transcript_confirmations"), list)
        else []
    )
    for item in confirmations:
        if not isinstance(item, dict):
            continue
        label = str(item.get("isoform_label") or "").strip()
        if not label or statuses.get(label) == "resolved":
            continue
        decision = str(item.get("decision") or "").strip().lower()
        if decision in {"skip", "omit"}:
            statuses[label] = "skipped"
        elif decision == "upload":
            statuses[label] = "unresolved"
        elif decision in {"accept", "user_selected", "delegate"} and (
            item.get("transcript_id") or item.get("suggested_transcript_id")
        ):
            statuses.setdefault(label, "pending")

    has_context = bool(
        isoform_transcripts
        or pending_items
        or unresolved
        or unresolved_details
        or confirmations
    )
    return statuses, has_context


def _splice_switch_gapmer_support_policy(
    structured_goal: Optional[Dict[str, Any]],
    raw_programs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    policy = _splice_modulation_isoform_conversion_policy(structured_goal, raw_programs)
    support = {
        "enabled": False,
        "priority": str(policy.get("priority") or ""),
        "mechanism_specified": bool(policy.get("mechanism_specified")),
        "objective_count": int(policy.get("objective_count") or 0),
        "target_isoforms": [],
        "omitted_target_isoforms": [],
        "reason": "",
    }
    if not policy.get("enabled"):
        support["reason"] = "not_isoform_conversion"
        return support
    explicit_gapmer_programs = [
        program
        for program in (raw_programs if isinstance(raw_programs, list) else [])
        if isinstance(program, dict)
        and _program_modality(program) == "gapmer"
        and str(program.get("selection_source") or "").strip().lower() != "splice_switching_pathogenic_isoform"
    ]
    if not explicit_gapmer_programs:
        support["reason"] = "gapmer_not_requested"
        return support
    targets = _splice_switching_gapmer_targets(structured_goal, require_direct_signal=True)
    if not targets:
        support["reason"] = "no_explicit_direct_decrease_targets"
        return support
    statuses, has_resolution_context = _isoform_resolution_status_by_label(structured_goal)
    eligible_targets: List[Dict[str, Any]] = []
    omitted: List[Dict[str, str]] = []
    for target in targets:
        label = str(target.get("isoform_label") or "").strip()
        status = statuses.get(label, "unknown")
        if status == "resolved" or not has_resolution_context:
            eligible_targets.append(target)
        else:
            omitted.append({"isoform_label": label, "status": status})
    if not eligible_targets:
        support["reason"] = "target_isoform_unresolved_or_skipped"
        support["omitted_target_isoforms"] = omitted
        return support
    support["enabled"] = True
    support["target_isoforms"] = [
        str(target.get("isoform_label") or "").strip()
        for target in eligible_targets
        if str(target.get("isoform_label") or "").strip()
    ]
    support["omitted_target_isoforms"] = omitted
    support["reason"] = "splice_switching_support"
    return support


def _effective_gapmer_design_programs(structured_goal: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    programs = _design_programs(structured_goal, "gapmer")
    if not programs:
        return []
    support_policy = _splice_switch_gapmer_support_policy(structured_goal, _design_programs(structured_goal))
    allowed_targets = {
        str(label).strip()
        for label in support_policy.get("target_isoforms") or []
        if str(label).strip()
    }
    effective: List[Dict[str, Any]] = []
    for program in programs:
        if not isinstance(program, dict):
            continue
        selection_source = str(program.get("selection_source") or "").strip().lower()
        if selection_source == "splice_switching_pathogenic_isoform":
            isoform_label = str(program.get("isoform_label") or "").strip()
            if not support_policy.get("enabled"):
                continue
            if allowed_targets and isoform_label and isoform_label not in allowed_targets:
                continue
        effective.append(program)
    return effective


def _program_is_conditional_gapmer_fallback(program: Any) -> bool:
    if not isinstance(program, dict) or _program_modality(program) != "gapmer":
        return False
    execution_policy = (
        program.get("execution_policy")
        if isinstance(program.get("execution_policy"), dict)
        else {}
    )
    if str(execution_policy.get("role") or "").strip().lower() == "primary":
        return False
    if (
        str(execution_policy.get("role") or "").strip().lower() == "fallback"
        and str(execution_policy.get("activation_condition") or "")
        .strip()
        .lower()
        == "no_viable_primary_routes"
    ):
        return True
    text = " ".join(
        str(program.get(key) or "")
        for key in (
            "program_id",
            "label",
            "objective",
            "notes",
            "success_criteria_notes",
            "selection_source",
            "fallback_condition",
        )
    ).lower()
    if re.search(r"(?:^|[^a-z])fallback(?:[^a-z]|$)", text):
        return True
    # A lower priority alone does not make an explicitly requested program optional.
    return bool(re.search(r"\bif\b", text) and "splice" in text and "viable" in text)


def _routing_policy_from_goal(
    structured_goal: Optional[Dict[str, Any]],
    route_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Project declared program control flow into a canonical routing policy."""

    programs = _design_programs(structured_goal)
    if not programs:
        return {}
    primary_program: Optional[Dict[str, Any]] = None
    fallback_program: Optional[Dict[str, Any]] = None
    for program in programs:
        if not isinstance(program, dict):
            continue
        execution_policy = (
            program.get("execution_policy")
            if isinstance(program.get("execution_policy"), dict)
            else {}
        )
        role = str(execution_policy.get("role") or "").strip().lower()
        activation_condition = str(
            execution_policy.get("activation_condition") or ""
        ).strip().lower()
        if role == "primary" and primary_program is None:
            primary_program = program
        elif (
            role == "fallback"
            and activation_condition == "no_viable_primary_routes"
            and fallback_program is None
        ):
            fallback_program = program

    if primary_program is None:
        primary_program = next(
            (
                program
                for program in programs
                if isinstance(program, dict)
                and not _program_is_conditional_gapmer_fallback(program)
            ),
            None,
        )
    if fallback_program is None:
        fallback_program = next(
            (
                program
                for program in programs
                if _program_is_conditional_gapmer_fallback(program)
            ),
            None,
        )

    primary_modality = _program_modality(primary_program)
    if not primary_modality:
        return {}
    policy: Dict[str, Any] = {"primary_modality": primary_modality}
    fallback_modality = _program_modality(fallback_program)
    if fallback_modality:
        viability = primary_viability(route_summary)
        policy["conditional_fallback"] = {
            "modality": fallback_modality,
            "activation_condition": "no_viable_primary_routes",
            "activated": viability is False,
            "activation_reason": {
                None: "primary_viability_unresolved",
                True: "viable_primary_routes_available",
                False: "no_viable_primary_routes",
            }[viability],
        }
    return policy


def _gapmer_programs_are_conditional_fallback_only(structured_goal: Optional[Dict[str, Any]]) -> bool:
    programs = _effective_gapmer_design_programs(structured_goal)
    return bool(programs) and all(_program_is_conditional_gapmer_fallback(program) for program in programs)


def _gapmer_work_required(goal: Dict[str, Any], routing: Any) -> bool:
    """Use the same declared modalities and routing evidence in planning and reporting."""
    if _coerce_bool((goal.get("junction_gapmers") or {}).get("enabled")) is True:
        return True
    steric = bool(_design_programs(goal, "steric"))
    programs = _effective_gapmer_design_programs(goal)
    if programs:
        if (steric or _has_splice_objective_signal(goal)) and all(
            _program_is_conditional_gapmer_fallback(program) for program in programs
        ):
            return primary_viability(routing) is False
        return True
    if _splice_switch_gapmer_support_policy(goal, _design_programs(goal)).get("enabled"):
        return True
    # Knockdown describes an outcome. Only legacy requests without a declared
    # modality need it to infer the kind of work to schedule.
    return not steric and str(goal.get("intent") or "").strip().lower() == "knockdown"


def _synthesize_splice_switch_gapmer_programs(
    structured_goal: Optional[Dict[str, Any]],
    raw_programs: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    from . import chemistry as chemistry_profiles, gapmer_evidence
    plan = {
        "enabled": False,
        "synthesized_program_count": 0,
        "target_isoforms": [],
        "reason": "",
    }
    if not isinstance(structured_goal, dict):
        return [], plan

    policy = _splice_switch_gapmer_support_policy(
        structured_goal,
        raw_programs if isinstance(raw_programs, list) else None,
    )
    if not policy.get("enabled"):
        plan["reason"] = str(policy.get("reason") or "not_isoform_conversion")
        if policy.get("omitted_target_isoforms"):
            plan["omitted_target_isoforms"] = deepcopy(policy.get("omitted_target_isoforms"))
        return [], plan

    targets = _splice_switching_gapmer_targets(structured_goal, require_direct_signal=True)
    if not targets:
        plan["reason"] = "no_explicit_direct_decrease_targets"
        return [], plan
    allowed_targets = {
        str(label).strip()
        for label in policy.get("target_isoforms") or []
        if str(label).strip()
    }
    if policy.get("omitted_target_isoforms"):
        plan["omitted_target_isoforms"] = deepcopy(policy.get("omitted_target_isoforms"))
    targets = [
        target
        for target in targets
        if str(target.get("isoform_label") or "").strip() in allowed_targets
    ]
    if not targets:
        plan["reason"] = str(policy.get("reason") or "target_isoform_unresolved_or_skipped")
        return [], plan

    beneficial_labels: List[str] = []
    for objective in structured_goal.get("splice_isoform_objectives") or []:
        if not isinstance(objective, dict):
            continue
        isoform_label = str(
            objective.get("isoform_label")
            or objective.get("transcript_label")
            or objective.get("transcript_id")
            or ""
        ).strip()
        if not isoform_label:
            continue
        direction = _normalize_isoform_objective_direction(
            objective.get("desired_abundance") or objective.get("direction") or objective.get("goal")
        )
        role = _normalize_isoform_objective_role(objective.get("role"))
        if direction == "increase" or role == "beneficial":
            beneficial_labels.append(isoform_label)

    reference_catalog = structured_goal.get("isoform_transcripts")
    if not isinstance(reference_catalog, dict):
        reference_catalog = {}
    reference_resolver = getattr(runtime_services._goal_runtime_module(), "_declared_reference_isoform_labels", None)

    def target_identity(*references: Any) -> Optional[Tuple[str, str]]:
        declared = {str(value).strip().casefold() for value in references if str(value or "").strip()}
        matches = reference_resolver(reference_catalog, *references) if callable(reference_resolver) else set()
        if len(matches) == 1:
            return ("resolved", str(next(iter(matches))))
        if not matches and len(declared) == 1:
            return ("declared", next(iter(declared)))
        return None  # Conflicting or ambiguous references cannot establish equivalence.

    existing_targets: Set[Tuple[str, str]] = set()
    for program in raw_programs if isinstance(raw_programs, list) else []:
        if not isinstance(program, dict) or _program_modality(program) != "gapmer":
            continue
        identity = target_identity(program.get("isoform_label"), program.get("transcript_id"))
        if identity is not None:
            existing_targets.add(identity)
        # An explicitly requested cohort already provides knockdown support
        # for each verified member. Do not synthesize duplicate member jobs.
        if gapmer_evidence._gapmer_program_declares_cohort(program):
            for reference in program.get("transcript_ids") or []:
                member = target_identity(reference)
                if member is not None:
                    existing_targets.add(member)

    synthesized: List[Dict[str, Any]] = []
    for idx, target in enumerate(targets, start=1):
        isoform_label = str(target.get("isoform_label") or "").strip()
        if not isoform_label or target_identity(isoform_label) in existing_targets:
            continue
        beneficial_summary = ", ".join(beneficial_labels[:3])
        if len(beneficial_labels) > 3:
            beneficial_summary = f"{beneficial_summary} +{len(beneficial_labels) - 3} more"
        note_bits = [
            "Synthesized gapmer support for splice switching.",
            "Rank target-specific tiles while retaining the requested protection constraints for other isoforms.",
        ]
        if beneficial_summary:
            note_bits.append(f"Isoforms requested for protection: {beneficial_summary}.")
        rationale = str(target.get("rationale") or "").strip()
        if rationale:
            note_bits.append(f"Objective rationale: {rationale}.")
        inherited_chemistry = structured_goal.get("chemistry")
        chemistry_policy = structured_goal.get("chemistry_policy")
        if chemistry_policy == "leave_unspecified":
            derived_chemistry = "unspecified"
        elif not inherited_chemistry or chemistry_profiles._chemistry_platform(chemistry_profiles._canonicalize_chemistry_payload(inherited_chemistry)) == "steric_blocker":
            derived_chemistry = "gapmer"
        else:
            # Preserve an explicit compatible architecture or unresolved input
            # for normal chemistry resolution; do not replace it with a default.
            derived_chemistry = deepcopy(inherited_chemistry)
        synthesized.append(
            {
                "program_id": f"gapmer_pathogenic_isoform_{idx:02d}",
                "label": f"Gapmer knockdown of {isoform_label}",
                "modality": "gapmer",
                "intent": "knockdown",
                "objective": f"Gapmer tiling across the transcript requested for reduction: {isoform_label}",
                "isoform_label": isoform_label,
                "run_splice_eval": False,
                "run_splice_router": False,
                "gapmer_uniqueness_mode": "pathogenic_preferred",
                "gapmer_target_role": explicit_biological_role(target.get("role")),
                "chemistry": derived_chemistry,
                "chemistry_policy": "leave_unspecified" if chemistry_policy == "leave_unspecified" else "select",
                "notes": " ".join(bit for bit in note_bits if bit),
                "selection_source": "splice_switching_pathogenic_isoform",
                "priority": "secondary",
            }
        )

    plan["enabled"] = True
    plan["synthesized_program_count"] = len(synthesized)
    plan["target_isoforms"] = [str(target.get("isoform_label") or "") for target in targets if str(target.get("isoform_label") or "").strip()]
    plan["reason"] = "splice_switching_support"
    if policy.get("priority"):
        plan["steric_priority"] = policy.get("priority")
    return synthesized, plan


def _ensure_splice_switch_gapmer_programs(
    structured_goal: Optional[Dict[str, Any]],
    final_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not isinstance(structured_goal, dict):
        return {}
    raw_programs = (
        deepcopy(structured_goal.get("design_programs"))
        if isinstance(structured_goal.get("design_programs"), list)
        else []
    )
    base_programs = [
        dict(program)
        for program in raw_programs
        if isinstance(program, dict)
        and str(program.get("selection_source") or "").strip().lower() != "splice_switching_pathogenic_isoform"
    ]
    synthesized, plan = _synthesize_splice_switch_gapmer_programs(structured_goal, base_programs)
    updated_programs = base_programs + synthesized
    removed_synthetic = len(updated_programs) != len(raw_programs)
    if synthesized or removed_synthetic:
        structured_goal["design_programs"] = updated_programs
        if isinstance(final_payload, dict):
            final_payload["design_programs"] = deepcopy(updated_programs)
    if isinstance(final_payload, dict):
        if plan.get("enabled") or plan.get("reason") == "target_isoform_unresolved_or_skipped":
            final_payload["splice_switch_gapmer_plan"] = deepcopy(plan)
        else:
            final_payload.pop("splice_switch_gapmer_plan", None)
    if plan.get("enabled") or plan.get("reason") == "target_isoform_unresolved_or_skipped":
        structured_goal["splice_switch_gapmer_plan"] = deepcopy(plan)
    else:
        structured_goal.pop("splice_switch_gapmer_plan", None)
    return plan


def _program_is_exploratory_steric(program: Optional[Dict[str, Any]]) -> bool:
    if _program_modality(program) != "steric":
        return False
    policy = _normalize_steric_targeting_policy(
        (program or {}).get("targeting_policy") or (program or {}).get("steric_targeting_policy")
    )
    return policy in {"default_exploratory", "exploratory_derived"}


def _synthesize_top_level_explicit_steric_program(
    structured_goal: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    from . import jobs as design_jobs, stage as stage_control
    if not isinstance(structured_goal, dict):
        return None
    explicit_targets = (
        deepcopy(structured_goal.get("explicit_splice_targets"))
        if isinstance(structured_goal.get("explicit_splice_targets"), list)
        else []
    )
    target_region = stage_control._normalize_target_region(structured_goal.get("target_region"))
    if not explicit_targets and not target_region:
        return None

    label = str(
        structured_goal.get("target_context")
        or structured_goal.get("objective")
        or structured_goal.get("gene_symbol")
        or "User-specified steric splice modulation"
    ).strip() or "User-specified steric splice modulation"
    objective = "User-specified steric splice-modulation target"
    if target_region:
        objective = f"User-specified steric splice-modulation target in {target_region}"
    elif explicit_targets:
        objective = "User-specified steric splice-modulation target from explicit splice targets"

    program: Dict[str, Any] = {
        "program_id": "steric_explicit_primary",
        "label": label,
        "modality": "steric",
        "intent": str(structured_goal.get("intent") or "splice_modulation").strip().lower() or "splice_modulation",
        "objective": objective,
        "targeting_policy": "explicit_user_region",
        "run_splice_eval": design_jobs._design_request_requires_splice_eval(None, fallback_goal=structured_goal),
        "run_splice_router": design_jobs._design_request_requires_splice_router(None, fallback_goal=structured_goal),
        "notes": "Synthesized from top-level explicit steric targeting so exploratory splice windows can be added without dropping the user-specified mechanism.",
    }
    if target_region:
        program["target_region"] = target_region
    if explicit_targets:
        program["explicit_splice_targets"] = explicit_targets
    for key in ("desired_effect", "exon_label", "focus_exons_only"):
        if structured_goal.get(key) not in (None, "", []):
            program[key] = deepcopy(structured_goal.get(key))
    if structured_goal.get("chemistry") not in (None, "", [], {}):
        program["chemistry"] = deepcopy(structured_goal.get("chemistry"))
    flanks = structured_goal.get("flanks")
    if isinstance(flanks, dict) and flanks:
        program["flanks"] = deepcopy(flanks)
    return program
