"""Build request contracts and reconcile requested outputs and constraints."""

import json
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    design_goals as goal_preparation, programs as program_rules, runtime as runtime_services,
    task_graph as task_dependencies,
)
from .runtime import _coerce_bool, _coerce_exon_label_int, _coerce_positive_int
from aso_agents.goal_values import has_splice_objective_signal as _has_splice_objective_signal
from aso_agents.parameter_constraints import apply_parameter_constraints_to_goal
from aso_agents.species_config import normalize_requested_species, normalize_species


def _request_contract_species_list(*values: Any) -> List[str]:
    normalized: List[str] = []
    for value in values:
        items = value if isinstance(value, list) else [value]
        for item in items:
            if item in (None, "", [], {}):
                continue
            try:
                species_key = normalize_species(item)
            except Exception:
                species_key = str(item or "").strip().lower()
            if species_key and species_key not in normalized:
                normalized.append(species_key)
    return normalized


def _request_contract_structured_species_list(*sources: Any) -> List[str]:
    normalized: List[str] = []
    for source in sources:
        if not isinstance(source, dict):
            continue
        targets = source.get("species_targets")
        if isinstance(targets, list):
            for target in targets:
                if not isinstance(target, dict):
                    continue
                species_key = normalize_requested_species(target.get("species"))
                if species_key and species_key not in normalized:
                    normalized.append(species_key)
        requirement = source.get("cross_species_requirement")
        if isinstance(requirement, dict):
            requested = requirement.get("species")
            values = requested if isinstance(requested, list) else [requested]
            for value in values:
                if value in (None, "", [], {}):
                    continue
                species_key = normalize_requested_species(value)
                if species_key and species_key not in normalized:
                    normalized.append(species_key)
    return normalized


def _request_contract_anchor_species(
    context: Dict[str, Any],
    goal: Dict[str, Any],
) -> str:
    structured_species = _request_contract_structured_species_list(goal, context)
    scalar_species = _request_contract_species_list(
        context.get("species"),
        goal.get("species"),
    )
    # The scalar field owns the primary target. A conservation list may contain
    # only secondary organisms and must never promote one to the primary target.
    if scalar_species:
        return scalar_species[0]
    return structured_species[0] if structured_species else ""


def _request_contract_goal_modality(goal: Dict[str, Any], context: Dict[str, Any]) -> str:
    programs = goal.get("design_programs") if isinstance(goal.get("design_programs"), list) else []
    for program in programs:
        modality = program_rules._program_modality(program)
        if modality in {"gapmer", "steric"}:
            return modality
    for source in (goal, context):
        modality = str(source.get("modality") or source.get("aso_type") or "").strip().lower()
        if "gapmer" in modality or "rnase" in modality:
            return "gapmer"
        if modality in {"steric", "sso", "splice_switching", "splice-switching"}:
            return "steric"
    chemistry = goal.get("chemistry") or context.get("chemistry")
    chemistry_text = json.dumps(chemistry, ensure_ascii=False).lower() if isinstance(chemistry, (dict, list)) else str(chemistry or "").lower()
    if "gapmer" in chemistry_text or "rnase" in chemistry_text or "5-10-5" in chemistry_text or "3-10-3" in chemistry_text:
        return "gapmer"
    if "steric" in chemistry_text or "sso" in chemistry_text:
        return "steric"
    intent = str(goal.get("intent") or context.get("intent") or "").strip().lower()
    if intent == "knockdown":
        return "gapmer"
    if intent == "splice_modulation":
        return "steric"
    if intent == "binding" and (goal.get("target_region") or context.get("target_region")):
        return "steric"
    return ""


def _request_contract_default_program(goal: Dict[str, Any], context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    modality = _request_contract_goal_modality(goal, context)
    if modality not in {"gapmer", "steric"}:
        return None
    gene = str(goal.get("gene_symbol") or context.get("gene_symbol") or goal.get("gene_id") or context.get("gene_id") or "target").strip()
    safe_gene = re.sub(r"[^A-Za-z0-9]+", "_", gene).strip("_").lower() or "target"
    intent = str(goal.get("intent") or ("knockdown" if modality == "gapmer" else "splice_modulation")).strip().lower()
    if intent not in {"knockdown", "splice_modulation", "binding"}:
        intent = "knockdown" if modality == "gapmer" else "splice_modulation"
    program: Dict[str, Any] = {
        "program_id": f"{modality}_{safe_gene}_default",
        "label": f"{gene} {modality} design",
        "modality": modality,
        "intent": intent,
        "objective": (
            "Tile transcript sequence with RNase H gapmer candidates for knockdown."
            if modality == "gapmer"
            else "Tile steric ASO candidates for the requested splice or binding objective."
        ),
        "selection_source": "request_contract_default_program",
    }
    for field in ("desired_effect", "exon_label", "exon_labels", "target_region", "run_splice_eval", "run_splice_router", "focus_exons_only", "flanks"):
        if goal.get(field) not in (None, "", [], {}):
            program[field] = deepcopy(goal.get(field))
    chemistry = goal.get("chemistry") or context.get("chemistry")
    if chemistry not in (None, "", [], {}):
        program["chemistry"] = deepcopy(chemistry)
    if modality == "gapmer":
        program.setdefault("run_splice_router", False)
        program.setdefault("run_splice_eval", False)
    return program


def _request_contract_exon_targets(goal: Dict[str, Any], context: Dict[str, Any]) -> List[Dict[str, Any]]:
    targets = goal_preparation._collect_structured_exon_targets(goal, context)
    normalized: List[Dict[str, Any]] = []
    seen: Set[int] = set()
    for target in targets:
        if not isinstance(target, dict):
            continue
        exon_label = _coerce_exon_label_int(target.get("exon_label"))
        if exon_label is None or exon_label in seen:
            continue
        seen.add(exon_label)
        item: Dict[str, Any] = {"exon_label": exon_label}
        desired_effect = goal_preparation._normalized_splice_effect(target.get("desired_effect"))
        if desired_effect:
            item["desired_effect"] = desired_effect
        normalized.append(item)
    return normalized


def _request_contract_program_exon_targets(
    program: Dict[str, Any],
    fallback_targets: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    explicit_exon = _coerce_exon_label_int(program.get("exon_label"))
    if explicit_exon is not None and not program.get("exon_labels"):
        # Binding constraints can mention other exons without requesting their
        # outcomes. In particular, do not split an already scoped child again.
        target = {"exon_label":explicit_exon}
        effect = goal_preparation._normalized_splice_effect(program.get("desired_effect"))
        if effect:
            target["desired_effect"] = effect
        return [target]
    program_targets = _request_contract_exon_targets(program, {})
    if program_targets:
        return program_targets
    return [deepcopy(target) for target in fallback_targets if isinstance(target, dict)]


def _request_contract_split_steric_programs_by_exon(
    programs: List[Dict[str, Any]],
    goal: Dict[str, Any],
    context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    exon_targets = _request_contract_exon_targets(goal, context)
    if not exon_targets:
        return programs

    expanded: List[Dict[str, Any]] = []
    for program in programs:
        if not isinstance(program, dict):
            continue
        program_copy = deepcopy(program)
        modality = program_rules._program_modality(program_copy) or _request_contract_goal_modality(goal, context)
        if modality != "steric" or program_copy.get("splice_event"):
            # A typed intron event is one joint objective at two flanking sites.
            # Its exon references locate those sites; they are not independent
            # exon-inclusion/skipping requests and must remain in one program.
            expanded.append(program_copy)
            continue
        targets = _request_contract_program_exon_targets(program_copy, exon_targets)
        if len(targets) <= 1:
            if targets and program_copy.get("exon_label") in (None, "", [], {}):
                target = targets[0]
                program_copy["exon_label"] = int(target["exon_label"])
                if target.get("desired_effect") and program_copy.get("desired_effect") in (None, "", [], {}):
                    program_copy["desired_effect"] = target["desired_effect"]
            expanded.append(program_copy)
            continue

        base_program_id = str(program_copy.get("program_id") or "steric_program").strip()
        base_label = str(program_copy.get("label") or program_copy.get("objective") or base_program_id).strip()
        for target in targets:
            exon_label = _coerce_exon_label_int(target.get("exon_label"))
            if exon_label is None:
                continue
            split_program = deepcopy(program_copy)
            split_program.pop("exon_labels", None)
            split_program["exon_label"] = exon_label
            split_program["focus_exons_only"] = True
            split_program["program_id"] = f"{base_program_id}_exon{exon_label}"
            split_program["label"] = f"{base_label} exon {exon_label}" if base_label else f"Steric exon {exon_label} design"
            if target.get("desired_effect"):
                split_program["desired_effect"] = target["desired_effect"]
            if str(split_program.get("objective") or "").strip():
                split_program["objective"] = f"{str(split_program.get('objective')).strip()} (exon {exon_label})"
            expanded.append(split_program)
    return expanded or programs


def _request_contract_infer_intent(
    goal: Dict[str, Any],
    context: Dict[str, Any],
    programs: List[Dict[str, Any]],
) -> str:
    if _has_splice_objective_signal(goal) or _has_splice_objective_signal(context):
        return "splice_modulation"
    for source in (goal, context):
        intent = str(source.get("intent") or source.get("design_intent") or "").strip().lower()
        if intent in {"knockdown", "splice_modulation", "binding"}:
            return intent

    program_intents = {
        str(program.get("intent") or "").strip().lower()
        for program in programs
        if isinstance(program, dict)
        and str(program.get("intent") or "").strip().lower() in {"knockdown", "splice_modulation", "binding"}
    }
    if len(program_intents) == 1:
        return next(iter(program_intents))

    modalities = {
        program_rules._program_modality(program) or _request_contract_goal_modality(goal, context)
        for program in programs
        if isinstance(program, dict)
    }
    modalities.discard("")
    if modalities == {"gapmer"}:
        return "knockdown"
    if modalities == {"steric"}:
        return "splice_modulation" if _request_contract_exon_targets(goal, context) else "binding"
    return ""


def _request_contract_cross_species_optional(goal: Dict[str, Any]) -> bool:
    constraints = goal.get("constraints") if isinstance(goal.get("constraints"), dict) else {}
    for container in (goal, constraints):
        for field in ("cross_species_requirement", "cross_species_conservation", "cross_species_exact_match"):
            value = container.get(field)
            if not isinstance(value, dict):
                continue
            required = _coerce_bool(value.get("required"))
            if required is False:
                return True
            retain = _coerce_bool(value.get("retain_only_passing"))
            if retain is False:
                return True
            mode = str(value.get("mode") or value.get("policy") or "").strip().lower().replace("-", "_").replace(" ", "_")
            if mode in {"rank_only", "priority_only", "annotate_only", "prefer", "rank_if_present"}:
                return True
            if _coerce_bool(value.get("return_nonconserved_candidates")) is True:
                return True
        for filter_entry in container.get("filters") if isinstance(container.get("filters"), list) else []:
            if not isinstance(filter_entry, dict):
                continue
            kind = str(filter_entry.get("kind") or "").strip().lower()
            if kind.startswith("cross_species") and _coerce_bool(filter_entry.get("retain_only_passing")) is False:
                return True
    return False


def _assign_unique_route_target_scopes(
    programs: List[Dict[str, Any]],
    evaluation_targets: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Copy an explicitly route-scoped target identity onto its unique program.

    ``evaluation_targets`` describe outcomes while ``design_programs`` describe
    interventions, so identities must not be paired by list position.  A
    ``route_target`` is different: its type explicitly declares a branch-local
    scope.  We can transfer its identity without semantic guessing only when
    the canonical typed fields form a mutual one-to-one match.
    """
    normalized_programs = [deepcopy(program) for program in programs]
    route_targets = [
        target
        for target in evaluation_targets
        if isinstance(target, dict)
        and str(target.get("objective_type") or "").strip().lower() == "route_target"
        and (
            str(target.get("isoform_label") or "").strip()
            or str(target.get("transcript_id") or "").strip()
        )
    ]
    if not normalized_programs or not route_targets:
        return normalized_programs

    discriminator_fields = (
        "desired_delta",
        "desired_effect",
        "exon_label",
        "site_kind",
    )

    def _normalized_scope_value(field: str, value: Any) -> Any:
        if field == "exon_label":
            return _coerce_exon_label_int(value)
        return str(value or "").strip().lower()

    def _compatible(program: Dict[str, Any], target: Dict[str, Any]) -> bool:
        matched = 0
        for field in discriminator_fields:
            program_value = _normalized_scope_value(field, program.get(field))
            target_value = _normalized_scope_value(field, target.get(field))
            if program_value in (None, "") or target_value in (None, ""):
                continue
            if program_value != target_value:
                return False
            matched += 1
        return matched > 0

    program_matches: Dict[int, List[int]] = {}
    target_matches: Dict[int, List[int]] = {}
    for program_index, program in enumerate(normalized_programs):
        if not isinstance(program, dict):
            continue
        if str(program.get("isoform_label") or "").strip() or str(
            program.get("transcript_id") or ""
        ).strip():
            continue
        for target_index, target in enumerate(route_targets):
            if not _compatible(program, target):
                continue
            program_matches.setdefault(program_index, []).append(target_index)
            target_matches.setdefault(target_index, []).append(program_index)

    for program_index, target_indices in program_matches.items():
        if len(target_indices) != 1:
            continue
        target_index = target_indices[0]
        if len(target_matches.get(target_index, [])) != 1:
            continue
        target = route_targets[target_index]
        for field in ("isoform_label", "transcript_id"):
            value = target.get(field)
            if value not in (None, "", [], {}):
                normalized_programs[program_index][field] = deepcopy(value)
    return normalized_programs


def _coalesce_global_splice_window_programs(
    programs: List[Dict[str, Any]], goal: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Keep overlapping windows for one objective in one global candidate pool.

    Intake can incorrectly turn a global N-molecule panel into N programs on
    overlapping slices of the same splice region. A short final slice then
    cannot hold a full-length ASO, although the union can. Only coalesce
    exact same-objective, same-site programs with no explicit per-site count.
    Distinct mechanisms, sites, or disjoint target regions remain separate.
    """
    global_limit = _coerce_positive_int(goal.get("candidate_limit"))
    if not global_limit or _coerce_positive_int(goal.get("candidate_limit_per_site")):
        return programs
    groups: Dict[Tuple[Any, ...], List[Tuple[int, Dict[str, Any], Dict[str, Any]]]] = {}
    for index, program in enumerate(programs):
        if not isinstance(program, dict) or program_rules._program_modality(program) != "steric":
            continue
        if _coerce_positive_int(program.get("candidate_limit")) not in (None, global_limit):
            continue
        constraints = program.get("region_constraints")
        if not isinstance(constraints, list) or len(constraints) != 1 or not isinstance(constraints[0], dict):
            continue
        constraint = constraints[0]
        window = constraint.get("splice_relative_window")
        if (constraint.get("source_type") != "splice_relative_window"
                or constraint.get("operator") != "union"
                or constraint.get("aso_overlap_requirement") != "full_containment"
                or not isinstance(window, dict)):
            continue
        start = _coerce_positive_int(window.get("relative_start_nt"))
        end = _coerce_positive_int(window.get("relative_end_nt"))
        if start is None or end is None or end < start:
            continue
        key = (
            program.get("objective"), program.get("desired_effect"), program.get("desired_delta"),
            program.get("intent"), program.get("site_kind"), program.get("site_context"),
            program.get("exon_label"), program.get("targeting_policy"),
            program.get("length"), program.get("chemistry"),
            constraint.get("coordinate_space"), constraint.get("exon_label"),
            window.get("reference_transcript_id"), window.get("exon_label"), window.get("anchor_site"),
        )
        groups.setdefault(key, []).append((index, program, constraint))
    replacements: Dict[int, Dict[str, Any]] = {}
    removed: Set[int] = set()
    for entries in groups.values():
        if len(entries) < 2:
            continue
        spans = sorted((int(item[2]["splice_relative_window"]["relative_start_nt"]),
                        int(item[2]["splice_relative_window"]["relative_end_nt"])) for item in entries)
        if any(right_start > left_end + 1 for (_, left_end), (right_start, _) in zip(spans, spans[1:])):
            continue
        first_index, first_program, first_constraint = entries[0]
        merged = deepcopy(first_program)
        union = deepcopy(first_constraint)
        union["splice_relative_window"] = deepcopy(first_constraint["splice_relative_window"])
        union["splice_relative_window"]["relative_start_nt"] = min(start for start, _ in spans)
        union["splice_relative_window"]["relative_end_nt"] = max(end for _, end in spans)
        merged["region_constraints"] = [union]
        merged["label"] = str(merged.get("objective") or merged.get("label") or "splice target region")
        merged["candidate_limit"] = global_limit
        merged["coalesced_window_provenance"] = [
            {"constraint_id": constraint.get("constraint_id"),
             "relative_start_nt": constraint["splice_relative_window"]["relative_start_nt"],
             "relative_end_nt": constraint["splice_relative_window"]["relative_end_nt"]}
            for _, _, constraint in entries
        ]
        replacements[first_index] = merged
        removed.update(index for index, _, _ in entries[1:])
    if not replacements:
        return programs
    goal.pop("min_asos_per_site", None)  # invalid without an explicit per-site count
    return [replacements.get(index, program) for index, program in enumerate(programs) if index not in removed]


def _finalize_design_task_contract(task: Dict[str, Any], default_context: Dict[str, Any]) -> Dict[str, Any]:
    task_copy = deepcopy(task)
    if task_dependencies._normalize_task_type_value(task_copy.get("task_type")) != "design_new_asos":
        return task_copy
    context = task_copy.get("context") if isinstance(task_copy.get("context"), dict) else {}
    context = deepcopy(context)
    inherited = default_context if isinstance(default_context, dict) else {}
    for field in task_dependencies._DESIGN_TASK_INHERITED_CONTEXT_FIELDS:
        if context.get(field) in (None, "", [], {}) and inherited.get(field) not in (None, "", [], {}):
            context[field] = deepcopy(inherited.get(field))

    goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    goal = deepcopy(goal)
    for field in task_dependencies._DESIGN_TASK_INHERITED_CONTEXT_FIELDS:
        value = context.get(field)
        if value not in (None, "", [], {}) and goal.get(field) in (None, "", [], {}):
            goal[field] = deepcopy(value)
    from ..species_targets import anchor_conflict, scope_contract_errors
    invalid_anchor = anchor_conflict(context, goal) or "species" in scope_contract_errors(goal)
    anchor_species = None if invalid_anchor else _request_contract_anchor_species(context, goal)
    if anchor_species:
        context["species"] = anchor_species
        goal["species"] = anchor_species
    structured_species = _request_contract_structured_species_list(goal, context)
    if structured_species:
        if anchor_species and anchor_species not in structured_species:
            structured_species.insert(0, anchor_species)
        requirement = goal.get("cross_species_requirement")
        if isinstance(requirement, dict):
            requirement = deepcopy(requirement)
            requirement["species"] = structured_species
            goal["cross_species_requirement"] = requirement
        targets = goal.get("species_targets")
        if not isinstance(targets, list) or not targets:
            gene_symbol = str(goal.get("gene_symbol") or context.get("gene_symbol") or "").strip()
            goal["species_targets"] = [
                {
                    **({"gene_symbol": gene_symbol} if gene_symbol else {}),
                    "species": species_key,
                }
                for species_key in structured_species
            ]
        elif anchor_species and not any(
            isinstance(target, dict) and target.get("species")
            and normalize_requested_species(target["species"]) == anchor_species
            for target in targets
        ):
            gene_symbol = str(goal.get("gene_symbol") or context.get("gene_symbol") or "").strip()
            goal["species_targets"] = [
                {**({"gene_symbol": gene_symbol} if gene_symbol else {}), "species": anchor_species},
                *deepcopy(targets),
            ]

    if str(goal.get("target_context") or "").strip():
        expression_settings = goal.get("off_target_expression")
        if not isinstance(expression_settings, dict):
            expression_settings = {}
        expression_settings.setdefault("target_context", str(goal.get("target_context") or "").strip())
        goal["off_target_expression"] = expression_settings

    evaluation_targets = goal_preparation._normalize_evaluation_targets(
        goal.get("evaluation_targets") or context.get("evaluation_targets")
    )
    if evaluation_targets:
        goal["evaluation_targets"] = deepcopy(evaluation_targets)
        goal_preparation._apply_structured_exon_targets_to_goal(goal, evaluation_targets, force_focus=True)
    context.pop("evaluation_targets", None)
    normalized_isoform_objectives = goal_preparation._normalized_design_objective_preseed(goal).get("splice_isoform_objectives")
    if isinstance(normalized_isoform_objectives, list) and normalized_isoform_objectives:
        goal["splice_isoform_objectives"] = deepcopy(normalized_isoform_objectives)
    context.pop("splice_isoform_objectives", None)
    exon_targets = _request_contract_exon_targets(goal, context)
    if exon_targets:
        goal_preparation._apply_structured_exon_targets_to_goal(goal, exon_targets, force_focus=True)

    programs = [deepcopy(program) for program in goal.get("design_programs") if isinstance(program, dict)] if isinstance(goal.get("design_programs"), list) else []
    if not programs:
        default_program = _request_contract_default_program(goal, context)
        if default_program:
            programs = [default_program]
    if programs:
        programs = _request_contract_split_steric_programs_by_exon(programs, goal, context)
        programs = _coalesce_global_splice_window_programs(programs, goal)
        programs = _assign_unique_route_target_scopes(programs, evaluation_targets)
    if programs and len(exon_targets) == 1:
        exon_label = _coerce_exon_label_int(exon_targets[0].get("exon_label"))
        if exon_label is not None:
            for program in programs:
                if not isinstance(program, dict):
                    continue
                if program.get("exon_label") in (None, "", [], {}):
                    program["exon_label"] = exon_label
                if program.get("focus_exons_only") in (None, "", [], {}):
                    program["focus_exons_only"] = True
    if not str(goal.get("intent") or "").strip():
        inferred_intent = _request_contract_infer_intent(goal, context, programs)
        if inferred_intent:
            goal["intent"] = inferred_intent
    if programs:
        normalized_programs: List[Dict[str, Any]] = []
        seen_program_ids: Set[str] = set()
        for idx, program in enumerate(programs, start=1):
            program_copy = deepcopy(program)
            modality = program_rules._program_modality(program_copy) or _request_contract_goal_modality(goal, context)
            if modality:
                program_copy["modality"] = modality
            program_id = str(program_copy.get("program_id") or "").strip()
            if not program_id:
                gene_part = re.sub(r"[^A-Za-z0-9]+", "_", str(goal.get("gene_symbol") or context.get("gene_symbol") or "target")).strip("_").lower() or "target"
                program_id = f"{modality or 'program'}_{gene_part}_{idx:02d}"
            if program_id in seen_program_ids:
                program_id = f"{program_id}_{idx:02d}"
            seen_program_ids.add(program_id)
            program_copy["program_id"] = program_id
            if not str(program_copy.get("label") or "").strip():
                program_copy["label"] = str(program_copy.get("objective") or program_id).strip()
            if goal.get("intent") and program_copy.get("intent") in (None, "", [], {}):
                program_copy["intent"] = goal["intent"]
            for field in ("candidate_limit", "target_context"):
                if goal.get(field) not in (None, "", [], {}) and program_copy.get(field) in (None, "", [], {}):
                    program_copy[field] = deepcopy(goal.get(field))
            normalized_programs.append(program_copy)
        goal["design_programs"] = normalized_programs

    context["structured_goal"] = goal
    task_copy["context"] = context
    return task_copy


def _finalize_request_envelope_contract(request_envelope: Dict[str, Any]) -> Dict[str, Any]:
    envelope = deepcopy(request_envelope) if isinstance(request_envelope, dict) else {}
    default_context = envelope.get("default_context") if isinstance(envelope.get("default_context"), dict) else {}
    tasks = envelope.get("tasks") if isinstance(envelope.get("tasks"), list) else []
    finalized_tasks: List[Dict[str, Any]] = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        finalized_tasks.append(_finalize_design_task_contract(task, default_context))
    if finalized_tasks:
        envelope["tasks"] = finalized_tasks
    return envelope


def _normalize_request_dependencies(
    raw_value: Any,
    valid_task_ids: Set[str],
    tasks: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, str]]:
    dependencies = raw_value if isinstance(raw_value, list) else []
    normalized: List[Dict[str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    task_items = tasks if isinstance(tasks, list) else []
    for task in task_items:
        if not isinstance(task, dict):
            continue
        downstream = str(task.get("task_id") or "").strip()
        if downstream not in valid_task_ids:
            continue
        for upstream in task_dependencies._task_depends_on(task):
            if upstream not in valid_task_ids:
                continue
            key = (upstream, downstream)
            if key in seen:
                continue
            seen.add(key)
            normalized.append({"upstream_task_id": upstream, "downstream_task_id": downstream})
    for item in dependencies:
        if not isinstance(item, dict):
            continue
        upstream = str(
            item.get("upstream_task_id")
            or item.get("from")
            or item.get("source")
            or ""
        ).strip()
        downstream = str(
            item.get("downstream_task_id")
            or item.get("to")
            or item.get("target")
            or ""
        ).strip()
        if not upstream or not downstream:
            continue
        if upstream not in valid_task_ids or downstream not in valid_task_ids:
            continue
        key = (upstream, downstream)
        if key in seen:
            continue
        seen.add(key)
        normalized.append({"upstream_task_id": upstream, "downstream_task_id": downstream})
    task_order = [
        str(task.get("task_id") or "").strip()
        for task in task_items
        if isinstance(task, dict) and str(task.get("task_id") or "").strip()
    ]
    if not task_order:
        task_order = sorted(valid_task_ids)
    return task_dependencies._prune_dependency_cycles(normalized, task_order)


def _normalize_final_outputs(raw_value: Any, primary_task_id: str) -> List[Dict[str, Any]]:
    outputs = raw_value if isinstance(raw_value, list) else []
    normalized: List[Dict[str, Any]] = []
    for item in outputs:
        if isinstance(item, dict):
            kind = str(item.get("kind") or item.get("name") or "").strip()
            if not kind:
                continue
            normalized.append(
                {
                    "kind": kind,
                    "task_id": str(item.get("task_id") or primary_task_id or "").strip() or primary_task_id,
                    "label": str(item.get("label") or "").strip() or None,
                    **{key: item[key] for key in ("path", "format") if item.get(key)},
                    **({"source_artifact": item["source_artifact"]} if "source_artifact" in item else {}),
                    **({"source_scope": deepcopy(item["source_scope"])} if item.get("source_scope") else {}),
                }
            )
        else:
            kind = str(item or "").strip()
            if kind:
                normalized.append({"kind": kind, "task_id": primary_task_id})
    if normalized:
        return normalized
    return [
        {
            "kind": "design_report",
            "task_id": primary_task_id,
            "label": None,
        },
        {
            "kind": "report_markdown",
            "task_id": primary_task_id,
            "label": None,
        },
        {
            "kind": "report_html",
            "task_id": primary_task_id,
            "label": None,
        },
    ]


def _merged_task_id_aliases(tasks: Any) -> Dict[str, str]:
    aliases: Dict[str, str] = {}
    for task in tasks if isinstance(tasks, list) else []:
        if not isinstance(task, dict):
            continue
        task_id = str(task.get("task_id") or "").strip()
        if not task_id:
            continue
        aliases[task_id] = task_id
        for source_task_id in task.get("merged_from_task_ids") or []:
            source_id = str(source_task_id or "").strip()
            if source_id:
                aliases[source_id] = task_id
    return aliases


def _remap_merged_final_output_task_ids(
    final_outputs: List[Dict[str, Any]],
    tasks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    aliases = _merged_task_id_aliases(tasks)
    remapped: List[Dict[str, Any]] = []
    for output in final_outputs:
        if not isinstance(output, dict):
            continue
        output_copy = deepcopy(output)
        task_id = str(output_copy.get("task_id") or "").strip()
        if task_id in aliases:
            output_copy["task_id"] = aliases[task_id]
        remapped.append(output_copy)
    return remapped


def _task_scoped_final_outputs(
    raw_value: Any,
    task: Dict[str, Any],
) -> List[Dict[str, Any]]:
    task_id = str(task.get("task_id") or "").strip()
    aliases = {
        source_id
        for source_id, destination_id in _merged_task_id_aliases([task]).items()
        if destination_id == task_id
    }
    selected: List[Any] = []
    for output in raw_value if isinstance(raw_value, list) else []:
        if not isinstance(output, dict):
            selected.append(deepcopy(output))
            continue
        referenced_task_id = str(output.get("task_id") or "").strip()
        if referenced_task_id and referenced_task_id not in aliases:
            continue
        output_copy = deepcopy(output)
        output_copy["task_id"] = task_id
        selected.append(output_copy)
    return _normalize_final_outputs(selected, task_id)


def _normalize_request_assumptions(raw_value: Any) -> List[str]:
    normalized = task_dependencies._normalize_text_list(raw_value)
    if normalized:
        return normalized
    return [
        "Single design requests use the standard in-run design pipeline, while composite or multi-design requests execute design_new_asos tasks as isolated child runs under the request workbench.",
    ]


def _default_response_mode_for_tasks(tasks: List[Dict[str, Any]]) -> str:
    task_types = task_dependencies._request_task_type_set(tasks)
    if len(task_types) > 1 or "build_composite_report" in task_types:
        return "composite"
    if "answer_question" in task_types:
        return "answer"
    if task_types.intersection(
        {
            "analyze_artifact",
            "evaluate_existing_aso_set",
            "compare_aso_sets",
            "trace_filter_decisions",
            "sandbox_analysis",
        }
    ):
        return "analysis"
    return "report"


def _default_workflow_name_for_tasks(
    workflow_name: Any,
    tasks: List[Dict[str, Any]],
    request_mode: str,
) -> str:
    raw = str(workflow_name or "").strip()
    task_types = task_dependencies._request_task_type_set(tasks)
    if request_mode == "composite" and (
        len(task_types) > 1 or "build_composite_report" in task_types
    ):
        return "composite_workflow"
    if request_mode != "composite" and raw == "composite_workflow":
        raw = ""
    return raw or (str(tasks[0].get("task_type") or "").strip() if tasks else "") or "design_new_asos"


def _build_request_envelope(
    *,
    request_text: str,
    request_id: str,
    structured_goal: Optional[Dict[str, Any]],
    raw_envelope: Optional[Dict[str, Any]] = None,
    finalize_design_contract: bool = True,
    apply_runtime_projections: Optional[bool] = None,
) -> Dict[str, Any]:
    deterministic_artifact_envelope = task_dependencies._deterministic_artifact_analysis_envelope(
        request_text=request_text,
        request_id=request_id,
        raw_envelope=raw_envelope,
    )
    if deterministic_artifact_envelope:
        return _finalize_request_envelope_contract(deterministic_artifact_envelope)

    envelope = dict(raw_envelope) if isinstance(raw_envelope, dict) else {}
    goal_copy = deepcopy(structured_goal) if isinstance(structured_goal, dict) else {}
    default_context = task_dependencies._normalize_default_request_context(envelope, goal_copy)
    tasks = task_dependencies._normalize_request_tasks(envelope.get("tasks"), goal_copy, default_context)
    task_ids = {
        str(task.get("task_id") or "").strip()
        for task in tasks
        if isinstance(task, dict) and str(task.get("task_id") or "").strip()
    }
    primary_task_id = str(tasks[0].get("task_id") or "").strip() if tasks else ""
    response_mode_raw = str(envelope.get("response_mode") or "").strip()
    request_mode = "composite" if len(tasks) > 1 else "single_task"
    workflow_name = _default_workflow_name_for_tasks(envelope.get("workflow_name"), tasks, request_mode)
    workflow_stage_order = task_dependencies._normalize_workflow_stage_order(envelope.get("workflow_stage_order"), workflow_name)
    task_types = task_dependencies._request_task_type_set(tasks)
    if len(tasks) > 1 or "build_composite_report" in task_types:
        response_mode = "composite"
    elif response_mode_raw and task_dependencies._normalize_response_mode(response_mode_raw) != "composite":
        response_mode = task_dependencies._normalize_response_mode(response_mode_raw)
    else:
        response_mode = _default_response_mode_for_tasks(tasks)

    final_outputs = _remap_merged_final_output_task_ids(
        # Unbound deliverables belong to the assembled request. Attaching all of
        # them to the first child loses outputs belonging to later panels.
        _normalize_final_outputs(envelope.get("final_outputs"), next(
            (str(task.get("task_id") or "") for task in reversed(tasks)
             if task.get("task_type") == "build_composite_report"), primary_task_id)),
        tasks,
    )
    normalized: Dict[str, Any] = {
        "schema_version": str(envelope.get("schema_version") or "v3").strip() or "v3",
        "request_id": str(request_id or "").strip() or task_dependencies._default_request_id(request_text),
        "request_text": request_text,
        "request_mode": request_mode,
        "request_summary": str(envelope.get("request_summary") or "").strip()
        or task_dependencies._default_request_summary(request_text, goal_copy),
        "request_classifications": task_dependencies._normalize_request_classifications(
            envelope.get("request_classifications"),
            goal_copy,
            tasks,
        ),
        "workflow_name": workflow_name or "design_new_asos",
        "workflow_stage_order": workflow_stage_order,
        "default_context": deepcopy(default_context),
        "tasks": tasks,
        "task_dependencies": _normalize_request_dependencies(envelope.get("task_dependencies"), task_ids, tasks),
        "final_outputs": final_outputs,
        "response_mode": response_mode,
        "requires_execution": bool(envelope.get("requires_execution", True)),
        "assumptions": _normalize_request_assumptions(envelope.get("assumptions")),
    }
    shared_inputs = envelope.get("shared_inputs")
    if isinstance(shared_inputs, dict) and shared_inputs:
        normalized["shared_inputs"] = deepcopy(shared_inputs)
    blocked_tasks = envelope.get("blocked_tasks")
    if isinstance(blocked_tasks, list) and blocked_tasks:
        normalized["blocked_tasks"] = deepcopy(blocked_tasks)
    for field in (
        "provided_asos",
        "provided_aso_files",
        "artifact_refs",
        "target_context",
        "species_targets",
        "evaluation_targets",
        "gene_symbol",
        "gene_id",
        "transcript_id",
        "species",
        "chemistry",
        "platform",
    ):
        value = envelope.get(field)
        # Keep the same priority and key order when a field first comes
        # from the saved goal or defaults and later from the envelope.
        if not task_dependencies._context_value_present(value) and field == "target_context":
            value = str(goal_copy.get("target_context") or "").strip()
        if not task_dependencies._context_value_present(value):
            value = default_context.get(field)
        if task_dependencies._context_value_present(value):
            normalized[field] = deepcopy(value)
    if goal_copy:
        normalized["structured_goal"] = goal_copy
    for field, value in default_context.items():
        if field not in normalized and task_dependencies._context_value_present(value):
            normalized[field] = deepcopy(value)
    should_apply_runtime_projections = (
        finalize_design_contract
        if apply_runtime_projections is None
        else bool(apply_runtime_projections)
    )
    if should_apply_runtime_projections:
        # Execution projections and compatibility normalization are deliberately
        # downstream of the evidence audit.  Audit rounds pass
        # finalize_design_contract=False so generated defaults cannot be mistaken
        # for user-supported goal facts by the independent verifier.
        _normalize_request_envelope_embedded_parameter_constraints(
            normalized,
            request_text,
        )
    if finalize_design_contract:
        return _finalize_request_envelope_contract(normalized)
    return normalized


def _normalize_request_envelope_embedded_parameter_constraints(
    request_envelope: Dict[str, Any],
    request_text: str,
    *,
    allow_binding_repair: bool = True,
) -> None:
    from . import target_questions
    if not isinstance(request_envelope, dict):
        return

    # A request may mirror the same goal in its top-level fields, defaults and
    # tasks. Review each distinct input once in this invocation. Never share a
    # result between requests, across a clarification, or after a retry.
    reviewed_goals: Dict[str, Dict[str, Any]] = {}

    def _binding_sources_present(goal: Dict[str, Any]) -> bool:
        for field in ("rbp_binding", "mirna_binding", "motif_tiling", "region_constraints"):
            value = goal.get(field)
            if value not in (None, "", [], {}):
                return True
        programs = goal.get("design_programs")
        if isinstance(programs, list):
            for program in programs:
                if not isinstance(program, dict):
                    continue
                for field in ("rbp_binding", "mirna_binding", "motif_tiling", "region_constraints"):
                    if program.get(field) not in (None, "", [], {}):
                        return True
        return False

    def _normalize_goal(container: Dict[str, Any], key: str = "structured_goal", task_type: str = "") -> None:
        goal = container.get(key)
        if not isinstance(goal, dict) or not goal:
            return
        canonical_constraints = (
            deepcopy(goal.get("constraints"))
            if isinstance(goal.get("constraints"), dict)
            else None
        )
        try:
            normalized_goal = apply_parameter_constraints_to_goal(deepcopy(goal), request_text)
            runtime = runtime_services._goal_runtime_module()
            normalize_intake_output = getattr(runtime, "_normalize_intake_output", None)
            if callable(normalize_intake_output):
                normalized_payload = normalize_intake_output(
                    {"status": "ready", "structured_goal": normalized_goal},
                    request_text=request_text,
                )
                if (
                    isinstance(normalized_payload, dict)
                    and isinstance(normalized_payload.get("structured_goal"), dict)
                ):
                    normalized_goal = normalized_payload["structured_goal"]
            if canonical_constraints is not None:
                normalized_goal["constraints"] = canonical_constraints
            synthesize_explicit_targets = getattr(runtime, "_evaluation_targets_to_explicit_splice_targets", None)
            if callable(synthesize_explicit_targets) and not normalized_goal.get("explicit_splice_targets"):
                explicit_targets = synthesize_explicit_targets(normalized_goal)
                if explicit_targets:
                    normalized_goal["explicit_splice_targets"] = explicit_targets
                    normalized_goal["explicit_splice_targets_source"] = "evaluation_targets"
            evaluation_targets_are_splice_scoped = getattr(
                runtime,
                "_evaluation_targets_are_splice_scoped",
                None,
            )
            if (
                not normalized_goal.get("explicit_splice_targets")
                and callable(evaluation_targets_are_splice_scoped)
                and evaluation_targets_are_splice_scoped(normalized_goal)
            ):
                coordinate_preseed = target_questions._request_coordinate_preseed_if_available(
                    {"request": request_text},
                    normalized_goal,
                )
                overlay = (
                    coordinate_preseed.get("structured_goal_overlay")
                    if isinstance(coordinate_preseed, dict)
                    and isinstance(
                        coordinate_preseed.get("structured_goal_overlay"),
                        dict,
                    )
                    else {}
                )
                explicit_targets = overlay.get("explicit_splice_targets")
                if isinstance(explicit_targets, list) and explicit_targets:
                    normalized_goal["explicit_splice_targets"] = deepcopy(
                        explicit_targets
                    )
                    normalized_goal["explicit_splice_targets_source"] = (
                        "request_text"
                    )
                    for target in normalized_goal["explicit_splice_targets"]:
                        if (
                            isinstance(target, dict)
                            and target.get("source") == "clarification_answers"
                        ):
                            target["source"] = "request_text"
                    evaluation_targets = overlay.get("evaluation_targets")
                    if isinstance(evaluation_targets, list) and evaluation_targets:
                        normalized_goal["evaluation_targets"] = deepcopy(
                            evaluation_targets
                        )
                    if overlay.get("focus_exons_only") is True:
                        normalized_goal["focus_exons_only"] = True
            target_questions._apply_candidate_count_from_request_text_to_goal(
                {"request": request_text},
                normalized_goal,
                {"structured_goal": normalized_goal},
            )
            normalize_regions = getattr(runtime, "_normalize_region_constraints_in_goal", None)
            if callable(normalize_regions):
                normalize_regions(normalized_goal)
            goal_has_binding_scope = getattr(runtime, "_goal_has_binding_execution_scope", None)
            repair_binding = getattr(runtime, "_repair_binding_site_constraints_sync", None)
            if (
                allow_binding_repair
                and callable(goal_has_binding_scope)
                and callable(repair_binding)
                and goal_has_binding_scope(normalized_goal)
                and not _binding_sources_present(normalized_goal)
            ):
                try:
                    identity = json.dumps(normalized_goal, sort_keys=True, allow_nan=False)
                except (TypeError, ValueError):
                    identity = None
                if identity is not None and identity in reviewed_goals:
                    normalized_goal = deepcopy(reviewed_goals[identity])
                else:
                    repaired_payload = repair_binding(
                        request_text,
                        {"status": "ready", "structured_goal": normalized_goal},
                    )
                    if (
                        isinstance(repaired_payload, dict)
                        and isinstance(repaired_payload.get("structured_goal"), dict)
                    ):
                        normalized_goal = repaired_payload["structured_goal"]
                        if callable(normalize_regions):
                            normalize_regions(normalized_goal)
                        if identity is not None:
                            reviewed_goals[identity] = deepcopy(normalized_goal)
            container[key] = normalized_goal
        except Exception:
            container[key] = goal

    _normalize_goal(request_envelope)
    default_context = request_envelope.get("default_context")
    if isinstance(default_context, dict):
        _normalize_goal(default_context, task_type="default_context")
    task_context = request_envelope.get("task_context")
    if isinstance(task_context, dict):
        _normalize_goal(task_context, task_type="task_context")
    tasks = request_envelope.get("tasks")
    if isinstance(tasks, list):
        for task in tasks:
            if not isinstance(task, dict):
                continue
            task_type = task_dependencies._normalize_task_type_value(task.get("task_type"))
            _normalize_goal(task, task_type=task_type)
            context = task.get("context")
            if isinstance(context, dict):
                _normalize_goal(context, task_type=task_type)
