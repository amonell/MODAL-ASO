"""Run request intake, clarification review and obligation checks."""

import asyncio
import json
import os
from copy import deepcopy
from dataclasses import replace as dataclass_replace
from typing import Any, Dict, List, Optional, Tuple

from . import overlap as overlap_rules, programs as program_rules, services
from .normalization import (
    _build_completion_prompt, _coerce_positive_int, _find_splice_objective_schema_violations,
    _GOAL_SCHEMA_ALIAS_REPLACEMENTS, _parse_agent_json,
)
from .terminal import _partition_defaultable_goal_intake_questions, _prompt_user_for_answers
from agents import Agent, Runner
from aso_agents.goal_contract import canonical_resolution_capability_catalog
from aso_agents.goal_intake_agent import (
    binding_site_constraint_repair_agent, goal_intake_agent, goal_intake_clarification_review_agent,
    goal_schema_repair_agent, physical_site_scope_agent,
)
from aso_agents.goal_values import parse_bool as _coerce_bool
from aso_agents.structured_outputs import strict_json_text_format


def _goal_schema_repair_enabled() -> bool:
    raw = str(os.environ.get("ASO_GOAL_SCHEMA_REPAIR", "1")).strip().lower()
    return raw not in {"0", "false", "no", "off", "disabled"}


def _goal_schema_repair_max_attempts() -> int:
    raw = str(os.environ.get("ASO_GOAL_SCHEMA_REPAIR_MAX_ATTEMPTS") or "2").strip()
    try:
        value = int(raw)
    except Exception:
        value = 2
    return max(0, min(value, 4))


def _find_goal_schema_key_violations(payload: Any, *, limit: int = 80) -> List[Dict[str, str]]:
    import run_goal_intake as intake_api
    violations: List[Dict[str, str]] = []

    def _walk(value: Any, path: str) -> None:
        if len(violations) >= limit:
            return
        if isinstance(value, dict):
            for key, child in value.items():
                key_text = str(key)
                child_path = f"{path}.{key_text}" if path else key_text
                replacement = _GOAL_SCHEMA_ALIAS_REPLACEMENTS.get(key_text)
                if replacement is not None:
                    violations.append(
                        {
                            "path": child_path,
                            "key": key_text,
                            "replacement": replacement,
                        }
                    )
                    if len(violations) >= limit:
                        return
                _walk(child, child_path)
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                if len(violations) >= limit:
                    return
                _walk(item, f"{path}[{idx}]")

    _walk(payload, "$")
    if len(violations) < limit:
        violations.extend(_find_splice_objective_schema_violations(payload, limit=limit - len(violations)))
    if len(violations) < limit and isinstance(payload, dict):
        goal = payload.get("structured_goal")
        programs = goal.get("design_programs") if isinstance(goal, dict) else None
        if isinstance(programs, list):
            for index, program in enumerate(programs):
                if not isinstance(program, dict):
                    continue
                if str(program.get("targeting_policy") or "").strip().lower() != "explicit_user_region":
                    continue
                if str(program.get("intent") or goal.get("intent") or "").strip().lower() != "binding":
                    continue
                if str(program.get("modality") or "").strip().lower() != "steric":
                    continue
                if intake_api._normalize_target_region(program.get("target_region") or goal.get("target_region")):
                    continue
                if any(program.get(key) or goal.get(key) for key in (
                    "region_constraints", "region_rows", "explicit_splice_targets",
                    "rbp_binding", "mirna_binding", "motif_tiling",
                )):
                    continue
                violations.append({
                    "path": f"$.structured_goal.design_programs[{index}].target_region",
                    "key": "target_region",
                    "replacement": (
                        "the executable feature target and any explicitly stated numeric "
                        "mature-RNA window in target_region and flanks; preserve the "
                        "original program and do not infer a genomic coordinate"
                    ),
                    "category": "binding_feature_region",
                })
                if len(violations) >= limit:
                    break
    return violations


def _build_goal_schema_repair_prompt(
    original_prompt: str,
    raw_payload: Dict[str, Any],
    violations: List[Dict[str, str]],
) -> str:
    violation_lines = [
        f"- {item.get('path')}: replace `{item.get('key')}` with {item.get('replacement')}"
        for item in violations[:80]
    ]
    return (
        "The previous ASO goal-intake response has non-canonical or incomplete executable goal fields.\n"
        "Return a corrected full intake JSON payload using the exact schema keys below. Do not summarize.\n\n"
        "Original user/intake prompt:\n"
        f"{original_prompt}\n\n"
        "Detected schema violations:\n"
        f"{chr(10).join(violation_lines)}\n\n"
        "Canonical executable constraint schema:\n"
        "- GC bounds must be under structured_goal.constraints.gc_content with keys min, max, min_inclusive, max_inclusive, min_percent, max_percent.\n"
        "- Off-target/mapping limits must be structured_goal.constraints.max_binding_sites.\n"
        "- Homopolymer limits must be structured_goal.constraints.homopolymers.per_base_max, max_run, and/or avoid_sequences.\n"
        "- Region overlap constraints must use aso_overlap_requirement and minimum_overlap_bp exactly.\n\n"
        "- A binding design program with explicit_user_region must name an executable target_region or a concrete region constraint. If the user specified a feature-relative window, preserve its exact numeric mature-RNA upstream/downstream bounds in flanks on that program. Do not invent a feature or window.\n\n"
        "Canonical splice_isoform_objectives item schema:\n"
        "- Use keys: objective_scope, isoform_label, transcript_id, reference_accession, exon_label, exon_labels, desired_abundance, desired_effect, direction, role, rationale, notes, aggregate_class.\n"
        "- objective_scope must be one of: specific_transcript, specific_isoform, aggregate_class, default_exon_context.\n"
        "- Use specific_transcript when an explicit transcript_id/reference_accession/artifact defines the isoform. Do not invent transcript IDs.\n"
        "- Use specific_isoform when the user names one concrete isoform/construct but no transcript ID is known yet.\n"
        "- Use aggregate_class for qualitative groups of isoforms/transcripts. Encode the group as aggregate_class instead of only in isoform_label/rationale.\n"
        "- aggregate_class must be one of: {basis:'exon_presence', exon_label:int|str, presence:'included'|'excluded'}, {basis:'role', role:'beneficial'|'pathogenic'|'context'}, or {basis:'residual_other_isoforms'}.\n"
        "- Use default_exon_context for exon-only splice objectives where the user specified an exon/effect but did not specify an isoform/transcript; downstream resolution will choose the default transcript context.\n"
        "- Do not add custom keys such as target_class, isoform_class, transcript_class, aggregate_basis, aggregate_presence, or exon_presence.\n\n"
        "Raw payload to repair:\n"
        f"{json.dumps(raw_payload, ensure_ascii=False, indent=2, default=str)}"
    )


async def _repair_goal_schema_if_needed(prompt: str, raw_payload: Dict[str, Any]) -> Dict[str, Any]:
    if not _goal_schema_repair_enabled() or not isinstance(raw_payload, dict):
        return raw_payload
    current = raw_payload
    attempts = _goal_schema_repair_max_attempts()
    for _attempt in range(attempts):
        violations = _find_goal_schema_key_violations(current)
        if not violations:
            return current
        try:
            repaired = await Runner.run(
                goal_schema_repair_agent,
                input=_build_goal_schema_repair_prompt(prompt, current, violations),
                max_steps=2,
            )
            repaired_payload = _parse_agent_json(repaired.final_output)
        except Exception:
            return current
        if not isinstance(repaired_payload, dict):
            return current
        current = repaired_payload
    remaining = _find_goal_schema_key_violations(current)
    blocking_remaining = [
        item for item in remaining
        if item.get("category") in {"splice_isoform_objective", "binding_feature_region"}
    ]
    if blocking_remaining:
        blocked = deepcopy(current)
        blocked["status"] = "need_clarification"
        blocked["questions"] = ([
            "Please specify the feature or region to target for the binding-only ASO design."
        ] if any(item.get("category") == "binding_feature_region" for item in blocking_remaining) else [
            "Please specify whether each splice isoform objective without an explicit transcript is a specific isoform, an aggregate isoform class, or an exon-only objective that should use the default transcript context."
        ])
        blocked["schema_repair_errors"] = blocking_remaining[:20]
        return blocked
    return current


def _normalize_requested_accessibility_provenance(
    structured_goal: Optional[Dict[str, Any]], request_text: Any,
) -> None:
    """Do not turn an inferred optional metric into a mandatory user obligation."""
    if not isinstance(structured_goal, dict):
        return
    quote = structured_goal.get("target_accessibility_request_quote")
    if structured_goal.get("target_accessibility") is True and isinstance(quote, str):
        quote = quote.strip()
        if quote and quote.casefold() in str(request_text or "").casefold():
            structured_goal["target_accessibility_request_quote"] = quote
            return
    structured_goal.pop("target_accessibility", None)
    structured_goal.pop("target_accessibility_request_quote", None)


def _normalize_intake_output(intake_out: Dict[str, Any], request_text: Any = "") -> Dict[str, Any]:
    import run_goal_intake as intake_api
    if isinstance(intake_out, dict):
        intake_api._normalize_binding_site_schemas_in_intake(intake_out)
        structured_goal = intake_out.get("structured_goal") if isinstance(intake_out.get("structured_goal"), dict) else None
        overlap_rules._apply_region_overlap_hints_from_request_text(structured_goal, request_text)
    normalized = overlap_rules._apply_intake_guards(intake_out)
    program_rules._remove_unquoted_user_transcript_lock(normalized, request_text)
    structured_goal = normalized.get("structured_goal") if isinstance(normalized.get("structured_goal"), dict) else None
    if structured_goal is not None:
        _normalize_requested_accessibility_provenance(structured_goal, request_text)
        intake_api._normalize_binding_site_schemas_in_goal(structured_goal)
        program_rules._normalize_splice_isoform_objectives_in_goal(structured_goal)
        program_rules._normalize_isoform_scope_source_in_goal(structured_goal)
        program_rules._normalize_steric_targeting_policy_in_goal(structured_goal)
        program_rules._apply_explicit_transcript_lock_from_request_text(structured_goal, request_text)
        overlap_rules._apply_region_overlap_hints_from_request_text(structured_goal, request_text)
        intake_api._normalize_region_constraints_in_goal(structured_goal)
        program_rules._normalize_design_programs_in_goal(structured_goal)
        program_rules._synthesize_default_gapmer_program_if_needed(structured_goal)
        intake_api._supplement_splice_context_from_exon_targets(structured_goal)
    program_rules._normalize_envelope_design_programs(normalized.get("request_envelope"))
    program_rules._normalize_envelope_user_transcript_locks(normalized.get("request_envelope"), request_text)
    return normalized


_BINDING_CONSTRAINT_REPAIR_ALLOWED_FIELDS = {
    "minimum_overlap_bp",
    "intent",
    "target_region",
    "flanks",
    "target_scope",
    "run_splice_router",
    "run_splice_eval",
    "aso_overlap_requirement",
    "rbp_binding",
    "rbp_region_operator",
    "mirna_binding",
    "motif_tiling",
    "region_constraints",
}


def _binding_constraint_repair_enabled() -> bool:
    raw = str(os.environ.get("ASO_BINDING_CONSTRAINT_REPAIR", "1")).strip().lower()
    return raw not in {"0", "false", "no", "off", "disabled"}


def _goal_has_binding_execution_scope(structured_goal: Optional[Dict[str, Any]]) -> bool:
    import run_goal_intake as intake_api
    if not isinstance(structured_goal, dict):
        return False
    intent = str(structured_goal.get("intent") or "").strip().lower()
    if intent == "binding":
        return True
    target_region = intake_api._normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return True
    for program in program_rules._iter_design_programs(structured_goal):
        program_intent = str(program.get("intent") or "").strip().lower()
        if program_intent == "binding":
            return True
        program_region = intake_api._normalize_target_region(program.get("target_region"))
        if program_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
            return True
    return False


def _compact_binding_constraint_repair_intake(intake_out: Dict[str, Any]) -> Dict[str, Any]:
    compact: Dict[str, Any] = {"status": intake_out.get("status")}
    if intake_out.get("questions"):
        compact["questions"] = deepcopy(intake_out.get("questions"))
    structured_goal = intake_out.get("structured_goal") if isinstance(intake_out.get("structured_goal"), dict) else {}
    goal_subset: Dict[str, Any] = {}
    for field in (
        "gene_symbol",
        "gene_id",
        "species",
        "target_context",
        "intent",
        "target_region",
        "flanks",
        "target_scope",
        "transcript_id",
        "transcript_lock",
        "run_splice_router",
        "run_splice_eval",
        "aso_overlap_requirement",
        "rbp_binding",
        "mirna_binding",
        "motif_tiling",
        "binding_site_tiling",
        "target_features",
        "region_constraints",
        "objective",
        "notes",
    ):
        value = structured_goal.get(field)
        if value not in (None, "", [], {}):
            goal_subset[field] = deepcopy(value)
    programs: List[Dict[str, Any]] = []
    for program in program_rules._iter_design_programs(structured_goal):
        program_subset: Dict[str, Any] = {}
        for field in (
            "program_id",
            "transcript_id",
            "transcript_ids",
            "isoform_label",
            "start",
            "end",
            "coordinate_space",
            "coordinate_convention",
            "label",
            "modality",
            "intent",
            "objective",
            "target_region",
            "flanks",
            "targeting_policy",
            "run_splice_router",
            "run_splice_eval",
            "rbp_binding",
            "mirna_binding",
            "motif_tiling",
            "binding_site_tiling",
            "target_features",
            "region_constraints",
            "notes",
        ):
            value = program.get(field)
            if value not in (None, "", [], {}):
                program_subset[field] = deepcopy(value)
        if program_subset:
            programs.append(program_subset)
    if programs:
        goal_subset["design_programs"] = programs
    if goal_subset:
        compact["structured_goal"] = goal_subset
    return compact


def _build_binding_constraint_repair_prompt(prompt: str, intake_out: Dict[str, Any]) -> str:
    current = json.dumps(
        _compact_binding_constraint_repair_intake(intake_out),
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return (
        "Validate whether the parsed ASO structured goal omitted executable binding-site constraints.\n\n"
        "Original intake prompt:\n"
        f"{prompt}\n\n"
        "Current normalized intake JSON:\n"
        f"{current}\n\n"
        "If the original prompt explicitly requests a feature region (UTR, coding sequence, or translation start), a numeric mature-RNA window, supported RBP/eCLIP/ENCODE or miRNA/TargetScan sites, or a concrete motif that is missing or malformed in the current goal, return an updated structured_goal_patch using only allowed fields. Relative upstream/downstream distances belong in flanks. Absolute mature-RNA positions belong in reference-bound cdna region_constraints with normalized BED0 bounds; absolute positions must not become flanks. Preserve an allowed outer window and a required covered feature as separate intersected constraints. Do not infer genomic coordinates. Use any_overlap plus minimum_overlap_bp for a minimum partial overlap.\n"
        "For a correction to an existing region constraint, copy its unique constraint_id; that identified entry is updated in place, preserving its position in the Boolean policy and any omitted fields. A different ID or an unidentified entry adds a separate rule. Do not append a corrected exclusion while leaving its obsolete stricter predicate active.\n"
        "Otherwise return {\"status\":\"no_change\"}."
    )


def _binding_constraint_repair_schema() -> Dict[str, Any]:
    from aso_agents.goal_contract import canonical_structured_goal_schema
    fields = canonical_structured_goal_schema()['properties']
    patch = {'type':'object', 'properties':{
        key:deepcopy(fields[key]) for key in _BINDING_CONSTRAINT_REPAIR_ALLOWED_FIELDS if key in fields},
        'additionalProperties':False}
    # A repair is a partial source request, before canonical normalization.
    # Existing source objects may carry their overlap rule inside the source;
    # require the rule there or at the outer level, validating the same enum.
    constraint = patch['properties']['region_constraints']['items']
    constraint['required'] = []
    constraint.setdefault('allOf', []).append({'anyOf':[
        {'required':['aso_overlap_requirement']},
        *[{'required':[key], 'properties':{key:{'required':['aso_overlap_requirement']}}}
          for key in ('rbp_binding', 'mirna_binding', 'motif_tiling')],
    ]})
    patch['properties']['rbp_region_operator'] = {'type':'string','enum':['union','intersect']}
    return {'type':'object','properties':{
        'status':{'type':'string','enum':['no_change','updated','repair','patched']},
        'structured_goal_patch':patch,'ready_after_repair':{'type':'boolean'}},
        'required':['status'],'additionalProperties':False}


def _merge_binding_constraint_repair(
    intake_out: Dict[str, Any],
    repair_out: Dict[str, Any],
) -> Dict[str, Any]:
    import run_goal_intake as intake_api
    if not isinstance(intake_out, dict) or not isinstance(repair_out, dict):
        return intake_out
    if str(repair_out.get("status") or "").strip().lower() not in {"updated", "repair", "patched"}:
        return intake_out
    patch = repair_out.get("structured_goal_patch")
    if not isinstance(patch, dict):
        return intake_out
    from aso_agents.pipeline_tools import _json_schema_validation_errors
    errors = _json_schema_validation_errors(repair_out, _binding_constraint_repair_schema())
    if errors:
        raise ValueError('binding_constraint_repair_contract_invalid: ' + '; '.join(errors))

    merged = deepcopy(intake_out)
    structured_goal = merged.get("structured_goal")
    if not isinstance(structured_goal, dict):
        structured_goal = {}
        merged["structured_goal"] = structured_goal

    for field in _BINDING_CONSTRAINT_REPAIR_ALLOWED_FIELDS:
        if field not in patch:
            continue
        value = patch.get(field)
        if value in (None, "", [], {}):
            continue
        if field == "region_constraints":
            existing = structured_goal.get("region_constraints")
            constraints = list(existing) if isinstance(existing, list) else []
            seen = {
                json.dumps(item, sort_keys=True, default=str)
                for item in constraints
                if isinstance(item, dict)
            }
            patched_ids = set()
            for item in value if isinstance(value, list) else [value]:
                if not isinstance(item, dict):
                    continue
                identity = item.get("constraint_id")
                if identity:
                    matches = [index for index, current in enumerate(constraints)
                               if isinstance(current, dict) and current.get("constraint_id") == identity]
                    if identity in patched_ids or len(matches) > 1:
                        raise ValueError("binding_constraint_repair_contract_invalid: ambiguous region constraint_id")
                    patched_ids.add(identity)
                    if matches:
                        index = matches[0]
                        seen.discard(json.dumps(constraints[index], sort_keys=True, default=str))
                        constraints[index] = {**constraints[index], **deepcopy(item)}
                        seen.add(json.dumps(constraints[index], sort_keys=True, default=str))
                        continue
                fingerprint = json.dumps(item, sort_keys=True, default=str)
                if fingerprint in seen:
                    continue
                constraints.append(deepcopy(item))
                seen.add(fingerprint)
            if constraints:
                structured_goal["region_constraints"] = constraints
            continue
        if field == "flanks":
            if not isinstance(value, dict):
                continue
            window = {
                key: numeric for key in ("up", "down")
                if (numeric := intake_api._coerce_nonnegative_int(value.get(key))) is not None
            }
            if window:
                structured_goal[field] = window
            continue
        structured_goal[field] = deepcopy(value)

    # A single explicit binding program is the same physical target as its
    # parent goal. Keep its executable scope aligned with the repaired goal;
    # multi-program requests can have different regions and are never copied.
    programs = structured_goal.get("design_programs")
    if isinstance(programs, list) and len(programs) == 1 and isinstance(programs[0], dict):
        program = programs[0]
        if (str(program.get("intent") or structured_goal.get("intent") or "").strip().lower() == "binding"
                and str(program.get("targeting_policy") or "").strip().lower() == "explicit_user_region"):
            if not intake_api._normalize_target_region(program.get("target_region")):
                region = intake_api._normalize_target_region(structured_goal.get("target_region"))
                if region:
                    program["target_region"] = region
            if not isinstance(program.get("flanks"), dict) and isinstance(structured_goal.get("flanks"), dict):
                program["flanks"] = deepcopy(structured_goal["flanks"])

    if (
        str(merged.get("status") or "").strip().lower() != "ready"
        and structured_goal
        and _coerce_bool(repair_out.get("ready_after_repair")) is True
    ):
        merged["status"] = "ready"
        merged.pop("questions", None)
        merged.pop("reason", None)
    return _normalize_intake_output(merged)


async def _repair_binding_site_constraints_if_needed(prompt: str, intake_out: Dict[str, Any]) -> Dict[str, Any]:
    if not _binding_constraint_repair_enabled():
        return intake_out
    structured_goal = intake_out.get("structured_goal") if isinstance(intake_out, dict) else None
    if not _goal_has_binding_execution_scope(structured_goal):
        return intake_out
    try:
        from aso_agents.pipeline_tools import _run_schema_validated_agent_once, _agent_with_strict_output_schema
        schema = _binding_constraint_repair_schema()
        agent = _agent_with_strict_output_schema(binding_site_constraint_repair_agent,
            schema_name='aso_binding_constraint_patch', schema=schema)
        repair_out = await _run_schema_validated_agent_once(
            agent=agent, prompt=_build_binding_constraint_repair_prompt(prompt, intake_out),
            schema=schema, error_prefix='binding_constraint_repair')
    except Exception:
        return intake_out
    return _merge_binding_constraint_repair(intake_out, repair_out)


async def _recover_explicit_physical_site_scope(prompt: str, intake_out: Dict[str, Any]) -> Dict[str, Any]:
    """Recover a quoted location restriction as an executable design field."""
    import run_goal_intake as intake_api
    goal = intake_out.get("structured_goal") if isinstance(intake_out, dict) else None
    if not isinstance(goal, dict):
        return intake_out
    programs = goal.get("design_programs")
    if not isinstance(programs, list) or not programs or not all(isinstance(p, dict) for p in programs):
        return intake_out
    if any(intake_api._normalize_target_region(p.get("target_region")) for p in programs):
        return intake_out
    if len(programs) > 1:
        # Intake may duplicate one panel objective into per-molecule programs.
        # A global site restriction applies to every copy only when the copies
        # have the same objective and no separately declared physical site.
        # Distinct tasks and independently scoped programs remain untouched.
        signatures = {
            tuple(str(p.get(key) or "").strip().casefold() for key in
                  ("objective", "target_type", "modality", "intent", "gene_symbol", "species", "transcript_id"))
            for p in programs
        }
        if len(signatures) != 1 or any(p.get("region_constraints") for p in programs):
            return intake_out
    try:
        response = await Runner.run(physical_site_scope_agent, input=prompt, max_steps=2)
        finding = _parse_agent_json(response.final_output)
    except Exception:
        return intake_out
    feature = intake_api._normalize_target_region(finding.get("feature_region"))
    quote = str(finding.get("evidence_quote") or "").strip()
    if feature not in {"cds", "utr5", "utr3", "utrs", "translation_start"}:
        return intake_out
    if not quote or quote.casefold() not in prompt.casefold():
        return intake_out
    existing = intake_api._normalize_target_region(goal.get("target_region"))
    if existing and existing != feature:
        return intake_out
    result = deepcopy(intake_out)
    repaired_goal = result["structured_goal"]
    repaired_goal["target_region"] = feature
    for program in repaired_goal["design_programs"]:
        program["target_region"] = feature
    return _normalize_intake_output(result, request_text=prompt)


def _goal_intake_runtime_capabilities() -> List[Dict[str, str]]:
    """Declare resolver boundaries that do not require user-authored facts."""

    return canonical_resolution_capability_catalog()


def _goal_intake_clarification_review_schema(question_count: int) -> Dict[str, Any]:
    bounded_count = max(0, int(question_count))
    index_items: Dict[str, Any] = {"type": "integer"}
    if bounded_count:
        index_items["minimum"] = 0
        index_items["maximum"] = bounded_count - 1
    return {
        "type": "object",
        "properties": {
            "blocking_question_indexes": {
                "type": "array",
                "maxItems": bounded_count,
                "uniqueItems": True,
                "items": index_items,
            },
            "additional_blocking_questions": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "missing_field": {"type": "string", "minLength": 1},
                        "question": {"type": "string", "minLength": 1},
                        "reason": {"type": "string", "minLength": 1},
                    },
                    "required": ["missing_field", "question", "reason"],
                    "additionalProperties": False,
                },
            },
            "reason": {"type": ["string", "null"]},
        },
        "required": [
            "blocking_question_indexes",
            "additional_blocking_questions",
            "reason",
        ],
        "additionalProperties": False,
    }


async def _review_goal_intake_clarifications_if_needed(
    prompt: str,
    intake_out: Dict[str, Any],
) -> Dict[str, Any]:
    if not isinstance(intake_out, dict):
        return intake_out
    intake_status = str(intake_out.get("status") or "").strip().lower()
    if intake_status not in {"ready", "need_clarification"}:
        return intake_out
    raw_questions = intake_out.get("questions")
    questions = (
        [str(item).strip() for item in raw_questions if str(item).strip()]
        if isinstance(raw_questions, list)
        else []
    )
    review_prompt = json.dumps(
        {
            "request_evidence": str(prompt or ""),
            "current_intake": _compact_binding_constraint_repair_intake(intake_out),
            "declared_platform_capabilities": _goal_intake_runtime_capabilities(),
            "proposed_questions": [
                {"question_index": index, "question": question}
                for index, question in enumerate(questions)
            ],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    review_schema = _goal_intake_clarification_review_schema(len(questions))
    review_agent = Agent(
        name=goal_intake_clarification_review_agent.name,
        instructions=goal_intake_clarification_review_agent.instructions,
        tools=goal_intake_clarification_review_agent.tools,
        model=goal_intake_clarification_review_agent.model,
        log_tool_calls=goal_intake_clarification_review_agent.log_tool_calls,
        model_settings=dataclass_replace(
            goal_intake_clarification_review_agent.model_settings,
            extra_body=strict_json_text_format(
                "aso_goal_intake_clarification_review",
                review_schema,
            ),
        ),
    )
    try:
        review = await Runner.run(
            review_agent,
            input=review_prompt,
            max_steps=2,
        )
        reviewed = _parse_agent_json(review.final_output)
    except Exception:
        return intake_out
    raw_indexes = reviewed.get("blocking_question_indexes")
    if not isinstance(raw_indexes, list):
        return intake_out
    raw_additional = reviewed.get("additional_blocking_questions", [])
    if not isinstance(raw_additional, list):
        return intake_out
    retained_indexes = {
        item
        for item in raw_indexes
        if isinstance(item, int)
        and not isinstance(item, bool)
        and 0 <= item < len(questions)
    }
    filtered = deepcopy(intake_out)
    retained = [
        question for index, question in enumerate(questions) if index in retained_indexes
    ]
    additional: List[str] = []
    for item in raw_additional:
        if not isinstance(item, dict):
            return intake_out
        missing_field = str(item.get("missing_field") or "").strip()
        question = str(item.get("question") or "").strip()
        item_reason = str(item.get("reason") or "").strip()
        if not missing_field or not question or not item_reason:
            return intake_out
        additional.append(question)
    complete_questions: List[str] = []
    seen_questions: set[str] = set()
    for question in retained + additional:
        normalized_question = question.strip().casefold()
        if not normalized_question or normalized_question in seen_questions:
            continue
        seen_questions.add(normalized_question)
        complete_questions.append(question)
    if complete_questions:
        filtered["status"] = "need_clarification"
        filtered["questions"] = complete_questions
        reason = str(reviewed.get("reason") or "").strip()
        if reason:
            filtered["reason"] = reason
        return filtered
    if not isinstance(filtered.get("structured_goal"), dict) or not filtered["structured_goal"]:
        return intake_out
    filtered["status"] = "ready"
    filtered["questions"] = []
    filtered.pop("reason", None)
    return filtered


def _repair_binding_site_constraints_sync(prompt: str, intake_out: Dict[str, Any]) -> Dict[str, Any]:
    if not services.provider_credentials_available():
        return intake_out
    try:
        return asyncio.run(_repair_binding_site_constraints_if_needed(prompt, intake_out))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_repair_binding_site_constraints_if_needed(prompt, intake_out))
        except Exception:
            return intake_out
        finally:
            loop.close()
    except Exception:
        return intake_out


async def _run_goal_intake_agent_once(prompt: str) -> Dict[str, Any]:
    intake = await Runner.run(goal_intake_agent, input=prompt, max_steps=4)
    raw_payload = _parse_agent_json(intake.final_output)
    repaired_payload = await _repair_goal_schema_if_needed(prompt, raw_payload)
    normalized = _normalize_intake_output(repaired_payload, request_text=prompt)
    repaired = await _repair_binding_site_constraints_if_needed(prompt, normalized)
    repaired = await _recover_explicit_physical_site_scope(prompt, repaired)
    reviewed = await _review_goal_intake_clarifications_if_needed(prompt, repaired)
    return _normalize_intake_output(reviewed, request_text=prompt)


def _quoted_request_obligation(item: Any, source_text: str) -> bool:
    if not isinstance(item, dict):
        return False
    quote = item.get("quote")
    return isinstance(quote, str) and bool(quote.strip()) and quote.strip().casefold() in source_text.casefold()


def _quoted_translation_window(value: Any, source_text: str) -> Optional[Dict[str, Any]]:
    """Accept relative start-codon offsets only with a matching user quote."""
    import run_goal_intake as intake_api
    if not _quoted_request_obligation(value, source_text):
        return None
    if intake_api._normalize_target_region(value.get("feature")) != "translation_start":
        return None
    upstream = intake_api._coerce_nonnegative_int(value.get("upstream_nt"))
    downstream = intake_api._coerce_nonnegative_int(value.get("downstream_nt"))
    if upstream is None or downstream is None:
        return None
    quote = str(value["quote"])
    numbers = set()
    digits = ""
    for character in quote + " ":
        if character.isdigit():
            digits += character
        elif digits:
            numbers.add(int(digits))
            digits = ""
    if upstream not in numbers or downstream not in numbers:
        return None
    return {"up": upstream, "down": downstream, "request_quote": quote}


def _remove_unattested_absolute_start_windows(goal: Dict[str, Any], source_text: str) -> bool:
    """Do not treat model-supplied genomic coordinates as user intervals.

    A request-relative feature window is resolved from the annotated transcript.
    Absolute interval rows survive when their endpoints are present in the
    user's text, or when a separate source is declared for those coordinates.
    """
    refs = goal.get("artifact_refs")
    if isinstance(refs, list) and any(
        not isinstance(ref, dict)
        or str(ref.get("artifact_type") or "").strip().lower()
            not in {"reference_annotation", "reference_genome", "transcript_annotation"}
        for ref in refs
    ):
        return False
    source = source_text.replace(",", "").casefold()

    def attested(start: Any, end: Any, chrom: Any) -> bool:
        try:
            left, right = int(start), int(end)
        except (TypeError, ValueError):
            return False
        chromosome = str(chrom or "").casefold().removeprefix("chr")
        return bool(chromosome and ("chr" + chromosome in source or chromosome + ":" in source)
                    and (str(left) in source or str(left + 1) in source)
                    and str(right) in source)

    changed = False
    for container in [goal, *(item for item in goal.get("design_programs") or [] if isinstance(item, dict))]:
        constraints = container.get("region_constraints")
        if not isinstance(constraints, list):
            continue
        retained = []
        for constraint in constraints:
            if not isinstance(constraint, dict):
                retained.append(constraint)
                continue
            intervals = constraint.get("intervals_bed0_half_open")
            source_kind = str(constraint.get("source") or "").casefold()
            if (constraint.get("source_type") != "explicit_rows"
                    or constraint.get("coordinate_space") != "genomic"
                    or source_kind not in {"", "user_request"}
                    or not isinstance(intervals, list) or not intervals):
                retained.append(constraint)
                continue
            if any(isinstance(row, dict) and attested(row.get("start"), row.get("end"), row.get("chrom"))
                   for row in intervals):
                retained.append(constraint)
            else:
                changed = True
        if len(retained) != len(constraints):
            if retained:
                container["region_constraints"] = retained
            else:
                container.pop("region_constraints", None)
    targets = goal.get("evaluation_targets")
    if isinstance(targets, list):
        for target in targets:
            if not isinstance(target, dict) or target.get("target_type") != "region":
                continue
            if attested(target.get("start"), target.get("end"), target.get("chrom")):
                continue
            for field in ("chrom", "start", "end", "strand", "position"):
                if field in target:
                    target.pop(field)
                    changed = True
    return changed


def _remove_unattested_splice_windows_for_start(goal: Dict[str, Any], source_text: str) -> bool:
    """Discard inferred splice anchors when a quoted AUG window owns the target.

    A splice-relative interval is a distinct biological feature. Keep one only
    when its own request quote is present in the user's evidence; an annotation
    artifact or a model-authored label is not evidence that the user requested
    an exon boundary. This leaves explicitly requested combined constraints
    intact while letting the annotated translation start define the window.
    """
    import run_goal_intake as intake_api
    if intake_api._normalize_target_region(goal.get("target_region")) != "translation_start":
        return False
    changed = False
    for container in [goal, *(item for item in goal.get("design_programs") or [] if isinstance(item, dict))]:
        constraints = container.get("region_constraints")
        if not isinstance(constraints, list):
            continue
        retained = []
        for constraint in constraints:
            if not isinstance(constraint, dict) or constraint.get("source_type") != "splice_relative_window":
                retained.append(constraint)
                continue
            quote = next((constraint.get(field) for field in ("request_quote", "quote", "source_quote")
                          if isinstance(constraint.get(field), str) and constraint[field].strip()), None)
            if quote and quote.strip().casefold() in source_text.casefold():
                retained.append(constraint)
            else:
                changed = True
        if len(retained) != len(constraints):
            if retained:
                container["region_constraints"] = retained
            else:
                container.pop("region_constraints", None)
    return changed


def _reconcile_redundant_inline_observations(
    rows: List[Dict[str, Any]], expected: int, request_text: str,
) -> Optional[List[Dict[str, Any]]]:
    """Remove only parser copies disproved by a quoted user count.

    Equal molecules can be intentionally repeated. Preserve file rows and any
    repeated molecule whose sequence is repeated in the original request.
    Failure to reach the attested count leaves all observations untouched.
    """
    if expected < 1 or expected >= len(rows):
        return None
    result = deepcopy(rows)
    identity_fields = ("name", "sequence", "chemistry", "platform", "notes")
    text = str(request_text or "").upper()
    while len(result) > expected:
        removable = None
        for index in range(len(result) - 1, -1, -1):
            row = result[index]
            if not isinstance(row, dict) or row.get("source_file") or row.get("source_row"):
                continue
            sequence = str(row.get("sequence") or "").upper()
            if not sequence:
                continue
            key = tuple(row.get(field) for field in identity_fields)
            matches = [i for i, item in enumerate(result)
                       if isinstance(item, dict) and not item.get("source_file")
                       and tuple(item.get(field) for field in identity_fields) == key]
            if len(matches) > max(1, text.count(sequence)) and matches[0] != index:
                removable = (index, matches[0])
                break
        if removable is None:
            return None
        duplicate_index, source_index = removable
        duplicate = result.pop(duplicate_index)
        if source_index > duplicate_index:
            source_index -= 1
        result[source_index].setdefault("input_reconciliation", []).append({
            "kind": "parser_duplicate_inline_observation",
            "basis": "identical parsed identity exceeds both the user-attested count and literal request occurrences",
            "parsed_row": duplicate,
        })
    return result


async def _audit_supplied_observation_count(
    intake_out: Dict[str, Any], user_request: str, qa_history: List[Dict[str, str]],
) -> Dict[str, Any]:
    """Use independent quoted evidence only when a parsed inline row repeats."""
    envelope = intake_out.get("request_envelope")
    tasks = envelope.get("tasks") if isinstance(envelope, dict) else None
    if not isinstance(tasks, list) or len(tasks) != 1 or not isinstance(tasks[0], dict):
        return intake_out
    task = tasks[0]
    if str(task.get("task_type") or "").strip().lower() != "evaluate_existing_aso_set":
        return intake_out
    context = task.get("context")
    rows = context.get("provided_asos") if isinstance(context, dict) else None
    if not isinstance(rows, list) or len(rows) < 2:
        return intake_out
    identity_fields = ("name", "sequence", "chemistry", "platform", "notes")
    identities = [json.dumps([row.get(field) for field in identity_fields], sort_keys=True, default=str)
                  for row in rows if isinstance(row, dict) and not row.get("source_file")]
    if len(identities) == len(set(identities)):
        return intake_out
    from aso_agents.request_obligation_agent import request_obligation_agent
    prompt = json.dumps({"task_type": "evaluate_existing_aso_set", "original_request": user_request,
                         "clarification_history": qa_history}, ensure_ascii=False)
    try:
        response = await Runner.run(request_obligation_agent, input=prompt, max_steps=4)
        audit = _parse_agent_json(response.final_output)
    except Exception as exc:
        intake_out["supplied_observation_audit"] = {"status": "unavailable", "error_type": type(exc).__name__}
        return intake_out
    count = audit.get("supplied_observation_count") if isinstance(audit, dict) else None
    source_text = "\n".join([user_request, *(str(item.get("answer") or "") for item in qa_history
                                                  if isinstance(item, dict))])
    number = _coerce_positive_int(count.get("count")) if _quoted_request_obligation(count, source_text) else None
    reconciled = (_reconcile_redundant_inline_observations(rows, number, user_request)
                  if number is not None else None)
    if reconciled is not None:
        context["provided_asos"] = reconciled
    intake_out["supplied_observation_audit"] = {
        "status": "reconciled" if reconciled is not None else "unresolved",
        "attested_count": number, "parsed_count": len(rows),
        "retained_count": len(reconciled) if reconciled is not None else len(rows),
        "quote": count.get("quote") if number is not None else None,
    }
    return intake_out


async def _audit_request_obligations(
    intake_out: Dict[str, Any], user_request: str, qa_history: List[Dict[str, str]],
) -> Dict[str, Any]:
    """Reconcile executable constraints against independent, quoted user evidence."""
    import run_goal_intake as intake_api
    if not isinstance(intake_out, dict) or intake_out.get("status") != "ready":
        return intake_out
    goal = intake_out.get("structured_goal")
    if not isinstance(goal, dict):
        return intake_out
    envelope = intake_out.get("request_envelope")
    if isinstance(envelope, dict):
        tasks = envelope.get("tasks")
        design_tasks = [task for task in tasks or [] if isinstance(task, dict)
                        and str(task.get("task_type") or "").strip().lower() == "design_new_asos"]
        # Supporting analysis/report tasks do not create additional design
        # scopes. A global design obligation still has exactly one recipient.
        if isinstance(tasks, list) and tasks and len(design_tasks) != 1:
            return await _audit_supplied_observation_count(intake_out, user_request, qa_history)
    elif not isinstance(goal.get("design_programs"), list):
        return intake_out
    from aso_agents.request_obligation_agent import request_obligation_agent
    answers = [str(item.get("answer") or "") for item in qa_history if isinstance(item, dict)]
    source_text = "\n".join([user_request, *answers])
    prompt = json.dumps({"original_request": user_request, "clarification_history": qa_history}, ensure_ascii=False)
    try:
        response = await Runner.run(request_obligation_agent, input=prompt, max_steps=4)
        audit = _parse_agent_json(response.final_output)
    except Exception as exc:
        intake_out["request_obligation_audit"] = {"status": "unavailable", "error_type": type(exc).__name__}
        _normalize_requested_accessibility_provenance(goal, source_text)
        return intake_out
    if not isinstance(audit, dict):
        intake_out["request_obligation_audit"] = {"status": "invalid_response"}
        _normalize_requested_accessibility_provenance(goal, source_text)
        return intake_out

    # Optional permission to compare sites. Silence or an unverified quotation
    # leaves the planned scope intact and must never block a valid request.
    from aso_agents.delegated_site_choice import quoted_delegation
    delegation = quoted_delegation(audit.pop("delegated_site_choice", None), user_request, qa_history)
    from aso_agents.request_evidence_repair import repair_audit_quotes, reaudit_unattested_fields
    audit, quote_repair = await repair_audit_quotes(
        audit, source_text, {'original_request': user_request, 'clarification_history': qa_history},
        Runner.run, _parse_agent_json)
    if quote_repair['status'] == 'unresolved':
        audit, reaudit = await reaudit_unattested_fields(
            audit, source_text, {'original_request': user_request, 'clarification_history': qa_history},
            Runner.run, _parse_agent_json)
        quote_repair['reaudit'] = reaudit
        if reaudit['status'] == 'repaired':
            quote_repair['status'] = 'repaired'
    if quote_repair['status'] == 'unresolved':
        intake_out['status'] = 'model_failure'
        intake_out['questions'] = []
        intake_out['reason'] = 'The request audit could not verify its extracted requirements against the supplied request.'
        intake_out['request_obligation_audit'] = {'status': 'unresolved', 'quote_repair': quote_repair}
        _normalize_requested_accessibility_provenance(goal, source_text)
        return intake_out

    from aso_agents.request_obligation_completion import complete_panel_obligation
    audit, contract_completion = await complete_panel_obligation(
        audit, source_text, {'original_request': user_request, 'clarification_history': qa_history},
        Runner.run, _parse_agent_json,
    )

    synchronized_fields = {"target_accessibility", "target_accessibility_request_quote"}
    count = audit.get("candidate_count")
    per_site = audit.get('per_site_count')
    per_site_valid = (isinstance(per_site, dict) and _quoted_request_obligation(per_site, source_text)
                      and _coerce_positive_int(per_site.get('count'))
                      and per_site.get('kind') in {'exact', 'minimum', 'maximum'})
    per_site_count_valid = (_quoted_request_obligation(count, source_text)
                            and count.get("scope") == "per_site"
                            and _coerce_positive_int(count.get("count"))
                            and count.get("kind") in {"exact", "minimum", "maximum"})
    if _quoted_request_obligation(count, source_text):
        number = _coerce_positive_int(count.get("count"))
        scope = count.get("scope")
        kind = count.get("kind")
        if number and scope == "global" and kind in {"exact", "minimum", "maximum"}:
            synchronized_fields.update({"candidate_minimum", "candidate_limit",
                                        "candidate_limit_per_site", "min_asos_per_site"})
            if kind != "maximum":
                goal["candidate_minimum"] = number
            if kind in {"exact", "maximum"}:
                goal["candidate_limit"] = number
            else:
                goal.pop("candidate_limit", None)
            if not per_site_valid:
                goal.pop("candidate_limit_per_site", None)
                goal.pop("min_asos_per_site", None)
        elif number and scope == "per_site" and kind in {"exact", "minimum"}:
            synchronized_fields.update({"candidate_limit_per_site", "min_asos_per_site"})
            goal["min_asos_per_site"] = number
            if kind == 'exact':
                goal["candidate_limit_per_site"] = number
            else:
                goal.pop('candidate_limit_per_site', None)

    if per_site_valid:
        number = int(per_site['count'])
        synchronized_fields.update({'candidate_limit_per_site', 'min_asos_per_site'})
        if per_site['kind'] != 'maximum':
            goal['min_asos_per_site'] = number
        if per_site['kind'] != 'minimum':
            goal['candidate_limit_per_site'] = number
        else:
            goal.pop('candidate_limit_per_site', None)

    feature = audit.get("target_feature")
    if _quoted_request_obligation(feature, source_text) and feature.get("applies_to_all_candidates") is True:
        region = intake_api._normalize_target_region(feature.get("feature"))
        if region in {"cds", "utr3", "utr5", "utrs", "translation_start"}:
            synchronized_fields.add("target_region")
            goal["target_region"] = region
            for program in goal.get("design_programs") or []:
                if isinstance(program, dict):
                    program["target_region"] = region

    window = _quoted_translation_window(audit.get("target_window"), source_text)
    if window and goal.get("target_region") == "translation_start":
        synchronized_fields.update({"flanks", "region_constraints", "evaluation_targets", "design_programs"})
        goal["flanks"] = {"up": window["up"], "down": window["down"]}
        for program in goal.get("design_programs") or []:
            if isinstance(program, dict) and intake_api._normalize_target_region(program.get("target_region")) == "translation_start":
                program["flanks"] = deepcopy(goal["flanks"])
        _remove_unattested_absolute_start_windows(goal, source_text)
        _remove_unattested_splice_windows_for_start(goal, source_text)

    accessibility = audit.get("target_accessibility")
    if _quoted_request_obligation(accessibility, source_text) and accessibility.get("required") is True:
        goal["target_accessibility"] = True
        goal["target_accessibility_request_quote"] = accessibility["quote"].strip()
    else:
        goal.pop("target_accessibility", None)
        goal.pop("target_accessibility_request_quote", None)

    diversity = audit.get("candidate_site_diversity")
    if _quoted_request_obligation(diversity, source_text) and diversity.get("required") is True:
        synchronized_fields.add("candidate_selection_policy")
        if diversity.get("hard_nonoverlap") is True:
            goal["candidate_selection_policy"] = "nonoverlapping_target_sites"
        elif goal.get("candidate_selection_policy") != "nonoverlapping_target_sites":
            goal["candidate_selection_policy"] = "diverse_target_sites"

    spacing = audit.get("candidate_genomic_spacing")
    if (_quoted_request_obligation(spacing, source_text)
            and spacing.get("applies_to_all_candidates") is True
            and type(spacing.get("minimum_gap_nt")) is int
            and spacing["minimum_gap_nt"] >= 0):
        synchronized_fields.update({"candidate_minimum_genomic_gap_nt", "candidate_selection_policy"})
        goal["candidate_minimum_genomic_gap_nt"] = spacing["minimum_gap_nt"]
        goal["candidate_selection_policy"] = "nonoverlapping_target_sites"

    panel_ranking = audit.get("candidate_panel_ranking")
    from aso_agents.role_selection import reconcile_role_obligation
    role_ranking = reconcile_role_obligation(goal, audit.get("candidate_role_ranking"), source_text)
    if role_ranking["status"] == "applied":
        synchronized_fields.add("candidate_role_selection")
        if not per_site_valid and not per_site_count_valid:
            for field in ("candidate_limit_per_site", "min_asos_per_site", "per_site_candidate_limit"):
                synchronized_fields.add(field)
                goal.pop(field, None)
        if panel_ranking is None:
            # An independently quoted individual-role algorithm corrects an
            # invented global aggregate without changing any role eligibility.
            synchronized_fields.add("candidate_panel_objectives")
            goal.pop("candidate_panel_objectives", None)
    elif role_ranking["status"] == "unresolved":
        intake_out["status"] = "need_clarification"
        intake_out.setdefault("questions", []).append(
            "Please clarify the ordered selection roles and the candidate pool, ranking and reuse rule for each role.")
    panel_ranking_unresolved = False
    if (_quoted_request_obligation(panel_ranking, source_text)
            and panel_ranking.get("applies_to_all_candidates") is True
            and panel_ranking.get("scope") == "joint_panel"):
        from jsonschema import Draft7Validator
        from aso_agents.goal_contract import CANONICAL_GOAL_FIELD_SCHEMAS
        criteria = panel_ranking.get("criteria")
        if Draft7Validator(CANONICAL_GOAL_FIELD_SCHEMAS["candidate_panel_objectives"]).is_valid(criteria):
            synchronized_fields.add("candidate_panel_objectives")
            goal["candidate_panel_objectives"] = deepcopy(criteria)
        else:
            panel_ranking_unresolved = True
            intake_out["status"] = "need_clarification"
            intake_out.setdefault("questions", []).append(
                "Please clarify the panel-ranking quantities, their units, and their order of priority.")

    events = []
    for event in audit.get("conditional_exon_skip_events") or []:
        if not _quoted_request_obligation(event, source_text):
            continue
        exon = _coerce_positive_int(event.get("exon_label"))
        if exon is None:
            continue
        transcript_id = event.get("transcript_id")
        events.append({"exon_label": exon,
                       "transcript_id": str(transcript_id).strip() if transcript_id else None,
                       "request_quote": event["quote"].strip()})
    if events:
        synchronized_fields.add("conditional_exon_skip_events")
        goal["conditional_exon_skip_events"] = events
    from aso_agents.quoted_program_obligations import apply_program_obligations
    program_obligations = apply_program_obligations(goal, audit, source_text)
    if program_obligations['status'] == 'applied':
        synchronized_fields.add('design_programs')
    elif program_obligations['status'] == 'unresolved':
        intake_out['status'] = 'need_clarification'
        intake_out['questions'] = [
            'Please identify which design program or transcript set each requested count or binding constraint applies to.'
        ]
    program_rules._normalize_design_programs_in_goal(goal)
    if "design_programs" in intake_out and "design_programs" in goal:
        intake_out["design_programs"] = deepcopy(goal["design_programs"])
    for field in synchronized_fields:
        if field in goal:
            intake_out[field] = deepcopy(goal[field])
        else:
            intake_out.pop(field, None)
    envelope = intake_out.get("request_envelope")
    tasks = envelope.get("tasks") if isinstance(envelope, dict) else None
    design_tasks = [task for task in tasks or [] if isinstance(task, dict)
                    and str(task.get("task_type") or "").strip().lower() == "design_new_asos"]
    if len(design_tasks) == 1:
        task = design_tasks[0]
        context = task.get("context") if isinstance(task.get("context"), dict) else None
        containers = [envelope, envelope.get("default_context"), task, context]
        # Every same-task embedded goal can later supply missing fields. Apply
        # audited removals there too so a stale copy cannot restore a constraint.
        containers += [container.get("structured_goal") for container in containers
                       if isinstance(container, dict)]
        for container in containers:
            if not isinstance(container, dict):
                continue
            for field in synchronized_fields:
                if field in goal:
                    container[field] = deepcopy(goal[field])
                else:
                    container.pop(field, None)
            if "target_region" in synchronized_fields and goal.get("target_region") in {"cds", "utr3", "utr5", "utrs", "translation_start"}:
                for program in container.get("design_programs") or []:
                    if isinstance(program, dict):
                        program["target_region"] = goal["target_region"]
            program_rules._normalize_design_programs_in_goal(container)
    intake_out["request_obligation_audit"] = {
        "status": "unresolved" if (program_obligations['status'] == 'unresolved' or panel_ranking_unresolved
                                   or role_ranking['status'] == 'unresolved') else "accepted",
        "candidate_count": count if _quoted_request_obligation(count, source_text) else None,
        "per_site_count": per_site if per_site_valid else None,
        "candidate_site_diversity": diversity if _quoted_request_obligation(diversity, source_text) else None,
        "candidate_genomic_spacing": spacing if _quoted_request_obligation(spacing, source_text) else None,
        "candidate_panel_ranking": panel_ranking if _quoted_request_obligation(panel_ranking, source_text) else None,
        "candidate_role_ranking": role_ranking,
        "target_feature": feature if _quoted_request_obligation(feature, source_text) else None,
        "target_window": window,
        "target_accessibility": accessibility if _quoted_request_obligation(accessibility, source_text) else None,
        "conditional_exon_skip_events": events,
        "program_obligations": program_obligations,
        **({"delegated_site_choice": delegation} if delegation else {}),
        "quote_repair": quote_repair,
        "contract_completion": contract_completion,
    }
    return intake_out


async def run_goal_intake_flow(
    user_request: str,
    max_followups: int = 8,
    allow_clarifications: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """Execute goal intake with clarifications. Returns final payload and Q/A history."""

    intake_out = await _run_goal_intake_agent_once(user_request)

    qa_history: List[Dict[str, str]] = []
    asked_norm_set = set()

    if not allow_clarifications:
        if intake_out.get("status") == "need_clarification":
            raw_questions = intake_out.get("questions", []) or []
            if not isinstance(raw_questions, list):
                raw_questions = [str(raw_questions)]
            followup_prompt = _build_completion_prompt(user_request, qa_history, raw_questions)
            intake_out = await _run_goal_intake_agent_once(followup_prompt)
            if intake_out.get("status") == "need_clarification":
                print("[warn] Intake still needs clarification; proceeding with partial results.")
        return await _audit_request_obligations(intake_out, user_request, qa_history), qa_history

    for _ in range(max_followups):
        if intake_out.get("status") != "need_clarification":
            break

        raw_questions = intake_out.get("questions", []) or []
        if not isinstance(raw_questions, list):
            raw_questions = [str(raw_questions)]

        new_questions: List[str] = []
        for q in raw_questions:
            q_str = q if isinstance(q, str) else str(q)
            q_norm = q_str.strip().lower()
            if q_norm and q_norm not in asked_norm_set:
                asked_norm_set.add(q_norm)
                new_questions.append(q_str)

        if not new_questions:
            break

        defaulted_answers, new_questions = _partition_defaultable_goal_intake_questions(
            new_questions,
            user_request,
        )
        if defaulted_answers:
            qa_history.extend(defaulted_answers)
            if not new_questions:
                followup_prompt = program_rules._build_followup_prompt(user_request, qa_history)
                intake_out = await _run_goal_intake_agent_once(followup_prompt)
                continue

        answers = await _prompt_user_for_answers(new_questions)
        for question, answer in zip(new_questions, answers):
            qa_history.append({"question": question, "answer": answer})

        followup_prompt = program_rules._build_followup_prompt(user_request, qa_history)
        intake_out = await _run_goal_intake_agent_once(followup_prompt)

    return await _audit_request_obligations(intake_out, user_request, qa_history), qa_history


async def run_goal_intake_step(
    user_request: str,
    qa_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Run a single intake step using optional clarification history."""
    qa_history = qa_history or []
    if qa_history:
        prompt = program_rules._build_followup_prompt(user_request, qa_history)
    else:
        prompt = user_request
    intake_out = await _run_goal_intake_agent_once(prompt)
    if intake_out.get("status") == "need_clarification":
        open_questions = intake_out.get("questions", []) or []
        if not isinstance(open_questions, list):
            open_questions = [str(open_questions)]
        defaulted_answers, unresolved_questions = _partition_defaultable_goal_intake_questions(
            [str(question) for question in open_questions],
            user_request,
        )
        if defaulted_answers:
            qa_history = qa_history + defaulted_answers
            followup_prompt = program_rules._build_followup_prompt(user_request, qa_history)
            intake_out = await _run_goal_intake_agent_once(followup_prompt)
            if unresolved_questions and intake_out.get("status") == "ready":
                return await _audit_request_obligations(intake_out, user_request, qa_history)
    if qa_history and intake_out.get("status") == "need_clarification":
        open_questions = intake_out.get("questions", []) or []
        if not isinstance(open_questions, list):
            open_questions = [str(open_questions)]
        completion_prompt = _build_completion_prompt(user_request, qa_history, open_questions)
        completion_out = await _run_goal_intake_agent_once(completion_prompt)
        if completion_out.get("status") == "ready":
            intake_out = completion_out
    return await _audit_request_obligations(intake_out, user_request, qa_history)
