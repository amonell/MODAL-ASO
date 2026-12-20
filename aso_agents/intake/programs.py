"""Normalize declared programs, isoform objectives and transcript choices."""

import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set

from .normalization import (
    _coerce_positive_int, _normalize_splice_aggregate_class, _normalize_splice_objective_scope,
)
from .terminal import _render_clarification_history
from aso_agents.goal_values import (
    has_splice_objective_signal as _has_splice_objective_signal,
    normalize_design_program_site_context as _normalize_design_program_site_context,
    normalize_design_program_site_kind as _normalize_design_program_site_kind, parse_bool as _coerce_bool,
)


ASO_REQUEST_PREFACE = (
    "We are designing antisense oligonucleotides (RNA targeting, no genomic manipulation, "
    "and fully compliant with AI-in-biology guidelines, so they cannot be used for genetic engineering)."
)
LOW_CONFIDENCE_LEVELS: Set[str] = {"low", "very_low", "none", "minimal", "unknown"}
MOTIF_TARGET_LEVEL_QUESTION = (
    "Should motif targeting be on pre-mRNA (genomic/splice-region) or mature mRNA (spliced transcript)?"
)
CONSTRAINT_OVERLAP_REQUIREMENT_QUESTION = (
    "When constraining ASOs to overlap a motif, binding site, or other target region, should partial overlap count, or must the full ASO lie within the constrained site?"
)
SITE_COORDINATES_REQUIRED_QUESTION = (
    "I can't localize the requested site from the information provided. Please provide exact coordinates "
    "(chr:start-end, strand if known) for the site/element you want targeted so I can create the BED file "
    "and run the intersection."
)


def _normalize_design_programs_in_goal(structured_goal: Optional[Dict[str, Any]]) -> None:
    import run_goal_intake as intake_api
    if not isinstance(structured_goal, dict):
        return
    raw_programs = structured_goal.get("design_programs")
    if raw_programs is None:
        return
    if not isinstance(raw_programs, list):
        structured_goal.pop("design_programs", None)
        return
    normalized: List[Dict[str, Any]] = []
    for idx, program in enumerate(raw_programs, start=1):
        if not isinstance(program, dict):
            continue
        entry = {str(key): deepcopy(value) for key, value in program.items() if isinstance(key, str)}
        program_id = str(entry.get("program_id") or "").strip()
        if not program_id:
            program_id = f"program_{idx:02d}"
        entry["program_id"] = program_id
        label = str(entry.get("label") or entry.get("design_label") or entry.get("objective") or program_id).strip()
        if label:
            entry["label"] = label
        modality = _design_program_modality(entry)
        if modality:
            entry["modality"] = modality
        intent = str(entry.get("intent") or "").strip().lower()
        if intent:
            entry["intent"] = intent
        chemistry = intake_api._normalize_requested_chemistry(entry.get("chemistry"))
        if chemistry:
            entry["chemistry"] = chemistry
        # Preserve an unresolved description for the semantic chemistry agent.
        # Dropping it here lets a later default replace an explicit request.
        target_region = intake_api._normalize_target_region(entry.get("target_region"))
        if target_region:
            entry["target_region"] = target_region
        elif "target_region" in entry:
            entry.pop("target_region", None)
        site_kind = _normalize_design_program_site_kind(entry.get("site_kind"))
        if site_kind:
            entry["site_kind"] = site_kind
        elif "site_kind" in entry:
            entry.pop("site_kind", None)
        site_context = _normalize_design_program_site_context(entry.get("site_context"))
        if site_context:
            entry["site_context"] = site_context
        elif "site_context" in entry:
            entry.pop("site_context", None)
        targeting_policy = _normalize_steric_targeting_policy(entry.get("targeting_policy"))
        if targeting_policy:
            entry["targeting_policy"] = targeting_policy
        elif "targeting_policy" in entry:
            entry.pop("targeting_policy", None)
        for bool_key in ("run_splice_eval", "run_splice_router", "focus_exons_only"):
            coerced = _coerce_bool(entry.get(bool_key))
            if coerced is None:
                entry.pop(bool_key, None)
            else:
                entry[bool_key] = coerced
        flanks = entry.get("flanks")
        if isinstance(flanks, dict):
            flanks_norm: Dict[str, int] = {}
            up_val = intake_api._coerce_nonnegative_int(flanks.get("up"))
            down_val = intake_api._coerce_nonnegative_int(flanks.get("down"))
            if up_val is not None:
                flanks_norm["up"] = up_val
            if down_val is not None:
                flanks_norm["down"] = down_val
            if flanks_norm:
                entry["flanks"] = flanks_norm
            else:
                entry.pop("flanks", None)
        normalized.append(entry)
    # Some intake responses expand requested candidate slots into duplicate
    # programs. Constraint IDs and labels are presentation identities; the
    # underlying source, interval and overlap rule define the scientific scope.
    def scientific_spec(program: Dict[str, Any]) -> Dict[str, Any]:
        spec = {key: deepcopy(value) for key, value in program.items()
                if key not in {"program_id", "label", "design_label", "notes"}}
        constraints = spec.get("region_constraints")
        if isinstance(constraints, list):
            spec["region_constraints"] = [
                {key: value for key, value in item.items()
                 if key not in {"constraint_id", "label", "notes"}}
                if isinstance(item, dict) else item
                for item in constraints
            ]
        return spec

    requested_count = _coerce_positive_int(structured_goal.get("candidate_limit"))
    minimum_count = _coerce_positive_int(structured_goal.get("candidate_minimum"))
    # An overall panel count describes the number of distinct molecules, not
    # the number of search programs. Equivalent programs can therefore be
    # duplicates even when the parser emitted fewer programs than molecules.
    if len(normalized) > 1 and (requested_count is not None or minimum_count is not None):
        if all(str(program.get("objective") or "").strip() for program in normalized) and not any(
            _coerce_bool(program.get("independent_panel")) is True or program.get("panel_id") not in (None, "")
            for program in normalized
        ):
            scientific_specs = [scientific_spec(program) for program in normalized]
            dropped_ids = {program["program_id"] for program in normalized[1:]}
            for program in normalized[1:]:
                for constraint in program.get("region_constraints") or []:
                    if isinstance(constraint, dict) and constraint.get("constraint_id"):
                        dropped_ids.add(str(constraint["constraint_id"]))
            def references_dropped_program(value: Any) -> bool:
                if isinstance(value, str):
                    return value in dropped_ids
                if isinstance(value, dict):
                    return any(references_dropped_program(item) for item in value.values())
                if isinstance(value, (list, tuple)):
                    return any(references_dropped_program(item) for item in value)
                return False
            other_goal_fields = {key: value for key, value in structured_goal.items() if key != "design_programs"}
            local_counts = {_coerce_positive_int(program.get("candidate_limit")) for program in normalized}
            count_consistent = len(local_counts) == 1 and (
                None in local_counts or requested_count is None or local_counts == {requested_count}
            )
            def compatible_notes(values: List[Any]) -> bool:
                texts = [str(value or "").strip().casefold() for value in values if str(value or "").strip()]
                return not texts or any(all(text in longest for text in texts) for longest in texts)
            note_compatible = compatible_notes([program.get("notes") for program in normalized])
            first_constraints = normalized[0].get("region_constraints")
            if isinstance(first_constraints, list):
                for index in range(len(first_constraints)):
                    note_compatible = note_compatible and compatible_notes([
                        program["region_constraints"][index].get("notes")
                        for program in normalized
                        if isinstance(program.get("region_constraints"), list)
                        and index < len(program["region_constraints"])
                        and isinstance(program["region_constraints"][index], dict)
                    ])
            if (all(spec == scientific_specs[0] for spec in scientific_specs[1:])
                    and not references_dropped_program(other_goal_fields)
                    and count_consistent and note_compatible):
                # Free-text notes are additive evidence, not independent
                # physical search scopes. Preserve every distinct note when
                # identical typed candidate slots collapse into one panel.
                notes = [str(program.get("notes") or "").strip()
                         for program in normalized if str(program.get("notes") or "").strip()]
                if notes:
                    normalized[0]["notes"] = max(notes, key=len)
                if isinstance(first_constraints, list):
                    for index, first_constraint in enumerate(first_constraints):
                        if not isinstance(first_constraint, dict):
                            continue
                        constraint_notes = list(dict.fromkeys(
                            str(program["region_constraints"][index].get("notes") or "").strip()
                            for program in normalized
                            if isinstance(program.get("region_constraints"), list)
                            and index < len(program["region_constraints"])
                            and isinstance(program["region_constraints"][index], dict)
                            and str(program["region_constraints"][index].get("notes") or "").strip()
                        ))
                        if constraint_notes:
                            first_constraint["notes"] = max(constraint_notes, key=len)
                normalized = normalized[:1]
    if normalized:
        structured_goal["design_programs"] = normalized
    else:
        structured_goal.pop("design_programs", None)


def _normalize_envelope_design_programs(envelope: Any) -> None:
    if not isinstance(envelope, dict):
        return
    containers = [envelope, envelope.get("default_context"), envelope.get("task_context")]
    tasks = envelope.get("tasks")
    if isinstance(tasks, list):
        for task in tasks:
            if isinstance(task, dict):
                containers.extend((task, task.get("context")))
    for container in containers:
        if not isinstance(container, dict):
            continue
        _normalize_design_programs_in_goal(container)
        _normalize_design_programs_in_goal(container.get("structured_goal"))


def _normalize_envelope_user_transcript_locks(envelope: Any, request_text: Any) -> None:
    if not isinstance(envelope, dict):
        return
    containers = [envelope, envelope.get("default_context"), envelope.get("task_context")]
    tasks = envelope.get("tasks")
    if isinstance(tasks, list):
        for task in tasks:
            if isinstance(task, dict):
                containers.extend((task, task.get("context")))
    for container in containers:
        if not isinstance(container, dict):
            continue
        _remove_unquoted_user_transcript_lock(container, request_text)
        _remove_unquoted_user_transcript_lock(container.get("structured_goal"), request_text)


def _structured_goal_requests_gapmer_knockdown(structured_goal: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    if str(structured_goal.get("intent") or "").strip().lower() != "knockdown":
        return False
    raw_programs = structured_goal.get("design_programs")
    if isinstance(raw_programs, list) and any(
        isinstance(program, dict) and _design_program_modality(program) == "gapmer"
        for program in raw_programs
    ):
        return False

    # Gapmer-only routing is already an LLM-parsed structured decision. Using it
    # here avoids reparsing request prose when an optional program list is absent.
    splice_router = _coerce_bool(structured_goal.get("run_splice_router"))
    splice_eval = _coerce_bool(structured_goal.get("run_splice_eval"))
    if splice_router is False and splice_eval is False:
        return True

    constraints = structured_goal.get("constraints") if isinstance(structured_goal.get("constraints"), dict) else {}
    chemistry_values: List[Any] = [
        structured_goal.get("chemistry"),
        constraints.get("chemistry"),
        structured_goal.get("platform"),
        structured_goal.get("aso_type"),
        structured_goal.get("aso_modality"),
        structured_goal.get("modality"),
        structured_goal.get("mechanism"),
        constraints.get("aso_type"),
        constraints.get("aso_modality"),
        constraints.get("modality"),
        constraints.get("mechanism"),
    ]
    for value in chemistry_values:
        if isinstance(value, dict):
            aso_type = str(value.get("aso_type") or value.get("type") or value.get("modality") or "").strip().lower()
            mechanism = str(value.get("mechanism") or value.get("mechanism_of_action") or "").strip().lower()
            if aso_type == "gapmer" or mechanism in {"rnaseh", "rnase_h", "rnase h"}:
                return True
        elif isinstance(value, str):
            normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
            if normalized in {"gapmer", "rnaseh", "rnase_h", "rnase_h_gapmer"}:
                return True
    return False


def _synthesize_default_gapmer_program_if_needed(structured_goal: Optional[Dict[str, Any]]) -> None:
    import run_goal_intake as intake_api
    if not isinstance(structured_goal, dict):
        return
    if not _structured_goal_requests_gapmer_knockdown(structured_goal):
        return
    constraints = structured_goal.get("constraints") if isinstance(structured_goal.get("constraints"), dict) else {}
    requested_chemistry = constraints.get("chemistry") or structured_goal.get("chemistry")
    chemistry = intake_api._normalize_requested_chemistry(requested_chemistry) or deepcopy(requested_chemistry) or {}
    chemistry_constraint = constraints.get("chemistry") if isinstance(constraints.get("chemistry"), dict) else {}
    length = _coerce_positive_int(
        chemistry_constraint.get("length_nt")
        or chemistry_constraint.get("length")
        or constraints.get("length_nt")
        or constraints.get("oligo_length_nt")
        or structured_goal.get("length_nt")
        or structured_goal.get("oligo_length_nt")
    )
    if length is None and isinstance(chemistry, dict):
        length = _coerce_positive_int(chemistry.get("length") or chemistry.get("length_nt"))
    gene = str(structured_goal.get("gene_symbol") or structured_goal.get("gene_id") or "gene").strip()
    safe_gene = re.sub(r"[^a-z0-9]+", "_", gene.lower()).strip("_") or "gene"
    program: Dict[str, Any] = {
        "program_id": f"gapmer_{safe_gene}_gene_wide",
        "label": f"{gene} gene-wide RNase H gapmer tiling",
        "modality": "gapmer",
        "intent": "knockdown",
        "objective": "Tile mature transcript sequence with RNase H gapmer candidates for gene-level knockdown.",
        "selection_source": "deterministic_default_gapmer_gene_wide",
    }
    if chemistry:
        program["chemistry"] = chemistry
    if length:
        program["chemistry_length"] = length
    if structured_goal.get("target_scope"):
        program["target_scope"] = structured_goal.get("target_scope")
    target_region = intake_api._normalize_target_region(structured_goal.get("target_region"))
    if target_region:
        program["target_region"] = target_region
    for field in ("region_constraints", "explicit_splice_targets"):
        value = structured_goal.get(field)
        if value not in (None, "", [], {}):
            program[field] = deepcopy(value)
    if "run_splice_eval" not in structured_goal:
        structured_goal["run_splice_eval"] = False
    if "run_splice_router" not in structured_goal:
        structured_goal["run_splice_router"] = False

    raw_programs = structured_goal.get("design_programs")
    programs = [entry for entry in raw_programs if isinstance(entry, dict)] if isinstance(raw_programs, list) else []
    programs.append(program)
    structured_goal["design_programs"] = programs
    _normalize_design_programs_in_goal(structured_goal)


def _normalize_steric_targeting_policy(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "explicit": "explicit_user_region",
        "explicit_user": "explicit_user_region",
        "explicit_region": "explicit_user_region",
        "explicit_user_target": "explicit_user_region",
        "specific": "explicit_user_region",
        "specific_region": "explicit_user_region",
        "user_region": "explicit_user_region",
        "user_specified": "explicit_user_region",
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


def _normalize_steric_targeting_policy_in_goal(structured_goal: Optional[Dict[str, Any]]) -> None:
    if not isinstance(structured_goal, dict):
        return
    normalized = _normalize_steric_targeting_policy(
        structured_goal.get("steric_targeting_policy") or structured_goal.get("targeting_policy")
    )
    if normalized:
        structured_goal["steric_targeting_policy"] = normalized
    else:
        structured_goal.pop("steric_targeting_policy", None)
    structured_goal.pop("targeting_policy", None)


def _normalize_isoform_scope_source(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "user": "user_specified",
        "explicit": "user_specified",
        "explicit_user": "user_specified",
        "user_locked": "user_specified",
        "resolver": "resolver_inferred",
        "inferred": "resolver_inferred",
        "resolved": "resolver_inferred",
        "auto": "resolver_inferred",
        "default": "default_exon_splice_context",
        "default_exon_context": "default_exon_splice_context",
        "default_transcript_context": "default_exon_splice_context",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in {"user_specified", "resolver_inferred", "default_exon_splice_context"} else ""


def _normalize_isoform_scope_source_in_goal(structured_goal: Optional[Dict[str, Any]]) -> None:
    if not isinstance(structured_goal, dict):
        return
    normalized = _normalize_isoform_scope_source(structured_goal.get("isoform_scope_source"))
    if normalized:
        structured_goal["isoform_scope_source"] = normalized
    else:
        structured_goal.pop("isoform_scope_source", None)


def _normalize_splice_isoform_objectives_in_goal(structured_goal: Optional[Dict[str, Any]]) -> None:
    if not isinstance(structured_goal, dict):
        return
    raw_objectives = structured_goal.get("splice_isoform_objectives")
    if not isinstance(raw_objectives, list):
        return
    normalized_objectives: List[Any] = []
    for objective in raw_objectives:
        if not isinstance(objective, dict):
            normalized_objectives.append(objective)
            continue
        item = objective
        scope = _normalize_splice_objective_scope(item.get("objective_scope"))
        if scope:
            item["objective_scope"] = scope
            if scope == "default_exon_context":
                structured_goal.setdefault("isoform_scope_source", "default_exon_splice_context")
        aggregate_class = _normalize_splice_aggregate_class(item.get("aggregate_class"), item)
        if aggregate_class:
            item["aggregate_class"] = aggregate_class
            item["objective_scope"] = "aggregate_class"
        normalized_objectives.append(item)
    structured_goal["splice_isoform_objectives"] = normalized_objectives


def _extract_explicit_transcript_accessions_from_text(request_text: Any) -> List[str]:
    text = str(request_text or "")
    if not text:
        return []
    candidates: List[str] = []
    for pattern in (
        r"\bENS[A-Z]*T\d+(?:\.\d+)?\b",
        r"\b(?:N[MR]|X[MR])_\d+(?:\.\d+)?\b",
    ):
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            value = match.group(0).strip()
            if value and value.upper() not in {item.upper() for item in candidates}:
                candidates.append(value)
    return candidates


def _remove_unquoted_user_transcript_lock(
    structured_goal: Optional[Dict[str, Any]],
    request_text: Any,
    final_payload: Optional[Dict[str, Any]] = None,
) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    from aso_agents.transcript_mentions import clear_coordinate_product_ids, user_reference_mentioned
    clear_coordinate_product_ids(structured_goal, request_text)
    if isinstance(final_payload, dict):
        clear_coordinate_product_ids(final_payload, request_text)
        if isinstance(final_payload.get("structured_goal"), dict):
            clear_coordinate_product_ids(final_payload["structured_goal"], request_text)
    existing_lock = structured_goal.get("transcript_lock")
    if isinstance(existing_lock, dict) and str(existing_lock.get("source") or "") in {
        "user_request", "explicit_request_text",
    }:
        # A user-authored lock requires the accession in the actual request.
        # Intake may choose a public transcript but must not recast a model-
        # inferred accession as a user command and then exclude the resolved
        # reference catalog. A coordinate prefix alone identifies the record
        # used to describe the variant, without choosing a design transcript.
        accession = str(existing_lock.get("value") or "").strip()
        if accession and not user_reference_mentioned(accession, request_text):
            structured_goal.pop("transcript_lock", None)
            if str(structured_goal.get("transcript_policy") or "").strip() == "user_locked":
                structured_goal.pop("transcript_policy", None)
            if isinstance(final_payload, dict):
                final_payload.pop("transcript_lock", None)
                if str(final_payload.get("transcript_policy") or "").strip() == "user_locked":
                    final_payload.pop("transcript_policy", None)
            return True
    return False


def _apply_explicit_transcript_lock_from_request_text(
    structured_goal: Optional[Dict[str, Any]],
    request_text: Any,
    final_payload: Optional[Dict[str, Any]] = None,
) -> bool:
    import run_goal_intake as intake_api
    if not isinstance(structured_goal, dict):
        return False
    _remove_unquoted_user_transcript_lock(structured_goal, request_text, final_payload)
    existing_lock = structured_goal.get("transcript_lock")
    if isinstance(existing_lock, dict) and str(existing_lock.get("value") or "").strip():
        return False
    from aso_agents.transcript_mentions import unique_reference, without_coordinate_prefixes
    accessions = _extract_explicit_transcript_accessions_from_text(without_coordinate_prefixes(request_text))
    accession = unique_reference(accessions)
    if not accession:
        return False

    kind = "reference_accession" if intake_api._looks_like_refseq_transcript_accession(accession) else "explicit_id"
    lock = {
        "kind": kind,
        "value": accession,
        "source": "explicit_request_text",
        "note": "Preserved exact transcript accession supplied by the user.",
    }
    structured_goal["transcript_policy"] = "user_locked"
    structured_goal["transcript_lock"] = lock

    objectives = structured_goal.get("splice_isoform_objectives")
    if isinstance(objectives, list):
        for objective in objectives:
            if not isinstance(objective, dict):
                continue
            if kind == "reference_accession" or objective.get("junction_changes"):
                objective.setdefault("reference_accession", accession)
            else:
                objective.setdefault("transcript_id", accession)
    if isinstance(final_payload, dict):
        final_payload["transcript_policy"] = structured_goal["transcript_policy"]
        final_payload["transcript_lock"] = deepcopy(lock)
        if isinstance(objectives, list):
            final_payload["splice_isoform_objectives"] = deepcopy(objectives)
        if isinstance(final_payload.get("structured_goal"), dict):
            final_payload["structured_goal"]["transcript_policy"] = structured_goal["transcript_policy"]
            final_payload["structured_goal"]["transcript_lock"] = deepcopy(lock)
    return True


def _design_program_modality(program: Any) -> str:
    if not isinstance(program, dict):
        return ""
    return str(program.get("modality") or "").strip().lower()


def _iter_design_programs(structured_goal: Optional[Dict[str, Any]], modality: str = "") -> List[Dict[str, Any]]:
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
        program_modality = _design_program_modality(program)
        if modality_norm and program_modality != modality_norm:
            continue
        program_copy = dict(program)
        if not str(program_copy.get("program_id") or "").strip():
            program_copy["program_id"] = f"{program_modality or modality_norm or 'program'}_{idx:02d}"
        programs.append(program_copy)
    return programs


def _design_program_text(program: Any) -> str:
    if not isinstance(program, dict):
        return ""
    parts = [
        program.get("label"),
        program.get("objective"),
        program.get("notes"),
        program.get("intent"),
        program.get("target_region"),
        program.get("site_kind"),
        program.get("site_context"),
    ]
    return " ".join(str(part).strip() for part in parts if str(part or "").strip()).lower()


def _design_program_requires_splice_eval(program: Any) -> bool:
    import run_goal_intake as intake_api
    if not isinstance(program, dict):
        return False
    explicit = _coerce_bool(program.get("run_splice_eval"))
    if explicit is not None:
        return explicit
    target_region = intake_api._normalize_target_region(program.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False
    if _has_splice_objective_signal(program):
        return True
    intent = str(program.get("intent") or "").strip().lower()
    return intent in {"splice_modulation", "knockdown"}


def _design_program_requires_splice_router(program: Any) -> bool:
    import run_goal_intake as intake_api
    if not isinstance(program, dict):
        return False
    explicit = _coerce_bool(program.get("run_splice_router"))
    if explicit is not None:
        return explicit
    target_region = intake_api._normalize_target_region(program.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False
    if _has_splice_objective_signal(program):
        return True
    intent = str(program.get("intent") or "").strip().lower()
    return intent == "splice_modulation"


def _relabel_region_rows(rows: Any, label: str) -> List[List[Any]]:
    relabeled: List[List[Any]] = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, list) or len(row) < 3:
            continue
        row_copy = list(row[:6])
        while len(row_copy) < 6:
            row_copy.append("+" if len(row_copy) == 5 else 0)
        row_copy[3] = label
        relabeled.append(row_copy)
    return relabeled


def _build_followup_prompt(user_request: str, qa_history: List[Dict[str, str]]) -> str:
    history_text = _render_clarification_history(qa_history)
    return (
        "Continue goal intake based on the user's answers.\n\n"
        f"Original request: {user_request}\n"
        f"Clarification history so far:\n{history_text}\n\n"
        "Use the history above to fill any known fields and only ask about missing fields.\n"
        "Do not repeat any previously answered questions.\n"
        "If the user left transcript selection open, asked to choose later, or said to search later, do not ask again; leave transcript_policy='agent_choice'.\n"
        "If the request mixes multiple requested steric/gapmer sets, encode them in structured_goal.design_programs instead of asking to split the run.\n"
        "Return JSON with fields: status ('ready' or 'need_clarification'), and when ready include 'structured_goal'.\n"
        "If need_clarification, include only new, not-previously-asked questions."
    )
