"""Validate declared goals, task inputs and blocking issues."""

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifact_paths as input_paths, artifacts as file_inventory, clarifications as clarification_rules,
    contracts as request_contracts, model_calls, provided_inputs, task_graph as task_dependencies,
)
from .expression import _target_context_clarification_question, _target_context_validation_issue
from .runtime import _coerce_positive_int
from aso_agents.goal_contract import evaluation_target_direction_issues


def _task_context_from_request_envelope(
    request_envelope: Dict[str, Any],
    task: Dict[str, Any],
) -> Dict[str, Any]:
    task_context = task.get("context") if isinstance(task.get("context"), dict) else {}
    default_context = request_envelope.get("default_context") if isinstance(request_envelope.get("default_context"), dict) else {}
    context = deepcopy(default_context)
    context.update(task_dependencies._extract_request_context_fields(request_envelope))
    context.update(task_dependencies._extract_request_context_fields(task))
    context.update(deepcopy(task_context))
    task_deps = {
        str(dep).strip()
        for dep in (task.get("depends_on") or [])
        if str(dep).strip()
    }
    if task_deps:
        artifact_refs = deepcopy(context.get("artifact_refs")) if isinstance(context.get("artifact_refs"), list) else []
        seen_refs = {
            json.dumps(ref, sort_keys=True, default=str) if isinstance(ref, dict) else str(ref)
            for ref in artifact_refs
        }
        for upstream_task in request_envelope.get("tasks") or []:
            if not isinstance(upstream_task, dict) or str(upstream_task.get("task_id") or "").strip() not in task_deps:
                continue
            upstream_context = upstream_task.get("context") if isinstance(upstream_task.get("context"), dict) else {}
            upstream_refs = upstream_context.get("artifact_refs") or upstream_task.get("artifact_refs")
            if not isinstance(upstream_refs, list):
                continue
            for ref in upstream_refs:
                if ref in (None, "", [], {}):
                    continue
                key = json.dumps(ref, sort_keys=True, default=str) if isinstance(ref, dict) else str(ref)
                if key in seen_refs:
                    continue
                artifact_refs.append(deepcopy(ref))
                seen_refs.add(key)
        if artifact_refs:
            context["artifact_refs"] = artifact_refs
    return context


def _task_has_target_context(context: Dict[str, Any]) -> bool:
    for field in ("gene_symbol", "gene_id", "transcript_id", "species", "target_context"):
        value = context.get(field)
        if isinstance(value, str) and value.strip():
            return True
    for field in ("species_targets", "evaluation_targets"):
        value = context.get(field)
        if value not in (None, "", [], {}):
            return True
    return False


def _single_design_structured_goal_from_request_envelope(request_envelope: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(request_envelope, dict):
        return {}
    design_tasks = [
        task
        for task in (request_envelope.get("tasks") or [])
        if isinstance(task, dict) and str(task.get("task_type") or "").strip().lower() == "design_new_asos"
    ]
    if len(design_tasks) != 1:
        return {}

    task = deepcopy(design_tasks[0])
    context = _task_context_from_request_envelope(request_envelope, task)
    goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    if not goal:
        return {}

    context = deepcopy(context)
    context["structured_goal"] = deepcopy(goal)
    task["context"] = context
    finalized = request_contracts._finalize_design_task_contract(
        task,
        request_envelope.get("default_context") if isinstance(request_envelope.get("default_context"), dict) else {},
    )
    finalized_context = finalized.get("context") if isinstance(finalized.get("context"), dict) else {}
    finalized_goal = finalized_context.get("structured_goal") if isinstance(finalized_context.get("structured_goal"), dict) else {}
    if not finalized_goal:
        return {}
    return deepcopy(finalized_goal)


def _task_context_provided_asos(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    return provided_inputs._normalize_provided_asos(
        {
            "provided_asos": deepcopy(context.get("provided_asos")),
            "provided_sequence_role": context.get("provided_sequence_role"),
            "provided_aso_files": deepcopy(context.get("provided_aso_files")),
            "artifact_refs": deepcopy(context.get("artifact_refs")),
        }
    )


def _task_context_artifact_refs(context: Dict[str, Any]) -> List[str]:
    structured_goal = (
        context.get("structured_goal")
        if isinstance(context.get("structured_goal"), dict)
        else {}
    )
    refs = file_inventory._resolve_artifact_ref_paths(
        {"artifact_refs": deepcopy(context.get("artifact_refs"))}
    )
    for ref in file_inventory._resolve_artifact_ref_paths(
        {"artifact_refs": deepcopy(structured_goal.get("artifact_refs"))}
    ):
        if ref not in refs:
            refs.append(ref)
    return refs


def _iter_structured_aso_set_specs(*containers: Any) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for container in containers:
        if not isinstance(container, dict):
            continue
        for field in ("source_sets", "aso_sets", "comparison_sets"):
            value = container.get(field)
            items = value if isinstance(value, list) else [value] if isinstance(value, dict) else []
            for item in items:
                if isinstance(item, dict):
                    specs.append(item)
        for field in ("set_a", "set_b", "left_set", "right_set"):
            value = container.get(field)
            if isinstance(value, dict):
                specs.append(value)
    return specs


def _task_declares_upstream_aso_set_inputs(task: Dict[str, Any], context: Dict[str, Any]) -> bool:
    source_ids: Set[str] = set()
    inputs = task.get("inputs") if isinstance(task.get("inputs"), list) else []
    for item in inputs:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        if kind != "aso_set":
            continue
        source_task_id = str(item.get("from_task_id") or item.get("source_task_id") or "").strip()
        if source_task_id:
            source_ids.add(source_task_id)

    structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    for spec in _iter_structured_aso_set_specs(context, structured_goal):
        source_task_id = str(spec.get("source_task_id") or spec.get("from_task_id") or "").strip()
        if source_task_id:
            source_ids.add(source_task_id)
    return len(source_ids) >= 2


def _task_generated_branch_input_count(task: Dict[str, Any]) -> int:
    inputs = task.get("inputs") if isinstance(task.get("inputs"), list) else []
    count = 0
    for item in inputs:
        if isinstance(item, dict):
            kind = str(item.get("kind") or "").strip().lower()
            source_output = str(item.get("output_key") or item.get("source_output") or item.get("label") or "").strip().lower()
            if kind == "aso_set" or (
                any(token in source_output for token in ("candidate", "aso_set", "aso table", "aso_table"))
                and "report" not in source_output
            ):
                count += 1
        elif isinstance(item, str):
            text = item.strip().lower()
            if (
                any(token in text for token in ("candidate", "aso_set", "aso table", "aso_table"))
                and "report" not in text
            ):
                count += 1
    return count


def _design_task_declares_multiple_generated_sets(task: Dict[str, Any]) -> bool:
    if not isinstance(task, dict) or task_dependencies._normalize_task_type_value(task.get("task_type")) != "design_new_asos":
        return False
    merged_from = task.get("merged_from_task_ids")
    if isinstance(merged_from, list) and len([item for item in merged_from if str(item).strip()]) >= 2:
        return True
    context = task.get("context") if isinstance(task.get("context"), dict) else {}
    goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    programs = [program for program in goal.get("design_programs") or [] if isinstance(program, dict)]
    if len(programs) >= 2:
        return True
    modalities = {
        str(program.get("modality") or "").strip().lower()
        for program in programs
        if str(program.get("modality") or "").strip()
    }
    return len(modalities) >= 2


def _is_placeholder_default_design_task(request_envelope: Dict[str, Any], task: Dict[str, Any], context: Dict[str, Any]) -> bool:
    if str(task.get("task_type") or "").strip().lower() != "design_new_asos":
        return False
    if str(task.get("task_id") or "").strip() != "task_design_new_asos":
        return False
    if task_dependencies._task_context_has_design_signal(context):
        return False
    structured_goal = request_envelope.get("structured_goal") if isinstance(request_envelope.get("structured_goal"), dict) else {}
    if structured_goal:
        return False
    for field in task_dependencies._REQUEST_CONTEXT_SCALAR_FIELDS + task_dependencies._REQUEST_CONTEXT_COLLECTION_FIELDS:
        value = request_envelope.get(field)
        if value not in (None, "", [], {}):
            return False
    return True


def _explicit_blocked_tasks_by_id(
    request_envelope: Dict[str, Any],
    valid_task_ids: Set[str],
) -> Dict[str, Dict[str, Any]]:
    blocked_entries = request_envelope.get("blocked_tasks")
    if not isinstance(blocked_entries, list):
        return {}
    blocked_by_id: Dict[str, Dict[str, Any]] = {}
    for item in blocked_entries:
        if not isinstance(item, dict):
            continue
        task_id = str(item.get("task_id") or "").strip()
        if not task_id or task_id not in valid_task_ids:
            continue
        existing = blocked_by_id.setdefault(
            task_id,
            {
                "task_id": task_id,
                "label": str(item.get("label") or "").strip(),
                "missing_fields": [],
                "questions": [],
                "reason": "",
            },
        )
        if not existing.get("label"):
            existing["label"] = str(item.get("label") or "").strip()
        for field in task_dependencies._normalize_text_list(item.get("missing_fields") or item.get("issues")):
            if field not in existing["missing_fields"]:
                existing["missing_fields"].append(field)
        for question in clarification_rules._normalize_questions_input(item.get("questions")):
            if question not in existing["questions"]:
                existing["questions"].append(question)
        reason = str(item.get("reason") or "").strip()
        if reason and not existing.get("reason"):
            existing["reason"] = reason
    return blocked_by_id


def _orphan_blocked_tasks(request_envelope: Dict[str, Any], valid_task_ids: Set[str]) -> List[Dict[str, Any]]:
    blocked_entries = request_envelope.get("blocked_tasks")
    if not isinstance(blocked_entries, list):
        return []
    return [
        deepcopy(item)
        for item in blocked_entries
        if isinstance(item, dict)
        and str(item.get("task_id") or "").strip()
        and str(item.get("task_id") or "").strip() not in valid_task_ids
    ]


def _validation_has_blocked_design_tasks(validation: Dict[str, Any]) -> bool:
    task_entries = validation.get("tasks") if isinstance(validation.get("tasks"), dict) else {}
    return any(
        isinstance(entry, dict)
        and task_dependencies._normalize_task_type_value(entry.get("task_type")) == "design_new_asos"
        and str(entry.get("status") or "").strip().lower() == "blocked"
        for entry in task_entries.values()
    )


def _explicit_block_resolved_by_available_inputs(
    explicit_block: Dict[str, Any],
    *,
    task_type: str,
    has_usable_artifact_refs: bool,
    has_artifact_dependency: bool,
) -> bool:
    if not isinstance(explicit_block, dict):
        return False
    fields = task_dependencies._normalize_text_list(explicit_block.get("missing_fields") or explicit_block.get("issues"))
    questions = clarification_rules._normalize_questions_input(explicit_block.get("questions"))
    reason = str(explicit_block.get("reason") or "").strip()
    text = " ".join([*fields, *questions, reason]).lower()

    if task_type == "analyze_artifact" and has_usable_artifact_refs:
        return bool(
            any(
                token in field.lower()
                for field in fields
                for token in ("artifact", "file", "uri", "path", "content")
            )
            or "upload/provide" in text
            or "local filesystem" in text
        )

    if task_type == "design_new_asos" and has_artifact_dependency:
        return bool(
            any(
                token in field.lower()
                for field in fields
                for token in ("snapgene", "genbank", "artifact", "isoform_definition")
            )
            or ("snapgene" in text and ("identified" in text or "artifact" in text or "genbank" in text))
        )

    return False


def _normalize_genome_build_label(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", "").replace("-", "")
    if text in {"hg19", "grch37", "b37", "human37"}:
        return "GRCh37"
    if text in {"hg38", "grch38", "b38", "human38"}:
        return "GRCh38"
    return ""


def _genome_builds_from_text(value: Any) -> Set[str]:
    text = str(value or "")
    if not text.strip():
        return set()
    return {
        build
        for build in (_normalize_genome_build_label(match.group(0)) for match in re.finditer(r"\b(?:hg19|hg38|grch37|grch38)\b", text, flags=re.IGNORECASE))
        if build
    }


def _collect_genome_builds_from_object(value: Any) -> Set[str]:
    """Collect operative build declarations, excluding narrative evidence.

    An accession-identification rationale can cite a different assembly's
    archive without importing any coordinates from that assembly. Treating
    every build name in such prose as a coordinate frame creates an
    unresolvable clarification loop even when all design data use one build.
    """
    builds: Set[str] = set()
    if isinstance(value, dict):
        for key, nested in value.items():
            key_norm = str(key or "").strip().lower()
            if key_norm in {
                "rationale", "reason", "notes", "description", "evidence",
                "evidence_refs", "citations", "provenance", "source_quote",
                "source_quotes", "resolution_notes", "mapping_notes",
            }:
                continue
            if key_norm in {
                "genome_build",
                "assembly",
                "assembly_name",
                "reference_build",
                "reference_genome",
                "coordinate_build",
                "platform",
            }:
                build = _normalize_genome_build_label(nested)
                if build:
                    builds.add(build)
                builds.update(_genome_builds_from_text(nested))
            builds.update(_collect_genome_builds_from_object(nested))
    elif isinstance(value, list):
        for nested in value:
            builds.update(_collect_genome_builds_from_object(nested))
    elif isinstance(value, str):
        # Free-text coordinate specifications remain relevant; unrelated
        # build mentions in labels, summaries, and history do not.
        if re.search(
            r"\b(?:chr[0-9A-Za-z_.]+|[0-9]{1,2}|X|Y|MT|M)\s*:\s*\d[\d,]*",
            value,
            flags=re.IGNORECASE,
        ):
            builds.update(_genome_builds_from_text(value))
    return builds


def _mixed_genome_build_validation_entry(
    request_envelope: Dict[str, Any],
    task: Dict[str, Any],
    context: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    from ..coordinate_conversion import conversion_plan_builds, assembly_name
    active_goal = context.get("structured_goal") or request_envelope.get("structured_goal") or {}
    conversion = conversion_plan_builds(active_goal)
    if conversion:
        source_builds, cleaned, target_build = conversion
        remaining = {assembly_name(v) for v in _collect_genome_builds_from_object(cleaned)}
        requested = {assembly_name(v) for v in _genome_builds_from_text(request_envelope.get("request_text"))}
        if remaining.issubset({target_build}) and requested.issubset(source_builds):
            # Original build labels stay in source constraints. Only the later
            # materializer may emit target-build rows, backed by actual chains.
            return None
    builds = set()
    builds.update(_genome_builds_from_text(request_envelope.get("request_text")))
    builds.update(_collect_genome_builds_from_object(request_envelope.get("structured_goal")))
    builds.update(_collect_genome_builds_from_object(task))
    builds.update(_collect_genome_builds_from_object(context))
    if len(builds) <= 1:
        return None
    display = "/".join(sorted(builds))
    return {
        "issue": "mixed_genome_build_coordinates",
        "question": (
            "This request includes coordinates from multiple genome builds "
            f"({display}; e.g. hg19/GRCh37 and hg38/GRCh38). Which single coordinate "
            "build should I use for design, or should specific intervals be converted before tiling? "
            "Are the written intervals zero-based half-open (BED) or one-based inclusive?"
        ),
        "reason": "Design execution cannot safely combine genomic coordinates from different genome builds.",
    }


def _canonical_design_goal_contract_issues(
    structured_goal: Dict[str, Any],
) -> List[str]:
    """Return schema paths that require an evidence-backed model repair."""
    from . import chemistry as chemistry_profiles
    from ..goal_contract import CANONICAL_TARGET_TYPES
    if not isinstance(structured_goal, dict):
        return ["context.structured_goal"]
    programs = structured_goal.get("design_programs")
    if not isinstance(programs, list) or not programs:
        return ["context.structured_goal.design_programs"]

    from ..species_targets import scope_contract_errors
    issues = [f"context.structured_goal.{field}" for field in scope_contract_errors(structured_goal)]
    from ..transcript_roles import knockdown_preservation_conflicts
    issues.extend(f"context.structured_goal.{field}"
                  for field in knockdown_preservation_conflicts(structured_goal))
    issues.extend(f"context.structured_goal.{field}"
                  for field in chemistry_profiles._chemistry_policy_conflicts(structured_goal))
    from ..role_selection import selection_scope_conflicts
    issues.extend(f"context.structured_goal.{field}"
                  for field in selection_scope_conflicts(structured_goal))
    if (structured_goal.get('aso_overlap_requirement') is not None
            and structured_goal['aso_overlap_requirement'] not in {'any_overlap', 'full_containment', 'contains_feature'}):
        issues.append('context.structured_goal.aso_overlap_requirement')
    for index, program in enumerate(programs):
        prefix = f"context.structured_goal.design_programs[{index}]"
        if not isinstance(program, dict):
            issues.append(prefix)
            continue
        for field in ("program_id", "label", "modality", "intent", "objective"):
            if program.get(field) in (None, "", [], {}):
                issues.append(f"{prefix}.{field}")
        modality = str(program.get("modality") or "").strip().lower()
        if modality and modality not in {"steric", "gapmer"}:
            issues.append(f"{prefix}.modality")
        intent = str(program.get("intent") or "").strip().lower()
        if intent == 'binding' and ('start' in program or 'end' in program):
            for field in ('start', 'end', 'coordinate_space', 'coordinate_convention'):
                if program.get(field) is None:
                    issues.append(f'{prefix}.{field}')
        if intent and intent not in {"knockdown", "splice_modulation", "binding"}:
            issues.append(f"{prefix}.intent")
        desired_delta = str(program.get("desired_delta") or "").strip().lower()
        if desired_delta and desired_delta not in {"increase", "decrease"}:
            issues.append(f"{prefix}.desired_delta")
        elif intent in {"knockdown", "splice_modulation"} and desired_delta not in {
            "increase",
            "decrease",
        }:
            issues.append(f"{prefix}.desired_delta")
        if "length" in program and _coerce_positive_int(program.get("length")) is None:
            issues.append(f"{prefix}.length")
        if program.get("target_type") and (not isinstance(program["target_type"], str) or program["target_type"] not in CANONICAL_TARGET_TYPES):
            issues.append(f"{prefix}.target_type")
        from ..transcript_chooser_agent import extract_transcript_accessions
        if len(extract_transcript_accessions(program.get('transcript_id'))) > 1:
            issues.append(f'{prefix}.transcript_id')
        desired_effect = str(program.get("desired_effect") or "").strip().lower()
        if desired_effect and desired_effect not in {"inclusion", "skipping"}:
            issues.append(f"{prefix}.desired_effect")
        if desired_effect in {"inclusion", "skipping"}:
            expected_delta = (
                "increase" if desired_effect == "inclusion" else "decrease"
            )
            if (
                _design_program_direction_is_exon_level(program)
                and desired_delta != expected_delta
            ):
                issues.append(f"{prefix}.desired_delta")
            if program.get("run_splice_router") is not True:
                issues.append(f"{prefix}.run_splice_router")
            if type(program.get("run_splice_eval")) is not bool:
                issues.append(f"{prefix}.run_splice_eval")
            site_kind = str(program.get("site_kind") or "").strip().lower()
            if site_kind not in {"acceptor", "donor", "both"}:
                issues.append(f"{prefix}.site_kind")
        if intent == "splice_modulation":
            window_anchors: Set[str] = set()
            raw_constraints = program.get("region_constraints")
            for constraint in (
                raw_constraints if isinstance(raw_constraints, list) else []
            ):
                if not isinstance(constraint, dict):
                    continue
                window = constraint.get("splice_relative_window")
                if not isinstance(window, dict):
                    continue
                anchor = str(window.get("anchor_site") or "").strip().lower()
                if anchor in {"acceptor", "donor"}:
                    window_anchors.add(anchor)
            if window_anchors:
                expected_site_kind = (
                    next(iter(window_anchors))
                    if len(window_anchors) == 1
                    else "both"
                )
                if str(program.get("site_kind") or "").strip().lower() != expected_site_kind:
                    issues.append(f"{prefix}.site_kind")

    constraints = (
        structured_goal.get("constraints")
        if isinstance(structured_goal.get("constraints"), dict)
        else {}
    )
    allele_specific = (
        constraints.get("allele_specific")
        if isinstance(constraints.get("allele_specific"), dict)
        else {}
    )
    patient_variant = (
        structured_goal.get("patient_variant")
        if isinstance(structured_goal.get("patient_variant"), dict)
        else {}
    )
    # A variant can define the patient reference or a measured outcome. Only a
    # declared selection policy requests discrimination between alleles.
    has_allele_specific_signal = "allele_specific" in constraints
    if has_allele_specific_signal:
        for field in ("notation", "kind"):
            if patient_variant.get(field) in (None, "", [], {}):
                issues.append(f"context.structured_goal.patient_variant.{field}")
        for field in (
            "target_allele",
            "non_target_allele",
            "require_variant_overlap",
        ):
            value = allele_specific.get(field)
            if value in (None, "", [], {}) and value is not False:
                issues.append(
                    f"context.structured_goal.constraints.allele_specific.{field}"
                )
        overlap_path = (
            "context.structured_goal.constraints.allele_specific."
            "require_variant_overlap"
        )
        if (
            type(allele_specific.get("require_variant_overlap")) is not bool
            and overlap_path not in issues
        ):
            issues.append(overlap_path)

    valid_programs = [
        program
        for program in programs
        if isinstance(program, dict)
    ]
    program_intents = {
        str(program.get("intent") or "").strip().lower()
        for program in valid_programs
        if str(program.get("intent") or "").strip().lower()
        in {"knockdown", "splice_modulation", "binding"}
    }
    top_level_intent = str(structured_goal.get("intent") or "").strip().lower()

    evaluation_targets = structured_goal.get("evaluation_targets")
    if isinstance(evaluation_targets, list):
        for index, target in enumerate(evaluation_targets):
            if not isinstance(target, dict):
                issues.append(
                    f"context.structured_goal.evaluation_targets[{index}]"
                )
                continue
            if target.get("target_type") and (not isinstance(target["target_type"], str) or target["target_type"] not in CANONICAL_TARGET_TYPES):
                issues.append(f"context.structured_goal.evaluation_targets[{index}].target_type")
                # The existing evidence-backed repair loop resolves this field.
                # Do not infer a different biological entity from an unknown
                # category and then report an unrelated isoform-objective error.
                continue
            for field in evaluation_target_direction_issues(target):
                issues.append(
                    f"context.structured_goal.evaluation_targets[{index}].{field}"
                )
            desired_delta = str(target.get("desired_delta") or "").strip().lower()
            desired_effect = str(target.get("desired_effect") or "").strip().lower()
            if desired_effect and desired_effect not in {"inclusion", "skipping"}:
                issues.append(
                    f"context.structured_goal.evaluation_targets[{index}].desired_effect"
                )
            if (
                desired_effect in {"inclusion", "skipping"}
                and _evaluation_target_direction_is_exon_level(target)
            ):
                expected_delta = (
                    "increase" if desired_effect == "inclusion" else "decrease"
                )
                if desired_delta != expected_delta:
                    issues.append(
                        "context.structured_goal.evaluation_targets"
                        f"[{index}].desired_delta"
                    )
    splice_objectives = structured_goal.get("splice_isoform_objectives")
    if isinstance(splice_objectives, list):
        for index, objective in enumerate(splice_objectives):
            if not isinstance(objective, dict):
                issues.append(
                    f"context.structured_goal.splice_isoform_objectives[{index}]"
                )
                continue
            desired_abundance = str(
                objective.get("desired_abundance") or ""
            ).strip().lower()
            if desired_abundance not in {"increase", "decrease"}:
                issues.append(
                    "context.structured_goal.splice_isoform_objectives"
                    f"[{index}].desired_abundance"
                )
            desired_effect = str(
                objective.get("desired_effect") or ""
            ).strip().lower()
            if desired_effect and desired_effect not in {"inclusion", "skipping"}:
                issues.append(
                    "context.structured_goal.splice_isoform_objectives"
                    f"[{index}].desired_effect"
                )
            objective_scope = str(
                objective.get("objective_scope") or ""
            ).strip().lower()
            if (
                objective_scope == "default_exon_context"
                and desired_effect in {"inclusion", "skipping"}
            ):
                expected_abundance = (
                    "increase" if desired_effect == "inclusion" else "decrease"
                )
                if desired_abundance != expected_abundance:
                    issues.append(
                        "context.structured_goal.splice_isoform_objectives"
                        f"[{index}].desired_abundance"
                    )
            role = str(objective.get("role") or "").strip().lower()
            if role and role not in {"beneficial", "pathogenic", "context"}:
                issues.append(
                    "context.structured_goal.splice_isoform_objectives"
                    f"[{index}].role"
                )

    route_targets = [
        target
        for target in (
            evaluation_targets if isinstance(evaluation_targets, list) else []
        )
        if isinstance(target, dict)
        and str(target.get("objective_type") or "").strip().lower() == "route_target"
        and (not target.get("target_type") or (isinstance(target.get("target_type"), str) and target["target_type"] in CANONICAL_TARGET_TYPES))
    ]
    objective_rows = (
        [
            (index, item)
            for index, item in enumerate(splice_objectives)
            if isinstance(item, dict)
        ]
        if isinstance(splice_objectives, list)
        else []
    )
    for program in valid_programs:
        if str(program.get("intent") or "").strip().lower() != "splice_modulation":
            continue
        if program.get("target_type") in {
            "exon", "splice_junction", "splice_acceptor", "splice_donor",
            "splice_site", "splice_site_window",
        }:
            # A neighboring knockdown branch may name the same transcript as
            # an abundance target. It does not turn this structural program's
            # exon reference into a specific-transcript abundance objective.
            continue
        # A transcript accession is the narrower executable identity when a
        # program also carries a human-readable isoform label. Requiring one
        # objective to be both ``specific_transcript`` and ``specific_isoform``
        # makes the canonical contract impossible to satisfy. Validate the
        # strongest available identity; the descriptive label remains useful
        # for route matching and reporting without changing objective scope.
        identity_requirements = (
            [("transcript_id", "specific_transcript")]
            if str(program.get("transcript_id") or "").strip()
            else [("isoform_label", "specific_isoform")]
        )
        for identity_field, expected_scope in identity_requirements:
            identity = str(program.get(identity_field) or "").strip()
            if not identity:
                continue
            normalized_identity = identity.casefold()
            has_matching_route_target = any(
                str(target.get(identity_field) or "").strip().casefold()
                == normalized_identity
                and not _evaluation_target_uses_reference_transcript(
                    target, structured_goal
                )
                for target in route_targets
            )
            if not has_matching_route_target:
                continue
            matching_objectives = [
                (index, objective)
                for index, objective in objective_rows
                if str(objective.get(identity_field) or "").strip().casefold()
                == normalized_identity
            ]
            if not matching_objectives:
                issues.append("context.structured_goal.splice_isoform_objectives")
                continue
            desired_delta = str(program.get("desired_delta") or "").strip().lower()
            for objective_index, objective in matching_objectives:
                if (
                    str(objective.get("objective_scope") or "").strip().lower()
                    != expected_scope
                ):
                    issues.append(
                        "context.structured_goal.splice_isoform_objectives"
                        f"[{objective_index}].objective_scope"
                    )
                if desired_delta in {"increase", "decrease"} and (
                    str(objective.get("desired_abundance") or "").strip().lower()
                    != desired_delta
                ):
                    issues.append(
                        "context.structured_goal.splice_isoform_objectives"
                        f"[{objective_index}].desired_abundance"
                    )

    if (
        len(program_intents) == 1
        and top_level_intent
        and top_level_intent != next(iter(program_intents))
    ):
        issues.append("context.structured_goal.intent")

    return list(dict.fromkeys(issues))


def _evaluation_target_uses_reference_transcript(
    target: Dict[str, Any], structured_goal: Dict[str, Any]
) -> bool:
    """Distinguish a feature's transcript reference from an abundance target.

    Typed exon/junction targets use their transcript accession to locate the
    feature. Legacy targets without a type need both an exact reference lock
    and a matching, explicitly structural objective before that interpretation
    is safe. A named transcript/isoform outcome keeps its abundance contract.
    """
    target_type = str(target.get("target_type") or "").strip().lower()
    if target_type in {
        "exon", "splice_junction", "splice_acceptor", "splice_donor",
        "splice_site", "splice_site_window",
    }:
        return True
    if target_type or target.get("isoform_label"):
        return False
    transcript = str(target.get("transcript_id") or "").strip()
    lock = structured_goal.get("transcript_lock")
    if not (
        transcript
        and isinstance(lock, dict)
        and lock.get("kind") == "explicit_id"
        and str(lock.get("value") or "").strip().casefold()
        == transcript.casefold()
    ):
        return False
    exon = target.get("exon_label")
    if exon in (None, "", [], {}):
        return False
    effect = str(target.get("desired_effect") or "").strip().lower()
    if effect not in {"inclusion", "skipping"}:
        return False
    for objective in structured_goal.get("splice_isoform_objectives") or []:
        if not isinstance(objective, dict):
            continue
        if objective.get("objective_scope") != "default_exon_context":
            continue
        if any(objective.get(key) for key in (
            "transcript_id", "isoform_label", "reference_accession"
        )):
            continue
        if (
            str(objective.get("exon_label") or "").strip() == str(exon).strip()
            and objective.get("desired_effect") == effect
            and objective.get("desired_abundance") == target.get("desired_delta")
        ):
            return True
    return False


def _evaluation_target_direction_is_exon_level(
    target: Dict[str, Any],
) -> bool:
    """Return whether ``desired_delta`` describes usage of the exon itself.

    A splice effect and an abundance outcome can legitimately point in opposite
    directions: skipping a poison exon can increase a productive transcript or
    isoform cohort.  The deterministic pairing between ``desired_effect`` and
    ``desired_delta`` is therefore sound only when the target identity is the
    exon, not when the target is a transcript or isoform abundance outcome.

    Prefer the explicit target type over context fields. An exon target may
    carry a transcript accession to locate that exon. Without a target type,
    transcript/isoform identity retains the conservative abundance interpretation.
    """

    target_type = str(target.get("target_type") or "").strip().lower()
    if target_type == "exon":
        return True
    if any(
        target.get(field) not in (None, "", [], {})
        for field in ("transcript_id", "isoform_label")
    ):
        return False
    if target_type in {
        "transcript",
        "transcript_cohort",
        "isoform",
        "isoform_cohort",
    }:
        return False
    return any(
        target.get(field) not in (None, "", [], {})
        for field in (
            "exon_label",
            "requested_exon_label",
            "resolved_transcript_exon_index",
        )
    )


def _design_program_direction_is_exon_level(
    program: Dict[str, Any],
) -> bool:
    """Return whether a program's delta denotes usage of the exon itself.

    ``desired_effect`` is the requested exon-level outcome. ``desired_delta``
    is the direction of the feature targeted by one design branch.  A branch
    that decreases an alternative splice site can increase inclusion of the
    requested exon, so the two directions are coupled only when the program
    explicitly targets exon usage rather than a transcript, isoform, or splice
    site.  This mirrors the identity-scoped validation used for evaluation
    targets and prevents a valid route from being rewritten to match an
    unrelated top-level outcome.
    """

    if any(
        program.get(field) not in (None, "", [], {})
        for field in ("transcript_id", "isoform_label")
    ):
        return False
    target_type = str(program.get("target_type") or "").strip().lower()
    if target_type in {
        "transcript",
        "transcript_cohort",
        "isoform",
        "isoform_cohort",
        "splice_acceptor",
        "splice_donor",
        "splice_site",
        "splice_site_window",
    }:
        return False
    site_kind = str(program.get("site_kind") or "").strip().lower()
    if site_kind in {"acceptor", "donor"}:
        return False
    if target_type == "exon":
        return True
    if any(
        program.get(field) not in (None, "", [], {})
        for field in (
            "exon_label",
            "exon_labels",
            "requested_exon_label",
            "resolved_transcript_exon_index",
        )
    ):
        return True
    # With no narrower structured identity, a splice program's inclusion or
    # skipping effect is necessarily the exon-level outcome represented by the
    # program itself.
    return True


def _design_goal_execution_contract_issues(
    structured_goal: Dict[str, Any],
) -> List[str]:
    """Return canonical paths still required by the child design runtime.

    The sparse canonical schema intentionally permits goals while they are being
    synthesized.  Before a design task is declared runnable, however, the parent
    contract must guarantee that child-runtime required fields can be
    materialized.  A structured multi-species scope is sufficient because the
    contract finalizer deterministically selects one member as the scalar anchor.
    """

    if not isinstance(structured_goal, dict):
        return []
    # Species becomes a concrete child-runtime obligation once the goal has a
    # resolvable biological target.  Goals still awaiting target materialization
    # are handled by their own target-resolution boundary.
    if not (
        str(structured_goal.get("gene_symbol") or "").strip()
        or str(structured_goal.get("gene_id") or "").strip()
    ):
        return []
    if request_contracts._request_contract_anchor_species({}, structured_goal):
        return []
    return ["context.structured_goal.species"]


def _request_validation_summary(
    request_envelope: Dict[str, Any], *, completed_task_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    tasks = [task for task in (request_envelope.get("tasks") or []) if isinstance(task, dict)]
    design_task_count = sum(1 for task in tasks if task_dependencies._normalize_task_type_value(task.get("task_type")) == "design_new_asos")
    task_ids = {str(task.get("task_id") or "").strip() for task in tasks if str(task.get("task_id") or "").strip()}
    task_type_by_id = {
        str(task.get("task_id") or "").strip(): task_dependencies._normalize_task_type_value(task.get("task_type"))
        for task in tasks
        if str(task.get("task_id") or "").strip()
    }
    dependency_map: Dict[str, Set[str]] = {}
    for dep in request_contracts._normalize_request_dependencies(request_envelope.get("task_dependencies"), task_ids, tasks):
        dependency_map.setdefault(str(dep.get("downstream_task_id") or "").strip(), set()).add(str(dep.get("upstream_task_id") or "").strip())

    task_validation: Dict[str, Dict[str, Any]] = {}
    blocked_task_ids: List[str] = []
    invalid_task_ids: List[str] = []
    clarification_queue: List[Dict[str, Any]] = []
    runnable_task_ids: List[str] = []
    explicit_blocked_by_id = _explicit_blocked_tasks_by_id(request_envelope, task_ids)
    orphan_blocked_tasks = _orphan_blocked_tasks(request_envelope, task_ids)

    for task in tasks:
        task_id = str(task.get("task_id") or "").strip()
        task_type = task_dependencies._normalize_task_type_value(task.get("task_type"))
        context = _task_context_from_request_envelope(request_envelope, task)
        artifact_refs = _task_context_artifact_refs(context)
        artifact_availability = file_inventory._artifact_ref_availability(artifact_refs)
        usable_artifact_refs = artifact_availability.get("usable") or []
        missing_artifact_refs = artifact_availability.get("missing_local") or []
        has_usable_artifact_refs = bool(usable_artifact_refs)
        provided_asos = _task_context_provided_asos(context)
        has_target_context = _task_has_target_context(context)
        deps = sorted(dependency_map.get(task_id, set()))
        design_dependency_ids = [dep for dep in deps if task_type_by_id.get(dep) == "design_new_asos"]
        has_design_dependency = bool(design_dependency_ids)
        has_generated_design_output = has_design_dependency and any(
            isinstance(output, dict)
            and str(output.get("task_id") or "").strip() in design_dependency_ids
            and str(output.get("path") or "").strip()
            for output in request_envelope.get("final_outputs") or []
        )
        has_multiset_design_dependency = any(
            _design_task_declares_multiple_generated_sets(upstream_task)
            for upstream_task in tasks
            if isinstance(upstream_task, dict)
            and str(upstream_task.get("task_id") or "").strip() in design_dependency_ids
        )
        has_artifact_dependency = any(task_type_by_id.get(dep) == "analyze_artifact" for dep in deps)
        evaluation_dependency_ids = [dep for dep in deps if task_type_by_id.get(dep) == 'evaluate_existing_aso_set']
        issues: List[str] = []
        repairable_issues: List[str] = []
        questions: List[str] = []
        reason = ""
        status = "runnable"
        missing = []
        if task_id not in (completed_task_ids or ()):
            if task_type in {"analyze_artifact", "answer_question", "sandbox_analysis"}:
                missing = file_inventory._missing_analysis_inputs(context)
            elif task_type in {"evaluate_existing_aso_set", "compare_aso_sets", "trace_filter_decisions"}:
                missing = file_inventory._missing_candidate_tables(context)
        if missing and deps:
            upstream = model_calls._upstream_task_ids(task_id, dependency_map)
            future_outputs = {
                str(input_paths._artifact_ref_path(output["path"]))
                for output in request_envelope.get("final_outputs") or []
                if isinstance(output, dict) and output.get("task_id") in upstream
                and isinstance(output.get("path"), str) and Path(output["path"]).is_absolute()
            }
            missing = [path for path in missing if path not in future_outputs]

        if task_type not in task_dependencies._SUPPORTED_V3_TASK_TYPES:
            issues.append("unsupported_task_type")
            questions.append(
                "This request includes an unsupported task type. Please restate that step as one of: "
                + ", ".join(sorted(task_dependencies._SUPPORTED_V3_TASK_TYPES))
                + "."
            )
            reason = f"Unsupported task type `{task_type}` in request graph."
            status = "blocked"
        elif task_type == "design_new_asos":
            structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
            if _is_placeholder_default_design_task(request_envelope, task, context):
                status = "runnable"
            else:
                build_issue = _mixed_genome_build_validation_entry(request_envelope, task, context)
                if build_issue:
                    issues.append(str(build_issue["issue"]))
                    questions.append(str(build_issue["question"]))
                    reason = str(build_issue["reason"])
                    status = "blocked"
                context_goal = deepcopy(structured_goal) if isinstance(structured_goal, dict) else {}
                for field in ("gene_symbol", "gene_id", "species", "target_context"):
                    value = context.get(field)
                    if value not in (None, "", [], {}) and context_goal.get(field) in (None, "", [], {}):
                        context_goal[field] = deepcopy(value)
                context_issue = _target_context_validation_issue(context_goal)
                if context_issue:
                    issues.append(context_issue)
                    questions.append(_target_context_clarification_question(context_goal))
                    if not reason:
                        reason = "Design execution requires a concrete biological target context."
                    status = "blocked"
                elif not (structured_goal or has_target_context):
                    issues.append("design_context_missing")
                    questions.append("What gene, species, or target objective should I use for this design task?")
                    if not reason:
                        reason = "Scoped design execution needs task-local target context or a structured goal."
                    status = "blocked"
                if structured_goal:
                    from ..species_targets import anchor_conflict
                    if anchor_conflict(context, structured_goal):
                        repairable_issues.append("context.species")
                    repairable_issues.extend(
                        _canonical_design_goal_contract_issues(structured_goal)
                    )
                repairable_issues.extend(
                    _design_goal_execution_contract_issues(context_goal)
                )
        elif missing:
            # Ask for the actual source once. Revalidate its contents and any
            # unresolved context after it arrives, even if a preview was supplied.
            issues.append("artifact_refs_unavailable")
            questions.append(file_inventory._missing_artifact_refs_question(missing))
            reason = "The task needs the referenced input before it can produce the requested result."
            status = "blocked"
        elif task_type in {"analyze_artifact", "answer_question", "sandbox_analysis"}:
            if (task_type == "analyze_artifact" and not artifact_refs
                  and not file_inventory._analysis_local_inputs(context) and not has_generated_design_output):
                issues.append("artifact_refs_missing")
                questions.append("Which run directory or artifact path should I inspect?")
                reason = "Artifact analysis requires a concrete artifact or run reference."
                status = "blocked"
        elif task_type == "evaluate_existing_aso_set":
            if not provided_asos and not has_design_dependency:
                issues.append("provided_asos_missing")
                questions.append("Please provide the ASO sequence or sequences you want me to evaluate.")
            if artifact_refs and missing_artifact_refs and not has_usable_artifact_refs:
                issues.append("artifact_refs_unavailable")
                questions.append(file_inventory._missing_artifact_refs_question(missing_artifact_refs))
            if not (has_target_context or has_usable_artifact_refs or design_task_count > 0 or has_design_dependency or has_artifact_dependency):
                issues.append("evaluation_context_missing")
                questions.append("What target gene, transcript, or species should I use to evaluate these ASOs?")
            if issues:
                reason = "Existing-ASO evaluation is missing required context."
                status = "blocked"
        elif task_type in {"compare_aso_sets", "trace_filter_decisions"}:
            has_upstream_aso_sets = (
                task_type == "compare_aso_sets"
                and _task_declares_upstream_aso_set_inputs(task, context)
            )
            has_generated_set_pair = task_type == "compare_aso_sets" and (
                has_upstream_aso_sets
                or len(design_dependency_ids) >= 2
                or has_multiset_design_dependency
                or _task_generated_branch_input_count(task) >= 2
                # A native evaluation produces the submitted observations for
                # comparison. They need not be duplicated in this task's input.
                or (has_design_dependency and len(evaluation_dependency_ids) == 1)
            )
            if not provided_asos and not has_generated_set_pair:
                issues.append("provided_asos_missing")
                questions.append("Please provide the ASO sequence or sequences you want me to compare and trace.")
            if (
                artifact_refs
                and missing_artifact_refs
                and not has_usable_artifact_refs
                and not (has_generated_set_pair or has_design_dependency)
            ):
                issues.append("artifact_refs_unavailable")
                questions.append(file_inventory._missing_artifact_refs_question(missing_artifact_refs))
            if not (has_usable_artifact_refs or design_task_count > 0 or has_design_dependency or has_artifact_dependency or has_upstream_aso_sets):
                issues.append("comparison_reference_missing")
                questions.append("What generated candidate source should I compare against: a new design request or an existing run/artifact path?")
            if issues:
                reason = "Comparison or filter tracing is missing a provided ASO set or candidate reference source."
                status = "blocked"

        explicit_block = explicit_blocked_by_id.get(task_id)
        deferred_explicit_block: Dict[str, Any] = {}
        explicit_block_resolved = _explicit_block_resolved_by_available_inputs(
            explicit_block,
            task_type=task_type,
            has_usable_artifact_refs=has_usable_artifact_refs,
            has_artifact_dependency=has_artifact_dependency,
        )
        defer_until_retrieval = (
            bool(explicit_block)
            and not explicit_block_resolved
            and task_type == "answer_question"
            and model_calls._answer_web_retrieval_requested(context)
        )
        if explicit_block and not explicit_block_resolved and status != "invalid":
            if defer_until_retrieval:
                deferred_explicit_block = deepcopy(explicit_block)
            else:
                for issue in explicit_block.get("missing_fields") or []:
                    text = str(issue or "").strip()
                    if text and text not in issues:
                        issues.append(text)
                for question in explicit_block.get("questions") or []:
                    text = str(question or "").strip()
                    if text and text not in questions:
                        questions.append(text)
                explicit_reason = str(explicit_block.get("reason") or "").strip()
                if explicit_reason:
                    reason = explicit_reason
                elif not reason:
                    reason = "Task has explicit blocking clarification requirements."
                status = "blocked"

        task_validation[task_id] = {
            "task_id": task_id,
            "task_type": task_type,
            "label": str(task.get("label") or "").strip() or task_type,
            "context": context,
            "status": status,
            "issues": issues,
            "repairable_issues": list(dict.fromkeys(repairable_issues)),
            "questions": questions,
            "reason": reason,
            "depends_on": deps,
        }
        if deferred_explicit_block:
            task_validation[task_id]["post_retrieval_clarification"] = deferred_explicit_block
        if status == "blocked":
            blocked_task_ids.append(task_id)
            clarification_queue.append(
                {
                    "task_id": task_id,
                    "label": str(task.get("label") or "").strip() or task_type,
                    "missing_fields": issues,
                    **({"unavailable_input_paths": missing} if missing else {}),
                    "questions": questions,
                    "reason": reason or "task_context_missing",
                }
            )
        elif status == "invalid":
            invalid_task_ids.append(task_id)
        else:
            runnable_task_ids.append(task_id)

    return {
        "tasks": task_validation,
        "blocked_task_ids": blocked_task_ids,
        "invalid_task_ids": invalid_task_ids,
        "clarification_queue": clarification_queue,
        "runnable_task_ids": runnable_task_ids,
        "orphan_blocked_tasks": orphan_blocked_tasks,
        "orphan_blocked_task_ids": [
            str(item.get("task_id") or "").strip()
            for item in orphan_blocked_tasks
            if str(item.get("task_id") or "").strip()
        ],
    }


def _request_envelope_validation_issues(request_envelope: Dict[str, Any]) -> List[str]:
    issues: List[str] = []
    summary = _request_validation_summary(request_envelope)
    if summary.get("orphan_blocked_tasks"):
        issues.append("blocked_task_missing_from_task_graph")
    task_entries = summary.get("tasks") if isinstance(summary.get("tasks"), dict) else {}
    for entry in task_entries.values():
        if not isinstance(entry, dict):
            continue
        for issue in entry.get("issues") or []:
            text = str(issue or "").strip()
            if text and text not in issues:
                issues.append(text)
        for issue in entry.get("repairable_issues") or []:
            text = str(issue or "").strip()
            if text and text not in issues:
                issues.append(text)
    return issues


def _clarification_questions_for_request_issues(
    issues: List[str],
    request_envelope: Dict[str, Any],
) -> List[str]:
    summary = _request_validation_summary(request_envelope)
    queue = summary.get("clarification_queue") if isinstance(summary.get("clarification_queue"), list) else []
    orphan_queue = summary.get("orphan_blocked_tasks") if isinstance(summary.get("orphan_blocked_tasks"), list) else []
    questions: List[str] = []
    for item in queue:
        if not isinstance(item, dict):
            continue
        for question in item.get("questions") or []:
            text = str(question or "").strip()
            if text:
                questions.append(text)
    for item in orphan_queue:
        if not isinstance(item, dict):
            continue
        for question in clarification_rules._normalize_questions_input(item.get("questions")):
            if question:
                questions.append(question)
    if not questions:
        for issue in issues:
            if issue == "artifact_refs_missing":
                questions.append("Which run directory or artifact path should I inspect?")
            elif issue == "artifact_refs_unavailable":
                questions.append(file_inventory._missing_artifact_refs_question())
            elif issue == "provided_asos_missing":
                questions.append("Please provide the ASO sequence or sequences you want me to evaluate.")
            elif issue == "evaluation_context_missing":
                questions.append("What target gene, transcript, or species should I use to evaluate these ASOs?")
            elif issue.startswith("context.structured_goal"):
                questions.append(
                    "Please provide the missing design detail required at the canonical JSON path "
                    f"{issue}."
                )
            elif issue == "comparison_reference_missing":
                questions.append("What generated candidate source should I compare against: a new design request or an existing run/artifact path?")
    return clarification_rules._dedupe_clarification_questions(questions)


def _validation_issue_topic_keywords(issue: str) -> Tuple[str, ...]:
    text = str(issue or "").strip().lower()
    if "target_context" in text or "target context" in text:
        return ("target context", "target_context", "biological target context", "cell type", "tissue")
    if text.startswith("artifact_refs"):
        return ("artifact", "path", "run directory", "prior run", "aso set source")
    if "gene_symbol" in text or "gene_id" in text:
        return ("gene", "symbol")
    if "isoform" in text or "splice" in text:
        return ("isoform", "splice", "exon")
    if "transcript" in text:
        return ("transcript",)
    if text == "provided_asos_missing":
        return ("aso sequence", "aso set", "provided aso")
    if text == "comparison_reference_missing":
        return ("compare", "candidate source", "generated", "artifact", "run")
    if text == "evaluation_context_missing":
        return ("target gene", "transcript", "species")
    return ()


def _merge_validation_questions_into_intake(
    intake_questions: List[str],
    validation: Dict[str, Any],
) -> List[str]:
    merged = [str(item).strip() for item in intake_questions if str(item).strip()]
    existing_text = "\n".join(merged).lower()
    queue = validation.get("clarification_queue") if isinstance(validation.get("clarification_queue"), list) else []
    sources = {path for item in queue if isinstance(item, dict) for path in item.get("unavailable_input_paths") or []}
    for item in queue:
        if not isinstance(item, dict):
            continue
        issues = [str(issue or "").strip() for issue in item.get("missing_fields") or [] if str(issue or "").strip()]
        paths = item.get("unavailable_input_paths") or []
        if paths and issues == ["artifact_refs_unavailable"]:
            # A generic mention of a file must not hide a second missing input.
            # A basename is sufficient only if it uniquely identifies one path.
            asked = "\n".join(merged)
            if all(path in asked or (
                sum(Path(src).name == Path(path).name for src in sources) == 1
                and re.search(r"(?<![\w.-])" + re.escape(Path(path).name) + r"(?![\w-])", asked)
            ) for path in paths):
                continue
        elif issues:
            covered = True
            for issue in issues:
                keywords = _validation_issue_topic_keywords(issue)
                if keywords and not any(keyword in existing_text for keyword in keywords):
                    covered = False
                    break
            if covered:
                continue
        for question in clarification_rules._normalize_questions_input(item.get("questions")):
            text = str(question or "").strip()
            if not text or text in merged:
                continue
            merged.append(text)
            existing_text = "\n".join(merged).lower()
    return clarification_rules._dedupe_clarification_questions(merged)


def _canonical_goal_path_tokens(path: Any) -> List[Any]:
    prefix = "context.structured_goal."
    text = str(path or "").strip()
    if not text.startswith(prefix):
        return []
    remainder = text[len(prefix):]
    tokens: List[Any] = []
    buffer = ""
    index = 0
    while index < len(remainder):
        character = remainder[index]
        if character == ".":
            if not buffer:
                return []
            tokens.append(buffer)
            buffer = ""
            index += 1
            continue
        if character == "[":
            if buffer:
                tokens.append(buffer)
                buffer = ""
            close_index = remainder.find("]", index + 1)
            if close_index < 0:
                return []
            raw_index = remainder[index + 1:close_index]
            if not raw_index.isdigit():
                return []
            tokens.append(int(raw_index))
            index = close_index + 1
            if index < len(remainder) and remainder[index] == ".":
                index += 1
            continue
        buffer += character
        index += 1
    if buffer:
        tokens.append(buffer)
    return tokens


def _task_canonical_goal_path_is_resolved(
    task: Dict[str, Any],
    path: Any,
) -> bool:
    tokens = _canonical_goal_path_tokens(path)
    if not tokens or not isinstance(task, dict):
        return False
    context = task.get("context") if isinstance(task.get("context"), dict) else {}
    goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    if str(path or "").strip() in _canonical_design_goal_contract_issues(goal):
        return False
    value: Any = goal
    for token in tokens:
        if isinstance(token, int):
            if not isinstance(value, list) or token >= len(value):
                return False
            value = value[token]
        else:
            if not isinstance(value, dict) or token not in value:
                return False
            value = value[token]
    return value not in (None, "", [], {})


def _resolved_declared_contract_blocks(
    request_envelope: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool]:
    envelope = deepcopy(request_envelope)
    tasks = {
        str(task.get("task_id") or "").strip(): task
        for task in envelope.get("tasks") or []
        if isinstance(task, dict) and str(task.get("task_id") or "").strip()
    }
    declared_contract_paths = 0
    resolved_contract_paths = 0
    retained: List[Dict[str, Any]] = []
    for raw_block in envelope.get("blocked_tasks") or []:
        if not isinstance(raw_block, dict):
            continue
        block = deepcopy(raw_block)
        task = tasks.get(str(block.get("task_id") or "").strip())
        unresolved_fields: List[str] = []
        for raw_path in block.get("missing_fields") or []:
            path = str(raw_path or "").strip()
            if not path:
                continue
            if path.startswith("context.structured_goal."):
                declared_contract_paths += 1
                if isinstance(task, dict) and _task_canonical_goal_path_is_resolved(
                    task,
                    path,
                ):
                    resolved_contract_paths += 1
                    continue
            unresolved_fields.append(path)
        if unresolved_fields:
            block["missing_fields"] = unresolved_fields
            retained.append(block)
    if retained:
        envelope["blocked_tasks"] = retained
    else:
        envelope.pop("blocked_tasks", None)
    all_declared_resolved = bool(
        declared_contract_paths
        and declared_contract_paths == resolved_contract_paths
    )
    return envelope, all_declared_resolved
