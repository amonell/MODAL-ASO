"""Localize validation issues and audit submitted evidence."""

import asyncio
import json
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifact_paths as input_paths, artifacts as file_inventory, clarifications as clarification_rules,
    goal_validation as goal_checks, task_graph as task_dependencies,
)
from aso_agents.goal_contract import (
    canonical_goal_destination_catalog, canonical_goal_field_registry, CANONICAL_GOAL_FIELD_SCHEMAS,
    canonical_goal_requirement_catalog, canonical_structured_goal_schema,
    canonical_task_context_field_registry, canonical_task_context_schema, CANONICAL_TASK_TYPES,
)
from aso_agents.program_domains import program_length_audit_obligations
from aso_agents.region_audit import is_focused_region_audit, region_audit_obligations


def _json_pointer_escape(value: Any) -> str:
    return str(value).replace("~", "~0").replace("/", "~1")


def _json_pointer_tokens(path: Any) -> List[str]:
    text = str(path or "")
    if not text.startswith("/"):
        return []
    tokens: List[str] = []
    for raw_token in text[1:].split("/"):
        token = ""
        index = 0
        while index < len(raw_token):
            character = raw_token[index]
            if character != "~":
                token += character
                index += 1
                continue
            if index + 1 >= len(raw_token):
                return []
            escaped = raw_token[index + 1]
            if escaped == "0":
                token += "~"
            elif escaped == "1":
                token += "/"
            else:
                return []
            index += 2
        tokens.append(token)
    return tokens


def _canonical_issue_expected_schema(path: str) -> Dict[str, Any]:
    field = str(path or "").rsplit(".", 1)[-1]
    return deepcopy(
        CANONICAL_GOAL_FIELD_SCHEMAS.get(field)
        or {"required": True}
    )


def _goal_contract_issue_records(
    request_envelope: Dict[str, Any],
    validation: Dict[str, Any],
) -> List[Dict[str, Any]]:
    from . import chemistry as chemistry_profiles, repair as goal_repair
    task_validation = (
        validation.get("tasks")
        if isinstance(validation.get("tasks"), dict)
        else {}
    )
    from ..transcript_roles import knockdown_preservation_conflicts
    from ..role_selection import selection_scope_conflicts
    records: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for task_index, task in enumerate(request_envelope.get("tasks") or []):
        if not isinstance(task, dict):
            continue
        task_id = str(task.get("task_id") or "").strip()
        entry = task_validation.get(task_id)
        if not isinstance(entry, dict):
            continue
        context = task.get("context") or {}
        role_conflicts = knockdown_preservation_conflicts(context.get("structured_goal"))
        chemistry_conflicts = chemistry_profiles._chemistry_policy_conflicts(context.get("structured_goal"))
        selection_conflicts = selection_scope_conflicts(context.get("structured_goal"))
        if "unsupported_task_type" in {
            str(issue or "").strip() for issue in entry.get("issues") or []
        }:
            pointer = f"/tasks/{task_index}/task_type"
            if pointer not in seen:
                seen.add(pointer)
                records.append(
                    {
                        "task_id": task_id,
                        "validation_issue": "unsupported_task_type",
                        "canonical_path": "task_type",
                        "json_pointer": pointer,
                        "required_operation": "replace",
                        "expected_schema": {
                            "type": "string",
                            "enum": sorted(CANONICAL_TASK_TYPES),
                        },
                    }
                )
        for issue in entry.get("repairable_issues") or []:
            issue_text = str(issue or "").strip()
            relative_tokens = goal_checks._canonical_goal_path_tokens(issue_text)
            context_field = issue_text.removeprefix("context.")
            context_schema = canonical_task_context_schema().get("properties", {}).get(context_field)
            if relative_tokens:
                pointer_tokens: List[Any] = ["tasks", task_index, "context", "structured_goal", *relative_tokens]
                expected_schema = _canonical_issue_expected_schema(issue_text)
            elif issue_text.startswith("context.") and isinstance(context_schema, dict):
                pointer_tokens = ["tasks", task_index, "context", context_field]
                expected_schema = deepcopy(context_schema)
            else:
                continue
            pointer = "/" + "/".join(
                _json_pointer_escape(token) for token in pointer_tokens
            )
            if pointer in seen:
                continue
            seen.add(pointer)
            exists, _current_value = goal_repair._json_pointer_value(
                request_envelope,
                [str(token) for token in pointer_tokens],
            )
            role_conflict = role_conflicts.get(issue_text.removeprefix("context.structured_goal."))
            semantic_conflict = (role_conflict or chemistry_conflicts.get(
                issue_text.removeprefix("context.structured_goal.")
            ) or selection_conflicts.get(issue_text.removeprefix("context.structured_goal.")))
            if role_conflict and isinstance(expected_schema, dict):
                expected_schema = deepcopy(expected_schema)
                value_schema = expected_schema.get("items") if expected_schema.get("type") == "array" else expected_schema
                if isinstance(value_schema, dict):
                    value_schema["not"] = {"enum": role_conflict["conflicting_target_values"]}
            records.append(
                {
                    "task_id": task_id,
                    "validation_issue": issue_text,
                    "canonical_path": issue_text,
                    "json_pointer": pointer,
                    "required_operation": "replace" if exists else "add",
                    "expected_schema": expected_schema,
                    **({"semantic_conflict": deepcopy(semantic_conflict)} if semantic_conflict else {}),
                }
            )
    return records


def _goal_validation_issue_instances(
    validation: Dict[str, Any],
    represented_issue_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    represented = {
        (
            str(record.get("task_id") or "").strip(),
            str(record.get("validation_issue") or "").strip(),
        )
        for record in represented_issue_records
        if isinstance(record, dict)
        and str(record.get("task_id") or "").strip()
        and str(record.get("validation_issue") or "").strip()
    }
    task_validation = (
        validation.get("tasks")
        if isinstance(validation.get("tasks"), dict)
        else {}
    )
    instances: List[Dict[str, Any]] = []
    for task_id, entry in task_validation.items():
        if not isinstance(entry, dict):
            continue
        normalized_task_id = str(task_id or "").strip()
        questions = [
            str(question or "").strip()
            for question in entry.get("questions") or []
            if str(question or "").strip()
        ]
        for issue in entry.get("issues") or []:
            issue_text = str(issue or "").strip()
            if (
                not issue_text
                or (normalized_task_id, issue_text) in represented
            ):
                continue
            instances.append(
                {
                    "issue_index": len(instances),
                    "task_id": normalized_task_id,
                    "task_type": str(entry.get("task_type") or "").strip(),
                    "validation_issue": issue_text,
                    "questions": questions,
                    "reason": str(entry.get("reason") or "").strip(),
                }
            )
    return instances


def _compact_localization_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    summary = {
        key: deepcopy(schema[key])
        for key in ("type", "enum", "const", "minimum", "maximum")
        if key in schema
    }
    required = schema.get("required")
    if isinstance(required, list) and required:
        summary["required"] = [str(item) for item in required]
    items = schema.get("items")
    if isinstance(items, dict):
        item_properties = items.get("properties")
        if isinstance(item_properties, dict):
            summary["item_fields"] = sorted(str(key) for key in item_properties)
        item_required = items.get("required")
        if isinstance(item_required, list) and item_required:
            summary["item_required"] = [str(item) for item in item_required]
    return summary


def _goal_validation_candidate_destinations(
    request_envelope: Dict[str, Any],
    issue_instances: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    issue_task_ids = {
        str(instance.get("task_id") or "").strip()
        for instance in issue_instances
        if isinstance(instance, dict)
        and str(instance.get("task_id") or "").strip()
    }
    goal_semantics = {
        str(entry.get("path_pattern") or "").strip(): str(
            entry.get("semantic_role") or ""
        ).strip()
        for entry in canonical_goal_field_registry()
        if isinstance(entry, dict)
    }
    context_semantics = {
        str(entry.get("path_pattern") or "").strip(): str(
            entry.get("semantic_role") or ""
        ).strip()
        for entry in canonical_task_context_field_registry()
        if isinstance(entry, dict)
    }
    goal_properties = canonical_structured_goal_schema().get("properties")
    context_properties = canonical_task_context_schema().get("properties")
    candidates: List[Dict[str, Any]] = []
    for task_index, task in enumerate(request_envelope.get("tasks") or []):
        if not isinstance(task, dict):
            continue
        task_id = str(task.get("task_id") or "").strip()
        if task_id not in issue_task_ids:
            continue
        is_design = (
            task_dependencies._normalize_task_type_value(task.get("task_type"))
            == "design_new_asos"
        )
        properties = goal_properties if is_design else context_properties
        if not isinstance(properties, dict):
            continue
        for field in sorted(properties):
            field_schema = properties.get(field)
            if not isinstance(field_schema, dict):
                continue
            if is_design:
                canonical_path = f"context.structured_goal.{field}"
                json_pointer = (
                    f"/tasks/{task_index}/context/structured_goal/"
                    f"{_json_pointer_escape(field)}"
                )
                semantic_role = goal_semantics.get(canonical_path, "")
                destination_scope = "structured_goal"
            else:
                canonical_path = f"tasks[*].context.{field}"
                json_pointer = (
                    f"/tasks/{task_index}/context/"
                    f"{_json_pointer_escape(field)}"
                )
                semantic_role = context_semantics.get(canonical_path, "")
                destination_scope = "task_context"
            candidates.append(
                {
                    "candidate_index": len(candidates),
                    "task_id": task_id,
                    "destination_scope": destination_scope,
                    "field_name": field,
                    "canonical_path": canonical_path,
                    "json_pointer": json_pointer,
                    "semantic_role": semantic_role,
                    "schema": _compact_localization_schema(field_schema),
                }
            )
    return candidates


def _goal_validation_localization_records(
    request_envelope: Dict[str, Any],
    issue_instances: List[Dict[str, Any]],
    candidate_destinations: List[Dict[str, Any]],
    localization: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from . import repair as goal_repair
    candidate_by_index = {
        candidate.get("candidate_index"): candidate
        for candidate in candidate_destinations
        if isinstance(candidate, dict)
        and isinstance(candidate.get("candidate_index"), int)
        and not isinstance(candidate.get("candidate_index"), bool)
    }
    verdict_by_issue = {
        verdict.get("issue_index"): verdict
        for verdict in localization.get("verdicts") or []
        if isinstance(verdict, dict)
        and isinstance(verdict.get("issue_index"), int)
        and not isinstance(verdict.get("issue_index"), bool)
    }
    goal_properties = canonical_structured_goal_schema().get("properties")
    context_properties = canonical_task_context_schema().get("properties")
    records: List[Dict[str, Any]] = []
    ledger: List[Dict[str, Any]] = []
    seen_pointers: Set[str] = set()
    for issue_index, issue in enumerate(issue_instances):
        verdict = verdict_by_issue.get(issue_index)
        selected_indexes = (
            verdict.get("candidate_indexes")
            if isinstance(verdict, dict)
            and str(verdict.get("resolution") or "").strip() == "localized"
            and isinstance(verdict.get("candidate_indexes"), list)
            else []
        )
        localized_pointers: List[str] = []
        for candidate_index in selected_indexes:
            candidate = candidate_by_index.get(candidate_index)
            if not isinstance(candidate, dict):
                continue
            pointer = str(candidate.get("json_pointer") or "").strip()
            field_name = str(candidate.get("field_name") or "").strip()
            scope = str(candidate.get("destination_scope") or "").strip()
            properties = (
                goal_properties
                if scope == "structured_goal"
                else context_properties
            )
            expected_schema = (
                properties.get(field_name)
                if isinstance(properties, dict)
                else None
            )
            if (
                not pointer
                or not isinstance(expected_schema, dict)
            ):
                continue
            localized_pointers.append(pointer)
            if pointer in seen_pointers:
                continue
            seen_pointers.add(pointer)
            exists, _current_value = goal_repair._json_pointer_value(
                request_envelope,
                _json_pointer_tokens(pointer),
            )
            records.append(
                {
                    "task_id": str(issue.get("task_id") or "").strip(),
                    "validation_issue": str(
                        issue.get("validation_issue") or ""
                    ).strip(),
                    "canonical_path": str(
                        candidate.get("canonical_path") or ""
                    ).strip(),
                    "json_pointer": pointer,
                    "required_operation": "replace" if exists else "add",
                    "expected_schema": deepcopy(expected_schema),
                }
            )
        ledger.append(
            {
                **deepcopy(issue),
                "localization": (
                    "localized" if localized_pointers else "unlocalized"
                ),
                "localized_json_pointers": localized_pointers,
                "localization_reason": str(
                    verdict.get("reason") if isinstance(verdict, dict) else ""
                ).strip(),
            }
        )
    return records, ledger


def _noncanonical_goal_field_findings(
    request_envelope: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Locate unknown goal keys without assigning alias semantics to them."""

    findings: List[Dict[str, Any]] = []
    root_schema = canonical_structured_goal_schema()

    def _walk(
        value: Any,
        schema: Dict[str, Any],
        pointer_tokens: List[Any],
        *,
        task_id: str,
    ) -> None:
        if isinstance(value, dict):
            properties = schema.get("properties")
            if not isinstance(properties, dict):
                return
            if schema.get("additionalProperties") is False:
                for key in sorted(value):
                    if key in properties:
                        continue
                    source_tokens = [*pointer_tokens, key]
                    findings.append(
                        {
                            "finding_index": len(findings),
                            "task_id": task_id,
                            "source_path": "/"
                            + "/".join(
                                _json_pointer_escape(token)
                                for token in source_tokens
                            ),
                            "parent_path": "/"
                            + "/".join(
                                _json_pointer_escape(token)
                                for token in pointer_tokens
                            ),
                            "field_name": str(key),
                            "value": deepcopy(value[key]),
                            "reason": "field_is_not_defined_in_canonical_goal_schema",
                        }
                    )
            for key, nested_value in value.items():
                nested_schema = properties.get(key)
                if isinstance(nested_schema, dict):
                    _walk(
                        nested_value,
                        nested_schema,
                        [*pointer_tokens, key],
                        task_id=task_id,
                    )
            return
        if isinstance(value, list) and isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                _walk(
                    item,
                    schema["items"],
                    [*pointer_tokens, index],
                    task_id=task_id,
                )

    for task_index, task in enumerate(request_envelope.get("tasks") or []):
        if not isinstance(task, dict):
            continue
        if task_dependencies._normalize_task_type_value(task.get("task_type")) != "design_new_asos":
            continue
        context = task.get("context") if isinstance(task.get("context"), dict) else {}
        goal = context.get("structured_goal")
        if not isinstance(goal, dict):
            continue
        _walk(
            goal,
            root_schema,
            ["tasks", task_index, "context", "structured_goal"],
            task_id=str(task.get("task_id") or "").strip(),
        )
    return findings


def _goal_audit_evidence_sources(
    request_text: str,
    qa_history: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    sources: List[Dict[str, str]] = []
    request_source = str(request_text or "").strip()
    if request_source:
        sources.append(
            {
                "evidence_id": "request",
                "kind": "user_request",
                "text": request_source,
            }
        )
    for index, entry in enumerate(qa_history or []):
        if not isinstance(entry, dict) or entry.get("answer_source") == "controller":
            continue
        for field in ("question", "answer"):
            text = str(entry.get(field) or "").strip()
            if not text:
                continue
            sources.append(
                {
                    "evidence_id": f"clarification.{index}.{field}",
                    "kind": f"clarification_{field}",
                    "text": text,
                }
            )
        for ref_index, evidence in enumerate(
            clarification_rules._resolved_clarification_evidence([entry])
        ):
            sources.append(
                {
                    "evidence_id": (
                        f"clarification.{index}.evidence.{ref_index}"
                    ),
                    "kind": "clarification_source_evidence",
                    "text": json.dumps(
                        evidence,
                        ensure_ascii=False,
                        sort_keys=True,
                        default=str,
                    ),
                }
            )
    return sources


def _extend_goal_audit_evidence_from_declared_artifacts(
    evidence_sources: List[Dict[str, str]],
    request_envelope: Dict[str, Any],
) -> None:
    """Expose declared local artifact contents as provenance-bound audit evidence."""

    # A shared file can be a lookup resource for design and an input to a
    # separate analysis. Preserve its normal preview in that case.
    declared_paths: Dict[str, bool] = {}
    for task in request_envelope.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        context = task.get("context") if isinstance(task.get("context"), dict) else {}
        design = task_dependencies._normalize_task_type_value(task.get("task_type")) == "design_new_asos"
        for ref in goal_checks._task_context_artifact_refs(context):
            declared_paths[ref] = declared_paths.get(ref, True) and design

    existing_texts = {
        str(item.get("text") or "")
        for item in evidence_sources
        if isinstance(item, dict)
    }
    next_index = sum(
        1
        for item in evidence_sources
        if isinstance(item, dict)
        and str(item.get("kind") or "") == "declared_task_artifact"
    )
    for ref, design_only in declared_paths.items():
        if not input_paths._artifact_ref_is_local_path(ref):
            continue
        path = input_paths._artifact_ref_path(ref)
        if not path.exists():
            continue
        preview = file_inventory._design_input_excerpt if design_only else file_inventory._artifact_excerpt
        artifact_entry = {
            "declared_ref": ref,
            "resolved_path": str(path),
            "is_dir": path.is_dir(),
            "excerpt": preview(path, max_chars=file_inventory._GOAL_ARTIFACT_PREVIEW_CHARS),
            "key_file_excerpts": (
                file_inventory._directory_key_artifact_excerpts(path, design_only=design_only)
                if path.is_dir()
                else {}
            ),
        }
        text = json.dumps(
            artifact_entry,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        if text in existing_texts:
            continue
        evidence_sources.append(
            {
                "evidence_id": f"artifact.{next_index}",
                "kind": "declared_task_artifact",
                "text": text,
            }
        )
        existing_texts.add(text)
        next_index += 1


def _goal_audit_prompt(
    *,
    request_envelope: Dict[str, Any],
    validation_issues: List[str],
    issue_records: List[Dict[str, Any]],
    evidence_sources: List[Dict[str, str]],
    validation_issue_ledger: Optional[List[Dict[str, Any]]] = None,
    semantic_audit: bool,
    post_repair_verification: bool = False,
    repair_feedback: Optional[List[Dict[str, Any]]] = None,
    unresolved_feedback: Optional[List[Dict[str, Any]]] = None,
    repair_cycle_history: Optional[List[Dict[str, Any]]] = None,
    latest_repair_transition: Optional[Dict[str, Any]] = None,
    required_goal_fields: Optional[List[str]] = None,
    semantic_scope_pointers: Optional[List[str]] = None,
) -> str:
    from . import planning_agents, repair as goal_repair
    design_goal_locations = []
    task_context_locations = []
    for task_index, task in enumerate(request_envelope.get("tasks") or []):
        if not isinstance(task, dict):
            continue
        task_type = task_dependencies._normalize_task_type_value(task.get("task_type"))
        if task_type != "design_new_asos":
            task_context_locations.append(
                {
                    "task_index": task_index,
                    "task_id": str(task.get("task_id") or "").strip(),
                    "task_type": task_type,
                    "json_pointer": f"/tasks/{task_index}/context",
                }
            )
            continue
        design_goal_locations.append(
            {
                "task_index": task_index,
                "task_id": str(task.get("task_id") or "").strip(),
                "json_pointer": (
                    f"/tasks/{task_index}/context/structured_goal"
                ),
            }
        )
    noncanonical_findings = (
        []
        if issue_records
        else _noncanonical_goal_field_findings(request_envelope)
    )
    missing_design_goal = any(
        task_dependencies._normalize_task_type_value(task.get("task_type")) == "design_new_asos"
        and not (
            isinstance(task.get("context"), dict)
            and isinstance(task["context"].get("structured_goal"), dict)
            and task["context"]["structured_goal"]
        )
        for task in (request_envelope.get("tasks") or [])
        if isinstance(task, dict)
    )
    allowed_nonempty_channels: List[str] = ["unresolved"]
    if noncanonical_findings:
        allowed_nonempty_channels.append("field_dispositions")
    else:
        if issue_records or (semantic_audit and not missing_design_goal):
            allowed_nonempty_channels.append("patches")
        if missing_design_goal:
            allowed_nonempty_channels.append("goal_replacements")
    requirement_catalog = canonical_goal_requirement_catalog()
    if required_goal_fields:
        requirement_catalog["context.structured_goal"] = sorted(
            set(requirement_catalog["context.structured_goal"]) | set(required_goal_fields))
    from ..region_overlap import constraint_execution_summary, effective_program_constraint_summary
    from ..goal_contract import REGION_CONSTRAINT_SCOPE_INSTRUCTIONS
    from ..coordinate_contract import coordinate_execution_summary, COORDINATE_ORIGIN_INSTRUCTIONS
    from ..splice_execution_meaning import splice_execution_meaning, SPLICE_EFFECT_SEMANTICS
    optional_remove_paths = set(goal_repair._canonical_optional_remove_paths(
        request_envelope, required_goal_fields=required_goal_fields,
    )) if issue_records else set()
    repair_options = []
    for record in issue_records:
        item = deepcopy(record)
        operation = item.get("required_operation")
        item["allowed_operations"] = ([operation] if operation in {"add", "replace"} else [])
        if item.get("json_pointer") in optional_remove_paths:
            item["allowed_operations"].append("remove")
        repair_options.append(item)
    audit_input = {
        "required_goal_fields": required_goal_fields or [],
        "audit_mode": (
            "post_repair_semantic_verification"
            if post_repair_verification
            else "semantic_completeness_and_contract_repair"
            if semantic_audit
            else "contract_repair"
        ),
        "allowed_nonempty_channels": allowed_nonempty_channels,
        "evidence_sources": planning_agents._evidence_sources_with_quote_spans(
            evidence_sources
        ),
        "validation_issues": validation_issues,
        "validation_issue_ledger": validation_issue_ledger or [],
        "canonical_contract_issues": repair_options,
        "canonical_task_types": sorted(CANONICAL_TASK_TYPES),
        "noncanonical_field_findings": noncanonical_findings,
        "canonical_task_context_registry": (
            [] if issue_records else canonical_task_context_field_registry()
        ),
        "canonical_destination_catalog": (
            [] if issue_records else canonical_goal_destination_catalog()
        ),
        "overlap_semantics": {
            "full_containment": "The complete ASO lies inside the feature interval.",
            "contains_feature": "The complete feature lies inside the ASO; the ASO may extend on either side.",
            "any_overlap": "The ASO intersects the feature by minimum_overlap_bp (default one).",
            "junction_crossing": "At least U bases before and D after a junction requires contains_feature over the U+D base core: acceptor offsets -U..D-1, donor offsets 1-U..D, both in transcript orientation. Do not place a longer ASO fully inside this core.",
        },
        "reference_scope_semantics": "A transcript supplied only to locate an exon does not imply an isoform-abundance objective. Preserve its identity in transcript_lock and the program; default_exon_context remains valid for the structural splice objective.",
        "splice_effect_semantics": SPLICE_EFFECT_SEMANTICS,
        "splice_execution_meaning": [
            {"goal_pointer": location["json_pointer"], "effects": splice_execution_meaning(
                request_envelope["tasks"][location["task_index"]].get("context", {}).get("structured_goal") or {})}
            for location in design_goal_locations
        ],
        "region_scope_semantics": REGION_CONSTRAINT_SCOPE_INSTRUCTIONS,
        "effective_program_region_constraints": [
            {"goal_pointer": location["json_pointer"], "programs": effective_program_constraint_summary(
                request_envelope["tasks"][location["task_index"]].get("context", {}).get("structured_goal") or {})}
            for location in design_goal_locations
        ],
        "coordinate_origin_semantics": COORDINATE_ORIGIN_INSTRUCTIONS,
        "coordinate_execution": [
            {"goal_pointer": location["json_pointer"], **summary}
            for location in design_goal_locations
            if (summary := coordinate_execution_summary(
                request_envelope["tasks"][location["task_index"]].get("context", {}).get("structured_goal") or {}))
        ],
        "canonical_requirement_catalog": (
            [] if issue_records else requirement_catalog
        ),
        "canonical_field_registry": (
            canonical_goal_field_registry()
            if noncanonical_findings
            else []
        ),
        "task_context_locations": task_context_locations,
        "design_goal_locations": design_goal_locations,
        "prior_rejected_patches": repair_feedback or [],
        "unresolved_adjudication_feedback": unresolved_feedback or [],
        "repair_cycle_history": repair_cycle_history or [],
        "latest_repair_transition": latest_repair_transition or {},
        "current_request_envelope": request_envelope,
        "region_constraint_execution": [
            {"goal_pointer": location["json_pointer"], "scopes": constraint_execution_summary(
                request_envelope["tasks"][location["task_index"]].get("context", {}).get("structured_goal") or {})}
            for location in design_goal_locations
        ],
    }
    if semantic_scope_pointers:
        # The complete request and envelope stay available as evidence/context.
        # Only the edit surface and unrelated schema catalogs are partitioned.
        audit_input["semantic_scope_pointers"] = semantic_scope_pointers
        audit_input["canonical_destination_catalog"] = []
        audit_input["canonical_task_context_registry"] = []
        audit_input["task_context_locations"] = []
        audit_input["canonical_field_registry"] = []
        audit_input["region_constraint_execution"] = [
            {"goal_pointer": entry["goal_pointer"], "scopes": [scope
                for scope in entry["scopes"] if
                entry["goal_pointer"] + scope["scope"].rstrip("/") + "/region_constraints"
                in semantic_scope_pointers]}
            for entry in audit_input["region_constraint_execution"]
        ]
        if is_focused_region_audit(audit_input):
            audit_input["region_scope_checks_required"] = region_audit_obligations(audit_input)
    if semantic_audit and design_goal_locations:
        from ..feature_name_sources import draft_mentions

        mentions = draft_mentions(audit_input)
        if mentions:
            audit_input["feature_name_mentions"] = mentions
    length_obligations = program_length_audit_obligations(audit_input)
    if length_obligations:
        audit_input["program_length_checks_required"] = length_obligations
    return (
        "Audit the supplied request envelope. Return only the compact audit object "
        "defined by your response schema. canonical_contract_issues describes defects "
        "in the model-authored draft, not additional user requirements. For a value "
        "repair use the listed json_pointer and required_operation (add or replace). "
        "When allowed_operations includes remove, you may instead remove that existing "
        "optional field with value=null and verified request evidence. A listed issue "
        "does not require retaining or replacing an unsupported optional field. "
        "Resolve conflicting draft declarations from the original evidence; do not ask "
        "the user to confirm a choice already explicit in that evidence. Every item in "
        "validation_issue_ledger is still open and must be discharged by a canonical "
        "repair or an unresolved item; status='valid' is unavailable while that ledger "
        "is non-empty. You may instead remove an "
        "existing optional causal field when that removal resolves the listed issue. Every other structured-goal "
        "patch path must start with its design_goal_locations.json_pointer; there is "
        "no root /structured_goal patch path. Non-design task fact patches must use "
        "the exact task_context_locations.json_pointer and a field from "
        "canonical_task_context_registry. Resolve invented field placement from the "
        "semantic registries; never infer aliases from spelling. For semantic repairs, "
        "choose an exact operation/path branch exposed by the response schema and make "
        "the most specific field edit. Use an offered /- path to append a missing "
        "collection member; do not replace an existing object or collection wholesale. "
        "Only arrays listed "
        "in allowed_nonempty_channels may contain items; set every other response "
        "array to []. The canonical_requirement_catalog is authoritative for schema "
        "requiredness. An absent optional field is not a blocking omission merely "
        "because it could hold a value; omit or remove it when evidence does not "
        "assign that value to that exact object scope. Emit an unresolved user "
        "question only when the request cannot be fulfilled without a user-specific "
        "choice, never to populate an optional route mapping that the request did "
        "not make. Never add an optional object or collection and simultaneously ask "
        "the user to supply one of its required children. If the complete object is not "
        "supported, omit the optional structure. When unresolved_adjudication_feedback is non-empty, resolve every "
        "listed item with the requested canonical repair or removal; do not repeat "
        "the rejected unresolved item. Source coordinates or interval rows do not alone "
        "prove that an executable overlap filter was requested. Create or restore an "
        "optional region_constraints entry only when request or clarification evidence "
        "requires that execution semantics and supports every required child; otherwise "
        "keep the optional entry absent and preserve coordinates in target identity/context. "
        "Never invent a least-restrictive overlap policy. When latest_repair_transition is present, "
        "verify its host-observed before/after changes against the original evidence_sources. "
        "These are the actual values after patch application and canonical normalization; "
        "Compare splice_execution_meaning with user evidence: its descriptions are what "
        "the typed fields will execute. Reducing exon skipping requires promoting exon "
        "inclusion. Repair a direction inversion even when the program's prose repeats "
        "the request correctly. Preserve identified isoform abundance objectives separately. "
        "applied_repairs.reason is only the earlier model's claim, not evidence that its edit "
        "was correct. Check that each changed value preserves the requested mechanism, scope, "
        "constraints and outputs. A reason that says to preserve a value does not justify an "
        "actual change to a different value. Correct unsupported changes through the normal "
        "evidence-bound patch protocol; do not revert supported corrections merely because "
        "they differ from the earlier envelope. In a focused audit, review changes within "
        "semantic_scope_pointers using the complete transition as context. "
        "When repair_cycle_history is non-empty, the repair "
        "sequence revisited an earlier envelope. Resolve the disputed paths from evidence in "
        "one internally consistent direction, remove unsupported optional causal fields, and "
        "do not repeat a repair that the history shows was subsequently reversed. Complete one finite evidence comparison and emit JSON "
        "immediately.\n\n"
        + json.dumps(audit_input, ensure_ascii=False)
    )


def _goal_audit_model_failure(payload: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return {
            "status": "model_failure",
            "reason": "goal_contract_audit_invalid_payload",
        }
    error = str(payload.get("error") or "").strip()
    if not error:
        return None
    result: Dict[str, Any] = {
        "status": "model_failure",
        "reason": f"goal_contract_audit_{error}",
    }
    response_reason = str(payload.get("reason") or "").strip()
    if response_reason:
        result["model_reason"] = response_reason
    return result


def _run_goal_audit_sync(prompt: str) -> Dict[str, Any]:
    from . import planning_agents
    async def _invoke() -> Dict[str, Any]:
        return await planning_agents._run_goal_contract_audit_agent_once(prompt)

    try:
        payload = asyncio.run(_invoke())
    except RuntimeError as exc:
        if "running event loop" not in str(exc).lower():
            return {
                "status": "model_failure",
                "reason": f"goal_contract_audit_failed: {exc}",
            }
        loop = asyncio.new_event_loop()
        try:
            payload = loop.run_until_complete(_invoke())
        except Exception as nested_exc:
            return {
                "status": "model_failure",
                "reason": f"goal_contract_audit_failed: {nested_exc}",
            }
        finally:
            loop.close()
    except Exception as exc:
        return {
            "status": "model_failure",
            "reason": f"goal_contract_audit_failed: {exc}",
        }
    failure = _goal_audit_model_failure(payload)
    return payload if failure is None else failure


def _run_resolved_target_consistency_sync(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    from . import target_review
    async def _invoke() -> Dict[str, Any]:
        return await target_review._run_resolved_target_consistency_agent_once(payload)

    try:
        return asyncio.run(_invoke())
    except RuntimeError as exc:
        if "running event loop" not in str(exc).lower():
            return {
                "error": "resolved_target_consistency_review_failed",
                "reason": str(exc),
            }
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_invoke())
        except Exception as nested_exc:
            return {
                "error": "resolved_target_consistency_review_failed",
                "reason": str(nested_exc),
            }
        finally:
            loop.close()
    except Exception as exc:
        return {
            "error": "resolved_target_consistency_review_failed",
            "reason": str(exc),
        }


def _run_resolved_target_consistency_verification_sync(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    from . import target_review
    async def _invoke() -> Dict[str, Any]:
        return await target_review._run_resolved_target_consistency_verification_agent_once(payload)

    try:
        return asyncio.run(_invoke())
    except RuntimeError as exc:
        if "running event loop" not in str(exc).lower():
            return {
                "error": "resolved_target_consistency_verification_failed",
                "reason": str(exc),
            }
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_invoke())
        except Exception as nested_exc:
            return {
                "error": "resolved_target_consistency_verification_failed",
                "reason": str(nested_exc),
            }
        finally:
            loop.close()
    except Exception as exc:
        return {
            "error": "resolved_target_consistency_verification_failed",
            "reason": str(exc),
        }


def _run_resolved_target_consistency_adjudication_sync(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    from . import target_review
    async def _invoke() -> Dict[str, Any]:
        return await target_review._run_resolved_target_consistency_adjudication_agent_once(payload)

    try:
        return asyncio.run(_invoke())
    except RuntimeError as exc:
        if "running event loop" not in str(exc).lower():
            return {
                "error": "resolved_target_consistency_adjudication_failed",
                "reason": str(exc),
            }
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_invoke())
        except Exception as nested_exc:
            return {
                "error": "resolved_target_consistency_adjudication_failed",
                "reason": str(nested_exc),
            }
        finally:
            loop.close()
    except Exception as exc:
        return {
            "error": "resolved_target_consistency_adjudication_failed",
            "reason": str(exc),
        }


def _run_clarification_request_scope_sync(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    from . import workbench as workbench_agents
    async def _invoke() -> Dict[str, Any]:
        return await workbench_agents._run_clarification_request_scope_agent_once(payload)

    try:
        return asyncio.run(_invoke())
    except RuntimeError as exc:
        if "running event loop" not in str(exc).lower():
            return {
                "error": "clarification_request_scope_failed",
                "reason": str(exc),
            }
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_invoke())
        except Exception as nested_exc:
            return {
                "error": "clarification_request_scope_failed",
                "reason": str(nested_exc),
            }
        finally:
            loop.close()
    except Exception as exc:
        return {
            "error": "clarification_request_scope_failed",
            "reason": str(exc),
        }


def _run_goal_unresolved_adjudication_sync(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    from . import workbench as workbench_agents
    async def _invoke() -> Dict[str, Any]:
        return await workbench_agents._run_goal_unresolved_adjudication_agent_once(payload)

    try:
        result = asyncio.run(_invoke())
    except RuntimeError as exc:
        if "running event loop" not in str(exc).lower():
            return {
                "error": "goal_unresolved_adjudication_failed",
                "reason": str(exc),
            }
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(_invoke())
        except Exception as nested_exc:
            return {
                "error": "goal_unresolved_adjudication_failed",
                "reason": str(nested_exc),
            }
        finally:
            loop.close()
    except Exception as exc:
        return {
            "error": "goal_unresolved_adjudication_failed",
            "reason": str(exc),
        }
    return result


def _run_goal_validation_issue_localization_sync(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    from . import workbench as workbench_agents
    async def _invoke() -> Dict[str, Any]:
        return await workbench_agents._run_goal_validation_issue_localization_agent_once(
            payload
        )

    try:
        result = asyncio.run(_invoke())
    except RuntimeError as exc:
        if "running event loop" not in str(exc).lower():
            return {
                "error": "goal_validation_issue_localization_failed",
                "reason": str(exc),
            }
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(_invoke())
        except Exception as nested_exc:
            return {
                "error": "goal_validation_issue_localization_failed",
                "reason": str(nested_exc),
            }
        finally:
            loop.close()
    except Exception as exc:
        return {
            "error": "goal_validation_issue_localization_failed",
            "reason": str(exc),
        }
    return result


def _goal_audit_evidence_is_valid(
    patch: Dict[str, Any],
    evidence_by_id: Dict[str, str],
) -> bool:
    refs = [
        str(item or "").strip()
        for item in patch.get("evidence_refs") or []
        if str(item or "").strip()
    ]
    quote = str(patch.get("evidence_quote") or "").strip()
    if not refs or not quote:
        return False
    for evidence_id in refs:
        source = evidence_by_id.get(evidence_id)
        if isinstance(source, str) and quote in source:
            return True
    return False
