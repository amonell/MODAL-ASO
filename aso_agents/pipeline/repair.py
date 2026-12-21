"""Validate and apply request revisions before execution."""

import asyncio
import json
import os
from copy import deepcopy
from jsonschema import Draft202012Validator
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifact_paths as input_paths, contracts as request_contracts, goal_audit,
    goal_validation as goal_checks, model_calls, task_graph as task_dependencies,
)
from aso_agents.async_utils import run_async_from_sync
from aso_agents.goal_contract import (
    CANONICAL_GOAL_COLLECTION_FIELDS, canonical_goal_destination_catalog, CANONICAL_GOAL_FIELD_SCHEMAS,
    canonical_goal_requirement_catalog, canonical_structured_goal_schema, canonical_task_context_schema,
    CANONICAL_TASK_TYPES, evaluation_target_direction_issues, EVALUATION_TARGET_ROLE_CONTRACT,
)
from aso_agents.structured_outputs import REQUEST_WORKBENCH_OUTPUT_SCHEMA


_REQUEST_NOMENCLATURE_FIELDS = frozenset(
    {"exon_label", "exon_labels", "requested_exon_label"}
)
_USER_AUTHORED_EVIDENCE_KINDS = frozenset(
    {"user_request", "clarification_answer"}
)


def _request_nomenclature_values(
    value: Any,
    *,
    path: Tuple[str, ...] = (),
) -> Dict[Tuple[str, ...], Any]:
    """Collect request-facing labels without interpreting their text or value."""

    collected: Dict[Tuple[str, ...], Any] = {}
    if isinstance(value, dict):
        for key, nested in value.items():
            child_path = (*path, str(key))
            if key in _REQUEST_NOMENCLATURE_FIELDS:
                collected[child_path] = deepcopy(nested)
                continue
            collected.update(
                _request_nomenclature_values(nested, path=child_path)
            )
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            child_path = (*path, str(index))
            collected.update(
                _request_nomenclature_values(nested, path=child_path)
            )
    return collected


def _goal_audit_patch_changes_request_nomenclature(
    request_envelope: Dict[str, Any],
    tokens: List[str],
    operation: str,
    value: Any,
) -> bool:
    """Return whether a patch mutates a user-facing nomenclature field."""

    if any(token in _REQUEST_NOMENCLATURE_FIELDS for token in tokens):
        if operation == "remove":
            return True
        exists, current = _json_pointer_value(request_envelope, tokens)
        return not exists or current != value

    if operation == "add":
        return bool(_request_nomenclature_values(value))

    exists, current = _json_pointer_value(request_envelope, tokens)
    current_values = (
        _request_nomenclature_values(current) if exists else {}
    )
    if operation == "remove":
        return bool(current_values)
    return current_values != _request_nomenclature_values(value)


def _goal_audit_patch_has_user_authored_evidence(
    patch: Dict[str, Any],
    evidence_by_id: Dict[str, Dict[str, str]],
) -> bool:
    """Require the cited exact quote itself to come from a user's evidence."""

    quote = str(patch.get("evidence_quote") or "").strip()
    if not quote:
        return False
    for evidence_id in patch.get("evidence_refs") or []:
        source = evidence_by_id.get(str(evidence_id or "").strip())
        if not isinstance(source, dict):
            continue
        if str(source.get("kind") or "") not in _USER_AUTHORED_EVIDENCE_KINDS:
            continue
        if quote in str(source.get("text") or ""):
            return True
    # The quote is the evidence-bearing datum. If a model attached the wrong
    # source identifier but the exact quote occurs in supplied user evidence,
    # deterministically relink it instead of rejecting a supported fact.
    for source in evidence_by_id.values():
        if not isinstance(source, dict):
            continue
        if str(source.get("kind") or "") not in _USER_AUTHORED_EVIDENCE_KINDS:
            continue
        if quote in str(source.get("text") or ""):
            return True
    return False


def _goal_audit_add_path_is_canonical(
    tokens: List[str],
    exact_issue_pointers: Set[str],
    pointer: str,
) -> bool:
    if pointer in exact_issue_pointers:
        return True
    if tokens in (["tasks", "-"], ["task_dependencies", "-"], ["final_outputs", "-"]):
        return True
    if len(tokens) < 4 or tokens[0] != "tasks" or not tokens[1].isdigit():
        return False
    if tokens[2] != "context":
        return False
    return _canonical_task_context_pointer_schema(tokens) is not None


def _goal_audit_remove_path_is_canonical_optional(
    tokens: List[str],
    request_envelope: Dict[str, Any],
) -> bool:
    if (
        len(tokens) < 4
        or tokens[0] != "tasks"
        or not tokens[1].isdigit()
        or tokens[2] != "context"
    ):
        return False
    if tokens == ["tasks", tokens[1], "context", "structured_goal"]:
        return False
    parent_schema = _canonical_task_context_pointer_schema(tokens[:-1])
    if not isinstance(parent_schema, dict):
        return False
    if parent_schema.get("type") == "array":
        final_token = tokens[-1]
        if not final_token.isdigit():
            return False
        exists, parent_value = _json_pointer_value(
            request_envelope,
            tokens[:-1],
        )
        if not exists or not isinstance(parent_value, list):
            return False
        index = int(final_token)
        if index >= len(parent_value):
            return False
        minimum_items = parent_schema.get("minItems", 0)
        try:
            minimum_count = max(0, int(minimum_items))
        except (TypeError, ValueError):
            minimum_count = 0
        return len(parent_value) - 1 >= minimum_count
    if parent_schema.get("type") != "object":
        return False
    properties = parent_schema.get("properties")
    final_token = tokens[-1]
    if not isinstance(properties, dict) or final_token not in properties:
        return False
    required = {
        str(item)
        for item in parent_schema.get("required") or []
    }
    return final_token not in required


def _canonical_optional_remove_paths(
    request_envelope: Dict[str, Any],
    *, required_goal_fields: Optional[List[str]] = None,
) -> List[str]:
    """List existing fields and list members that the canonical schema can remove."""

    paths: List[str] = []

    def _visit(value: Any, tokens: List[str]) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                child_tokens = [*tokens, str(key)]
                if _goal_audit_remove_path_is_canonical_optional(
                    child_tokens,
                    request_envelope,
                ):
                    paths.append(
                        "/"
                        + "/".join(
                            goal_audit._json_pointer_escape(token)
                            for token in child_tokens
                        )
                    )
                _visit(nested, child_tokens)
        elif isinstance(value, list):
            for index, nested in enumerate(value):
                child_tokens = [*tokens, str(index)]
                # The executor already supports indexed removals and enforces
                # minItems. Expose those same destinations to the audit model,
                # including scalar members with no child fields to visit.
                if _goal_audit_remove_path_is_canonical_optional(
                    child_tokens, request_envelope,
                ):
                    paths.append("/" + "/".join(
                        goal_audit._json_pointer_escape(token) for token in child_tokens
                    ))
                _visit(nested, child_tokens)

    tasks = request_envelope.get("tasks")
    if isinstance(tasks, list):
        for index, task in enumerate(tasks):
            if not isinstance(task, dict):
                continue
            context = task.get("context")
            if isinstance(context, dict):
                _visit(context, ["tasks", str(index), "context"])
    required = set(required_goal_fields or [])
    return sorted({path for path in paths
                   if not (len(tokens := goal_audit._json_pointer_tokens(path)) == 5
                           and tokens[2:4] == ["context", "structured_goal"]
                           and tokens[4] in required)})


def _canonical_task_context_pointer_schema(
    tokens: List[str],
) -> Optional[Dict[str, Any]]:
    if (
        len(tokens) < 3
        or tokens[0] != "tasks"
        or not tokens[1].isdigit()
        or tokens[2] != "context"
    ):
        return None
    schema: Dict[str, Any] = canonical_task_context_schema()
    for token in tokens[3:]:
        schema_type = schema.get("type")
        if schema_type == "object":
            properties = schema.get("properties")
            if not isinstance(properties, dict) or token not in properties:
                return None
            nested = properties[token]
        elif schema_type == "array":
            if token != "-" and not token.isdigit():
                return None
            nested = schema.get("items")
        else:
            return None
        if not isinstance(nested, dict):
            return None
        schema = nested
    return deepcopy(schema)


def _canonical_request_envelope_pointer_schema(
    tokens: List[str],
) -> Optional[Dict[str, Any]]:
    """Return the canonical schema at a request-envelope JSON pointer."""

    request_envelope_union = (
        REQUEST_WORKBENCH_OUTPUT_SCHEMA.get("properties", {})
        .get("request_envelope", {})
        .get("anyOf", [])
    )
    schema = next(
        (
            deepcopy(branch)
            for branch in request_envelope_union
            if isinstance(branch, dict) and branch.get("type") == "object"
        ),
        None,
    )
    if not isinstance(schema, dict):
        return None
    for token in tokens:
        schema_type = schema.get("type")
        if schema_type == "object":
            properties = schema.get("properties")
            if not isinstance(properties, dict) or token not in properties:
                return None
            nested = properties[token]
        elif schema_type == "array":
            if token != "-" and not token.isdigit():
                return None
            nested = schema.get("items")
        else:
            return None
        if not isinstance(nested, dict):
            return None
        schema = nested
    return deepcopy(schema)


def _canonical_goal_pointer_schema(
    tokens: List[str],
) -> Optional[Dict[str, Any]]:
    if (
        len(tokens) < 4
        or tokens[0] != "tasks"
        or not tokens[1].isdigit()
        or tokens[2:4] != ["context", "structured_goal"]
    ):
        return None
    schema: Dict[str, Any] = canonical_structured_goal_schema()
    for token in tokens[4:]:
        schema_type = schema.get("type")
        if schema_type == "object":
            properties = schema.get("properties")
            if not isinstance(properties, dict) or token not in properties:
                return None
            nested = properties[token]
        elif schema_type == "array":
            if token != "-" and not token.isdigit():
                return None
            nested = schema.get("items")
        else:
            return None
        if not isinstance(nested, dict):
            return None
        schema = nested
    return deepcopy(schema)


def _canonical_goal_path_context(
    request_envelope: Dict[str, Any],
    pointer: Any,
) -> Dict[str, Any]:
    tokens = goal_audit._json_pointer_tokens(pointer)
    if (
        len(tokens) < 5
        or tokens[0] != "tasks"
        or not tokens[1].isdigit()
        or tokens[2:4] != ["context", "structured_goal"]
    ):
        return {
            "is_canonical_goal_path": False,
            "ancestry": [],
            "missing_optional_ancestor_paths": [],
        }

    goal_exists, current = _json_pointer_value(
        request_envelope,
        tokens[:4],
    )
    schema: Dict[str, Any] = canonical_structured_goal_schema()
    traversed = list(tokens[:4])
    ancestry: List[Dict[str, Any]] = []
    missing_optional_paths: List[str] = []
    for token in tokens[4:]:
        schema_type = schema.get("type")
        child_exists = False
        child_value: Any = None
        schema_required: Optional[bool] = None
        if schema_type == "object":
            properties = schema.get("properties")
            if not isinstance(properties, dict) or token not in properties:
                return {
                    "is_canonical_goal_path": False,
                    "ancestry": ancestry,
                    "missing_optional_ancestor_paths": missing_optional_paths,
                }
            child_schema = properties[token]
            schema_required = token in {
                str(item) for item in schema.get("required") or []
            }
            if goal_exists and isinstance(current, dict) and token in current:
                child_exists = True
                child_value = current[token]
        elif schema_type == "array":
            if token != "-" and not token.isdigit():
                return {
                    "is_canonical_goal_path": False,
                    "ancestry": ancestry,
                    "missing_optional_ancestor_paths": missing_optional_paths,
                }
            child_schema = schema.get("items")
            if (
                goal_exists
                and isinstance(current, list)
                and token.isdigit()
                and int(token) < len(current)
            ):
                child_exists = True
                child_value = current[int(token)]
        else:
            return {
                "is_canonical_goal_path": False,
                "ancestry": ancestry,
                "missing_optional_ancestor_paths": missing_optional_paths,
            }
        if not isinstance(child_schema, dict):
            return {
                "is_canonical_goal_path": False,
                "ancestry": ancestry,
                "missing_optional_ancestor_paths": missing_optional_paths,
            }
        traversed.append(token)
        child_pointer = "/" + "/".join(
            goal_audit._json_pointer_escape(item) for item in traversed
        )
        ancestry.append(
            {
                "json_pointer": child_pointer,
                "schema_required": schema_required,
                "exists_in_current_envelope": child_exists,
                "schema_type": deepcopy(child_schema.get("type")),
            }
        )
        if schema_required is False and not child_exists:
            missing_optional_paths.append(child_pointer)
        schema = child_schema
        current = child_value
        goal_exists = child_exists
    execution_conditions = []
    if len(tokens) >= 6 and tokens[4] == "evaluation_targets" and tokens[5].isdigit():
        exists, target = _json_pointer_value(request_envelope, tokens[:6])
        if exists and isinstance(target, dict):
            object_pointer = "/" + "/".join(goal_audit._json_pointer_escape(t) for t in tokens[:6])
            execution_conditions.append({
                "object_pointer": object_pointer,
                "current_object": deepcopy(target),
                "controlling_field": object_pointer + "/objective_type",
                "dependent_field": object_pointer + "/desired_delta",
                "alternatives": deepcopy(EVALUATION_TARGET_ROLE_CONTRACT),
                "allowed_direction_values": ["increase", "decrease"],
                "current_execution_issues": [object_pointer + "/" + field
                                             for field in evaluation_target_direction_issues(target)],
                "value_authority": "Request or clarification evidence; classification alone never authorizes inventing direction.",
            })
    return {
        "is_canonical_goal_path": True,
        "ancestry": ancestry,
        "missing_optional_ancestor_paths": missing_optional_paths,
        "execution_conditions": execution_conditions,
    }


def _goal_unresolved_with_path_context(
    request_envelope: Dict[str, Any],
    unresolved: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    enriched: List[Dict[str, Any]] = []
    for item in unresolved:
        if not isinstance(item, dict):
            continue
        enriched_item = deepcopy(item)
        enriched_item["canonical_path_context"] = (
            _canonical_goal_path_context(
                request_envelope,
                item.get("path"),
            )
        )
        enriched.append(enriched_item)
    return enriched


def _json_pointer_parent(
    document: Any,
    tokens: List[str],
) -> Tuple[Any, Optional[str]]:
    if not tokens:
        return None, None
    current = document
    for token in tokens[:-1]:
        if isinstance(current, dict):
            if token not in current:
                return None, None
            current = current[token]
            continue
        if isinstance(current, list) and token.isdigit():
            index = int(token)
            if index >= len(current):
                return None, None
            current = current[index]
            continue
        return None, None
    return current, tokens[-1]


def _json_pointer_parent_for_canonical_add(
    document: Any,
    tokens: List[str],
) -> Tuple[Any, Optional[str]]:
    """Resolve an add parent, creating only canonical object ancestors.

    Goal-contract issues are localized to exact leaf paths. A valid repair can
    therefore need to add a leaf below an optional canonical object that was
    absent from the initial envelope. JSON Patch cannot express that repair in
    one operation unless the parent already exists. Materialize only ancestors
    whose generated canonical schema says they are objects; arrays, array
    members, and unknown paths must already exist.

    Callers should pass a disposable copy so a failed traversal is atomic.
    """

    if not tokens:
        return None, None
    current = document
    for token_index, token in enumerate(tokens[:-1]):
        if isinstance(current, dict):
            if token not in current:
                prefix = tokens[: token_index + 1]
                schema = (
                    _canonical_task_context_pointer_schema(prefix)
                    if (
                        len(prefix) >= 3
                        and prefix[0] == "tasks"
                        and prefix[1].isdigit()
                        and prefix[2] == "context"
                    )
                    else _canonical_request_envelope_pointer_schema(prefix)
                )
                if not isinstance(schema, dict) or schema.get("type") != "object":
                    return None, None
                current[token] = {}
            current = current[token]
            continue
        if isinstance(current, list) and token.isdigit():
            index = int(token)
            if index >= len(current):
                return None, None
            current = current[index]
            continue
        return None, None
    return current, tokens[-1]


def _goal_contract_value_schema_issue(
    value: Any,
    schema: Optional[Dict[str, Any]],
) -> str:
    if not isinstance(schema, dict):
        return ""
    if isinstance(schema.get("anyOf"), list):
        # Union members can carry required fields and closed object contracts;
        # absence of a top-level type must not silently accept every value.
        return "value_matches_no_schema_branch" if not Draft202012Validator(schema).is_valid(value) else ""
    expected_type = schema.get("type")
    type_matches = True
    if isinstance(expected_type, list):
        if value is None and "null" in expected_type:
            type_matches = True
        else:
            type_matches = any(
                not _goal_contract_value_schema_issue(
                    value,
                    {"type": item},
                )
                for item in expected_type
                if item != "null"
            )
    elif expected_type == "object":
        type_matches = isinstance(value, dict)
    elif expected_type == "array":
        type_matches = isinstance(value, list)
    elif expected_type == "string":
        type_matches = isinstance(value, str)
    elif expected_type == "boolean":
        type_matches = isinstance(value, bool)
    elif expected_type == "integer":
        type_matches = isinstance(value, int) and not isinstance(value, bool)
    elif expected_type == "number":
        type_matches = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not type_matches:
        return f"expected_{expected_type}"
    if isinstance(value, dict):
        properties = schema.get("properties")
        if isinstance(properties, dict):
            if schema.get("additionalProperties") is False:
                unknown = sorted(
                    str(key) for key in value if key not in properties
                )
                if unknown:
                    return "noncanonical_keys:" + ",".join(unknown)
            for key, nested in value.items():
                nested_schema = properties.get(key)
                if not isinstance(nested_schema, dict):
                    continue
                nested_issue = _goal_contract_value_schema_issue(
                    nested,
                    nested_schema,
                )
                if nested_issue:
                    return f"{key}:{nested_issue}"
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            nested_issue = _goal_contract_value_schema_issue(
                item,
                schema["items"],
            )
            if nested_issue:
                return f"item_{index}:{nested_issue}"
    allowed = schema.get("enum")
    if isinstance(allowed, list) and value not in allowed:
        return "value_not_in_enum"
    minimum = schema.get("minimum")
    if isinstance(minimum, (int, float)) and isinstance(value, (int, float)):
        if value < minimum:
            return f"value_below_minimum_{minimum}"
    maximum = schema.get("maximum")
    if isinstance(maximum, (int, float)) and isinstance(value, (int, float)):
        if value > maximum:
            return f"value_above_maximum_{maximum}"
    return ""


def _goal_audit_patch_value_contract_issue(
    tokens: List[str],
    value: Any,
) -> str:
    """Reject audit patches that violate canonical model-facing contracts."""

    if (
        len(tokens) == 3
        and tokens[0] == "tasks"
        and tokens[1].isdigit()
        and tokens[2] == "task_type"
    ):
        if not isinstance(value, str) or value not in CANONICAL_TASK_TYPES:
            return (
                "canonical_task_type_required:"
                + ",".join(sorted(CANONICAL_TASK_TYPES))
            )
        return ""

    envelope_schema = _canonical_request_envelope_pointer_schema(tokens)
    is_task_context_path = (
        len(tokens) >= 3
        and tokens[0] == "tasks"
        and tokens[1].isdigit()
        and tokens[2] == "context"
    )
    if envelope_schema is not None and not is_task_context_path:
        schema_issue = _goal_contract_value_schema_issue(
            value,
            envelope_schema,
        )
        if schema_issue:
            return f"canonical_request_envelope_value_invalid:{schema_issue}"
        return ""

    if len(tokens) < 4 or tokens[0] != "tasks" or tokens[2] != "context":
        return ""
    if not tokens[1].isdigit():
        return "noncanonical_task_context_patch_path"
    schema = _canonical_task_context_pointer_schema(tokens)
    if schema is None:
        return "noncanonical_task_context_patch_path"
    schema_issue = _goal_contract_value_schema_issue(value, schema)
    if schema_issue:
        relative = tokens[4:] if tokens[3] == "structured_goal" else []
        if not relative and schema_issue.startswith("noncanonical_keys:"):
            prefix = (
                "noncanonical_structured_goal_keys:"
                if tokens[3] == "structured_goal"
                else "noncanonical_task_context_keys:"
            )
            return prefix + schema_issue.split(":", 1)[1]
        if (
            tokens[3] == "structured_goal"
            and len(relative) == 1
            and relative[0] in CANONICAL_GOAL_COLLECTION_FIELDS
            and ":noncanonical_keys:" in schema_issue
        ):
            return "noncanonical_patch_value_keys:" + schema_issue.rsplit(
                ":noncanonical_keys:", 1
            )[1]
        return f"canonical_field_value_invalid:{schema_issue}"
    return ""


def _goal_audit_repair_feedback(rejected: Any) -> List[Dict[str, Any]]:
    """Return a rejected repair together with its exact destination contract."""

    feedback: List[Dict[str, Any]] = []
    for item in rejected if isinstance(rejected, list) else []:
        if not isinstance(item, dict):
            continue
        path = str(
            item.get("path") or item.get("source_path") or ""
        ).strip()
        entry: Dict[str, Any] = {
            "path": path,
            "reason": str(item.get("reason") or "").strip(),
        }
        tokens = goal_audit._json_pointer_tokens(path)
        expected_schema = (
            item.get("expected_schema")
            if isinstance(item.get("expected_schema"), dict)
            else (
                _canonical_task_context_pointer_schema(tokens)
                or _canonical_request_envelope_pointer_schema(tokens)
            )
        )
        if isinstance(expected_schema, dict):
            entry["expected_schema"] = deepcopy(expected_schema)
        feedback.append(entry)
    return feedback


def _apply_goal_audit_patches(
    request_envelope: Dict[str, Any],
    patches: Any,
    *,
    issue_records: List[Dict[str, Any]],
    evidence_sources: List[Dict[str, str]],
) -> Dict[str, Any]:
    patch_items = list(patches) if isinstance(patches, list) else []
    array_removal_slots: Dict[Tuple[str, ...], List[int]] = {}
    for patch_index, patch in enumerate(patch_items):
        if not isinstance(patch, dict):
            continue
        if str(patch.get("op") or "").strip().lower() != "remove":
            continue
        tokens = goal_audit._json_pointer_tokens(patch.get("path"))
        if tokens and tokens[-1].isdigit():
            array_removal_slots.setdefault(tuple(tokens[:-1]), []).append(
                patch_index
            )
    for slots in array_removal_slots.values():
        ordered = sorted(
            (patch_items[index] for index in slots),
            key=lambda patch: int(
                goal_audit._json_pointer_tokens(patch.get("path"))[-1]
            ),
            reverse=True,
        )
        for patch_index, patch in zip(slots, ordered):
            patch_items[patch_index] = patch
    evidence_by_id = {
        str(item.get("evidence_id") or "").strip(): str(item.get("text") or "")
        for item in evidence_sources
        if isinstance(item, dict) and str(item.get("evidence_id") or "").strip()
    }
    evidence_records_by_id = {
        str(item.get("evidence_id") or "").strip(): {
            "kind": str(item.get("kind") or "").strip(),
            "text": str(item.get("text") or ""),
        }
        for item in evidence_sources
        if isinstance(item, dict) and str(item.get("evidence_id") or "").strip()
    }
    exact_issue_pointers = {
        str(item.get("json_pointer") or "").strip()
        for item in issue_records
        if str(item.get("json_pointer") or "").strip()
    }
    updated = deepcopy(request_envelope)
    applied: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for patch in patch_items:
        if not isinstance(patch, dict):
            rejected.append({"reason": "patch_not_object"})
            continue
        operation = str(patch.get("op") or "").strip().lower()
        pointer = str(patch.get("path") or "").strip()
        tokens = goal_audit._json_pointer_tokens(pointer)
        if operation not in {"add", "replace", "remove"} or not tokens:
            rejected.append({"path": pointer, "reason": "unsupported_patch_operation_or_path"})
            continue
        if tokens[0] in {"schema_version", "request_id", "request_text"}:
            rejected.append({"path": pointer, "reason": "protected_request_identity_path"})
            continue
        if len(tokens) == 3 and tokens[0] == "tasks" and tokens[2] == "task_id":
            rejected.append({"path": pointer, "reason": "protected_task_identity_path"})
            continue
        if not goal_audit._goal_audit_evidence_is_valid(patch, evidence_by_id):
            rejected.append({"path": pointer, "reason": "evidence_not_verified"})
            continue
        if (
            _goal_audit_patch_changes_request_nomenclature(
                updated,
                tokens,
                operation,
                patch.get("value"),
            )
            and not _goal_audit_patch_has_user_authored_evidence(
                patch,
                evidence_records_by_id,
            )
        ):
            rejected.append(
                {
                    "path": pointer,
                    "reason": (
                        "request_nomenclature_requires_user_authored_evidence;"
                        " preserve_the_user_label_and_store_resolved_mapping_separately"
                    ),
                }
            )
            continue
        if operation == "remove":
            if patch.get("value") is not None:
                rejected.append({"path": pointer, "reason": "remove_patch_value_must_be_null"})
                continue
            if not _goal_audit_remove_path_is_canonical_optional(
                tokens,
                updated,
            ):
                rejected.append({"path": pointer, "reason": "remove_target_not_optional_canonical_field"})
                continue
        else:
            value_contract_issue = _goal_audit_patch_value_contract_issue(
                tokens,
                patch.get("value"),
            )
            if value_contract_issue:
                rejected.append({"path": pointer, "reason": value_contract_issue})
                continue
        if operation == "add":
            if not _goal_audit_add_path_is_canonical(
                tokens,
                exact_issue_pointers,
                pointer,
            ):
                rejected.append({"path": pointer, "reason": "noncanonical_add_path"})
                continue
            candidate = deepcopy(updated)
            parent, final_token = _json_pointer_parent_for_canonical_add(
                candidate,
                tokens,
            )
        else:
            candidate = updated
            parent, final_token = _json_pointer_parent(updated, tokens)
        if parent is None or final_token is None:
            rejected.append({"path": pointer, "reason": "patch_parent_missing"})
            continue
        if operation == "remove":
            if isinstance(parent, dict):
                if final_token not in parent:
                    rejected.append({"path": pointer, "reason": "remove_target_missing"})
                    continue
                del parent[final_token]
            elif isinstance(parent, list) and final_token.isdigit():
                index = int(final_token)
                if index >= len(parent):
                    rejected.append({"path": pointer, "reason": "remove_target_missing"})
                    continue
                del parent[index]
            else:
                rejected.append({"path": pointer, "reason": "remove_target_missing"})
                continue
        elif operation == "add":
            if isinstance(parent, dict):
                if final_token in parent:
                    rejected.append({"path": pointer, "reason": "add_target_already_exists"})
                    continue
                parent[final_token] = deepcopy(patch.get("value"))
            elif isinstance(parent, list) and final_token == "-":
                parent.append(deepcopy(patch.get("value")))
            elif isinstance(parent, list) and final_token.isdigit():
                index = int(final_token)
                if index > len(parent):
                    rejected.append({"path": pointer, "reason": "invalid_add_target"})
                    continue
                parent.insert(index, deepcopy(patch.get("value")))
            else:
                rejected.append({"path": pointer, "reason": "invalid_add_target"})
                continue
            updated = candidate
        else:
            if isinstance(parent, dict):
                if final_token not in parent:
                    rejected.append({"path": pointer, "reason": "replace_target_missing"})
                    continue
                parent[final_token] = deepcopy(patch.get("value"))
            elif isinstance(parent, list) and final_token.isdigit():
                index = int(final_token)
                if index >= len(parent):
                    rejected.append({"path": pointer, "reason": "replace_target_missing"})
                    continue
                if len(tokens) == 2 and tokens[:2] == ["tasks", final_token]:
                    rejected.append({"path": pointer, "reason": "whole_task_replace_disallowed"})
                    continue
                parent[index] = deepcopy(patch.get("value"))
            else:
                rejected.append({"path": pointer, "reason": "invalid_replace_target"})
                continue
        applied.append(
            {
                "op": operation,
                "path": pointer,
                "evidence_refs": deepcopy(patch.get("evidence_refs") or []),
                "evidence_quote": str(patch.get("evidence_quote") or ""),
                "reason": str(patch.get("reason") or ""),
            }
        )
    return {
        "request_envelope": updated,
        "applied": applied,
        "rejected": rejected,
    }


def _goal_replacement_patches(
    request_envelope: Dict[str, Any],
    replacements: Any,
) -> Dict[str, Any]:
    tasks = (
        request_envelope.get("tasks")
        if isinstance(request_envelope.get("tasks"), list)
        else []
    )
    patches: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for replacement in replacements if isinstance(replacements, list) else []:
        if not isinstance(replacement, dict):
            rejected.append({"reason": "goal_replacement_not_object"})
            continue
        task_index = replacement.get("task_index")
        task_id = str(replacement.get("task_id") or "").strip()
        if (
            isinstance(task_index, bool)
            or not isinstance(task_index, int)
            or task_index < 0
            or task_index >= len(tasks)
            or not isinstance(tasks[task_index], dict)
        ):
            rejected.append(
                {
                    "task_id": task_id,
                    "reason": "goal_replacement_task_index_invalid",
                }
            )
            continue
        expected_task_id = str(tasks[task_index].get("task_id") or "").strip()
        if not task_id or task_id != expected_task_id:
            rejected.append(
                {
                    "task_id": task_id,
                    "reason": "goal_replacement_task_identity_mismatch",
                }
            )
            continue
        goal = replacement.get("structured_goal")
        if not isinstance(goal, dict) or not goal:
            rejected.append(
                {
                    "task_id": task_id,
                    "reason": "goal_replacement_structured_goal_missing",
                }
            )
            continue
        patches.append(
            {
                "op": "add",
                "path": f"/tasks/{task_index}/context/structured_goal",
                "value": deepcopy(goal),
                "evidence_refs": deepcopy(replacement.get("evidence_refs") or []),
                "evidence_quote": str(replacement.get("evidence_quote") or ""),
                "reason": str(replacement.get("reason") or ""),
            }
        )
    return {"patches": patches, "rejected": rejected}


def _json_pointer_value(
    document: Any,
    tokens: List[str],
) -> Tuple[bool, Any]:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                return False, None
            current = current[token]
            continue
        if isinstance(current, list) and token.isdigit():
            index = int(token)
            if index >= len(current):
                return False, None
            current = current[index]
            continue
        return False, None
    return True, current


def _goal_audit_effective_patches(
    request_envelope: Dict[str, Any],
    patches: Any,
) -> List[Dict[str, Any]]:
    """Discard exact no-op replacements before scheduling repair channels."""

    effective: List[Dict[str, Any]] = []
    for patch in patches if isinstance(patches, list) else []:
        if not isinstance(patch, dict):
            continue
        operation = str(patch.get("op") or "").strip().lower()
        tokens = goal_audit._json_pointer_tokens(patch.get("path"))
        if operation == "replace" and tokens:
            exists, current = _json_pointer_value(request_envelope, tokens)
            if exists and current == patch.get("value"):
                continue
        if operation == "remove" and tokens:
            exists, _current = _json_pointer_value(request_envelope, tokens)
            if not exists:
                continue
        effective.append(patch)
    return effective


def _coalesce_goal_audit_patches(
    patches: List[Dict[str, Any]],
    *,
    evidence_sources: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply each JSON Pointer at most once in a semantic audit round.

    Identical proposals are redundant. Competing values for one destination
    cannot be ordered safely: defer that destination and ask the audit model
    to resolve the conflict on the next round. Other independent repairs may
    still proceed. This also bounds the cost of applying a repetitive response.
    """

    evidence_by_id = {
        str(item.get("evidence_id") or "").strip(): str(item.get("text") or "")
        for item in evidence_sources or [] if isinstance(item, dict)
    }
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for patch in patches:
        groups.setdefault(str(patch.get("path") or ""), []).append(patch)
    coalesced: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for path, proposals in groups.items():
        if path.endswith('/-') and all(item.get('op') == 'add' for item in proposals):
            # Appends target successive new members, not one competing slot.
            # Preserve distinct values in order; repeated identical proposals
            # still collapse to the best evidence-bound copy.
            values: Dict[str, List[Dict[str, Any]]] = {}
            for item in proposals:
                value = json.dumps(item.get('value'), ensure_ascii=False, sort_keys=True, default=str)
                values.setdefault(value, []).append(item)
            for duplicates in values.values():
                valid = [item for item in duplicates if goal_audit._goal_audit_evidence_is_valid(item, evidence_by_id)]
                coalesced.append(valid[0] if valid else duplicates[0])
            continue
        operations = {
            json.dumps(
                {"op": str(item.get("op") or "").strip().lower(),
                 "value": item.get("value")},
                ensure_ascii=False, sort_keys=True, default=str,
            )
            for item in proposals
        }
        if len(operations) > 1:
            rejected.append({
                "path": path,
                "reason": "conflicting_operations_for_same_destination",
                "proposal_count": len(proposals),
            })
            continue
        valid = [item for item in proposals
                 if goal_audit._goal_audit_evidence_is_valid(item, evidence_by_id)]
        coalesced.append(valid[0] if valid else proposals[0])
    return coalesced, rejected


def _canonicalize_existing_member_additions(
    audit: Dict[str, Any],
    protocol: Dict[str, Any],
) -> Dict[str, Any]:
    """Match a semantic patch verb to its exact canonical object destination.

    Models sometimes say ``add`` for an existing object member or ``replace``
    for a missing optional member. They can also say ``replace`` with null when
    they mean to clear an existing optional member. Resolve only destinations
    offered by the semantic schema. Array insertions, unknown paths and
    explicit contract-issue repairs remain strict.
    """
    from . import planning_agents
    if protocol.get("canonical_contract_issues"):
        return audit
    destinations = planning_agents._semantic_goal_audit_patch_destinations(protocol)
    canonical_operations = {
        item["json_pointer"]: item["operation"]
        for item in destinations
        if item["operation"] in {"add", "replace"}
        and not item["json_pointer"].endswith("/-")
    }
    removable_paths = {
        item["json_pointer"] for item in destinations
        if item["operation"] == "remove"
    }
    if not canonical_operations and not removable_paths:
        return audit
    normalized = deepcopy(audit)
    for patch in normalized.get("patches") or []:
        if not isinstance(patch, dict):
            continue
        if (patch.get("op") == "replace" and patch.get("value") is None
                and patch.get("path") in removable_paths):
            patch["op"] = "remove"
            continue
        canonical = canonical_operations.get(patch.get("path"))
        if canonical in {"add", "replace"} and patch.get("op") in {"add", "replace"}:
            patch["op"] = canonical
    return normalized


def _validate_goal_field_dispositions(
    request_envelope: Dict[str, Any],
    dispositions: Any,
    *,
    evidence_sources: List[Dict[str, str]],
) -> Dict[str, Any]:
    findings = goal_audit._noncanonical_goal_field_findings(request_envelope)
    finding_by_index = {
        int(item["finding_index"]): item
        for item in findings
        if isinstance(item.get("finding_index"), int)
    }
    evidence_by_id = {
        str(item.get("evidence_id") or "").strip(): str(item.get("text") or "")
        for item in evidence_sources
        if isinstance(item, dict) and str(item.get("evidence_id") or "").strip()
    }
    items = dispositions if isinstance(dispositions, list) else []
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    seen_findings: Set[int] = set()
    seen_destinations: Set[str] = set()
    for raw_item in items:
        if not isinstance(raw_item, dict):
            rejected.append({"reason": "field_disposition_not_object"})
            continue
        finding_index = raw_item.get("finding_index")
        if isinstance(finding_index, bool) or not isinstance(finding_index, int):
            rejected.append({"reason": "field_disposition_index_invalid"})
            continue
        finding = finding_by_index.get(finding_index)
        source_path = str(raw_item.get("source_path") or "").strip()
        if finding is None:
            rejected.append(
                {
                    "path": source_path,
                    "reason": "field_disposition_finding_missing",
                }
            )
            continue
        if finding_index in seen_findings:
            rejected.append(
                {
                    "path": source_path,
                    "reason": "field_disposition_finding_duplicated",
                }
            )
            continue
        if source_path != str(finding.get("source_path") or ""):
            rejected.append(
                {
                    "path": source_path,
                    "reason": "field_disposition_source_mismatch",
                }
            )
            continue
        action = str(raw_item.get("action") or "").strip().lower()
        if action not in {
            "relocate",
            "remove",
            "contract_gap",
            "needs_user_input",
        }:
            rejected.append(
                {
                    "path": source_path,
                    "reason": "field_disposition_action_invalid",
                }
            )
            continue
        source_tokens = goal_audit._json_pointer_tokens(source_path)
        exists, source_value = _json_pointer_value(
            request_envelope,
            source_tokens,
        )
        if not exists or source_value != finding.get("value"):
            rejected.append(
                {
                    "path": source_path,
                    "reason": "field_disposition_source_changed",
                }
            )
            continue
        destination_items = (
            raw_item.get("destination_patches")
            if isinstance(raw_item.get("destination_patches"), list)
            else []
        )
        if action != "relocate" and destination_items:
            rejected.append(
                {
                    "path": source_path,
                    "reason": "field_disposition_destinations_not_allowed",
                }
            )
            continue
        if action == "relocate" and not destination_items:
            rejected.append(
                {
                    "path": source_path,
                    "reason": "field_disposition_destination_missing",
                }
            )
            continue
        accepted_destinations: List[Dict[str, Any]] = []
        destination_error = ""
        for destination_index, destination in enumerate(destination_items):
            if not isinstance(destination, dict):
                destination_error = "field_disposition_destination_not_object"
                break
            destination_path = str(destination.get("path") or "").strip()
            destination_tokens = goal_audit._json_pointer_tokens(destination_path)
            if (
                not destination_tokens
                or destination_tokens[:4] != source_tokens[:4]
                or destination_path == source_path
            ):
                destination_error = "field_disposition_destination_scope_invalid"
                break
            destination_schema = _canonical_goal_pointer_schema(
                destination_tokens
            )
            if destination_schema is None:
                destination_error = "field_disposition_destination_noncanonical"
                break
            schema_issue = _goal_contract_value_schema_issue(
                destination.get("value"),
                destination_schema,
            )
            if schema_issue:
                destination_error = (
                    "field_disposition_destination_value_invalid:"
                    + schema_issue
                )
                break
            if destination_path in seen_destinations:
                destination_error = "field_disposition_destination_duplicated"
                break
            if not goal_audit._goal_audit_evidence_is_valid(
                destination,
                evidence_by_id,
            ):
                destination_error = "field_disposition_evidence_not_verified"
                break
            parent, final_token = _json_pointer_parent(
                request_envelope,
                destination_tokens,
            )
            if parent is None or final_token is None:
                destination_error = "field_disposition_destination_parent_missing"
                break
            accepted_destinations.append(
                {
                    "destination_index": destination_index,
                    "path": destination_path,
                    "value": deepcopy(destination.get("value")),
                    "evidence_refs": deepcopy(
                        destination.get("evidence_refs") or []
                    ),
                    "evidence_quote": str(
                        destination.get("evidence_quote") or ""
                    ),
                    "reason": str(destination.get("reason") or ""),
                }
            )
        if destination_error:
            rejected.append(
                {
                    "path": source_path,
                    "reason": destination_error,
                }
            )
            continue
        seen_findings.add(finding_index)
        seen_destinations.update(
            item["path"] for item in accepted_destinations
        )
        accepted.append(
            {
                "finding_index": finding_index,
                "action": action,
                "source_path": source_path,
                "destination_patches": accepted_destinations,
                "reason": str(raw_item.get("reason") or ""),
            }
        )
    for finding_index, finding in finding_by_index.items():
        if finding_index not in seen_findings:
            rejected.append(
                {
                    "path": str(finding.get("source_path") or ""),
                    "reason": "noncanonical_field_missing_disposition",
                }
            )
    return {
        "findings": findings,
        "accepted": accepted,
        "rejected": rejected,
    }


def _goal_field_repair_prompt(
    request_envelope: Dict[str, Any],
    dispositions: List[Dict[str, Any]],
) -> str:
    return (
        "Apply the supplied validated field dispositions exactly. Return only the "
        "repair object defined by your response schema.\n\n"
        + json.dumps(
            {
                "current_request_envelope": request_envelope,
                "validated_field_dispositions": dispositions,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _run_goal_field_repair_sync(prompt: str) -> Dict[str, Any]:
    from . import workbench as workbench_agents
    async def _invoke() -> Dict[str, Any]:
        return await workbench_agents._run_goal_contract_repair_agent_once(prompt)

    try:
        return asyncio.run(_invoke())
    except RuntimeError as exc:
        if "running event loop" not in str(exc).lower():
            return {
                "status": "model_failure",
                "reason": f"goal_contract_repair_failed: {exc}",
            }
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_invoke())
        except Exception as nested_exc:
            return {
                "status": "model_failure",
                "reason": f"goal_contract_repair_failed: {nested_exc}",
            }
        finally:
            loop.close()
    except Exception as exc:
        return {
            "status": "model_failure",
            "reason": f"goal_contract_repair_failed: {exc}",
        }


def _apply_goal_field_repair_operations(
    request_envelope: Dict[str, Any],
    dispositions: List[Dict[str, Any]],
    repair_payload: Any,
) -> Dict[str, Any]:
    if not isinstance(repair_payload, dict):
        return {
            "request_envelope": deepcopy(request_envelope),
            "applied": [],
            "rejected": [{"reason": "goal_contract_repair_invalid_payload"}],
        }
    if str(repair_payload.get("status") or "").strip().lower() != "applied":
        return {
            "request_envelope": deepcopy(request_envelope),
            "applied": [],
            "rejected": [
                {
                    "reason": "goal_contract_repair_cannot_apply",
                    "errors": deepcopy(repair_payload.get("errors") or []),
                }
            ],
        }
    if repair_payload.get("errors"):
        return {
            "request_envelope": deepcopy(request_envelope),
            "applied": [],
            "rejected": [{"reason": "goal_contract_repair_reported_errors"}],
        }
    expected: Dict[Tuple[int, Optional[int]], Dict[str, Any]] = {}
    for disposition in dispositions:
        finding_index = int(disposition["finding_index"])
        action = str(disposition.get("action") or "")
        if action == "relocate":
            for destination in disposition.get("destination_patches") or []:
                destination_index = int(destination["destination_index"])
                path = str(destination.get("path") or "")
                exists, _current = _json_pointer_value(
                    request_envelope,
                    goal_audit._json_pointer_tokens(path),
                )
                expected[(finding_index, destination_index)] = {
                    "op": "replace" if exists else "add",
                    "path": path,
                    "value": deepcopy(destination.get("value")),
                }
        if action in {"relocate", "remove"}:
            expected[(finding_index, None)] = {
                "op": "remove",
                "path": str(disposition.get("source_path") or ""),
                "value": None,
            }
    operations = (
        repair_payload.get("operations")
        if isinstance(repair_payload.get("operations"), list)
        else []
    )
    supplied: Dict[Tuple[int, Optional[int]], Dict[str, Any]] = {}
    rejected: List[Dict[str, Any]] = []
    for operation in operations:
        if not isinstance(operation, dict):
            rejected.append({"reason": "goal_contract_repair_operation_not_object"})
            continue
        finding_index = operation.get("finding_index")
        destination_index = operation.get("destination_index")
        if (
            isinstance(finding_index, bool)
            or not isinstance(finding_index, int)
            or isinstance(destination_index, bool)
            or destination_index is not None
            and not isinstance(destination_index, int)
        ):
            rejected.append({"reason": "goal_contract_repair_operation_index_invalid"})
            continue
        key = (finding_index, destination_index)
        if key in supplied:
            rejected.append({"reason": "goal_contract_repair_operation_duplicated"})
            continue
        supplied[key] = operation
    if set(supplied) != set(expected):
        rejected.append({"reason": "goal_contract_repair_operation_set_mismatch"})
    for key, expected_operation in expected.items():
        operation = supplied.get(key)
        if not isinstance(operation, dict):
            continue
        if (
            str(operation.get("op") or "").strip().lower()
            != expected_operation["op"]
            or str(operation.get("path") or "").strip()
            != expected_operation["path"]
            or operation.get("value") != expected_operation["value"]
        ):
            rejected.append(
                {
                    "path": str(operation.get("path") or ""),
                    "reason": "goal_contract_repair_operation_changed",
                }
            )
    if rejected:
        return {
            "request_envelope": deepcopy(request_envelope),
            "applied": [],
            "rejected": rejected,
        }

    updated = deepcopy(request_envelope)
    applied: List[Dict[str, Any]] = []
    ordered_keys = sorted(
        expected,
        key=lambda key: (key[1] is None, key[0], key[1] or 0),
    )
    for key in ordered_keys:
        operation = expected[key]
        tokens = goal_audit._json_pointer_tokens(operation["path"])
        parent, final_token = _json_pointer_parent(updated, tokens)
        if parent is None or final_token is None:
            return {
                "request_envelope": deepcopy(request_envelope),
                "applied": [],
                "rejected": [
                    {
                        "path": operation["path"],
                        "reason": "goal_contract_repair_parent_missing",
                    }
                ],
            }
        if operation["op"] == "remove":
            if isinstance(parent, dict) and final_token in parent:
                del parent[final_token]
            elif isinstance(parent, list) and final_token.isdigit():
                index = int(final_token)
                if index >= len(parent):
                    return {
                        "request_envelope": deepcopy(request_envelope),
                        "applied": [],
                        "rejected": [
                            {
                                "path": operation["path"],
                                "reason": "goal_contract_repair_remove_target_missing",
                            }
                        ],
                    }
                del parent[index]
            else:
                return {
                    "request_envelope": deepcopy(request_envelope),
                    "applied": [],
                    "rejected": [
                        {
                            "path": operation["path"],
                            "reason": "goal_contract_repair_remove_target_missing",
                        }
                    ],
                }
        elif isinstance(parent, dict):
            if operation["op"] == "add" and final_token in parent:
                return {
                    "request_envelope": deepcopy(request_envelope),
                    "applied": [],
                    "rejected": [
                        {
                            "path": operation["path"],
                            "reason": "goal_contract_repair_add_target_exists",
                        }
                    ],
                }
            if operation["op"] == "replace" and final_token not in parent:
                return {
                    "request_envelope": deepcopy(request_envelope),
                    "applied": [],
                    "rejected": [
                        {
                            "path": operation["path"],
                            "reason": "goal_contract_repair_replace_target_missing",
                        }
                    ],
                }
            parent[final_token] = deepcopy(operation["value"])
        else:
            return {
                "request_envelope": deepcopy(request_envelope),
                "applied": [],
                "rejected": [
                    {
                        "path": operation["path"],
                        "reason": "goal_contract_repair_destination_invalid",
                    }
                ],
            }
        applied.append(
            {
                "op": operation["op"],
                "path": operation["path"],
                "finding_index": key[0],
                "destination_index": key[1],
            }
        )
    return {
        "request_envelope": updated,
        "applied": applied,
        "rejected": [],
    }


def _goal_audit_questions(unresolved: Any, *, resolution: str) -> List[str]:
    questions: List[str] = []
    for item in unresolved if isinstance(unresolved, list) else []:
        if not isinstance(item, dict):
            continue
        if str(item.get("resolution") or "").strip().lower() != resolution:
            continue
        question = str(item.get("question") or "").strip()
        if question and question not in questions:
            questions.append(question)
    return questions


def _goal_contract_audit_max_rounds() -> int:
    raw = str(
        os.environ.get("ASO_GOAL_CONTRACT_AUDIT_MAX_ROUNDS") or "12"
    ).strip()
    try:
        value = int(raw)
    except Exception:
        value = 12
    return max(1, min(value, 24))


def _extend_goal_audit_evidence_from_retrieval(
    evidence_sources: List[Dict[str, str]],
    retrieval: Dict[str, Any],
) -> None:
    for index, item in enumerate(retrieval.get("evidence") or []):
        if not isinstance(item, dict):
            continue
        text_parts = [
            str(item.get(field) or "").strip()
            for field in ("title", "note", "source", "url")
            if str(item.get(field) or "").strip()
        ]
        if not text_parts:
            continue
        evidence_sources.append(
            {
                "evidence_id": f"retrieval.{index}",
                "kind": "authoritative_external_source",
                "text": "\n".join(text_parts),
            }
        )


def _goal_audit_obligation_feedback(
    issue_records: List[Dict[str, Any]],
    validation_issue_ledger: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build schema-derived retry feedback for omitted audit obligations."""

    feedback: List[Dict[str, Any]] = []
    for record in issue_records:
        if not isinstance(record, dict):
            continue
        item: Dict[str, Any] = {
            "path": str(record.get("json_pointer") or "").strip(),
            "reason": (
                "open platform validation obligation was not discharged by a "
                "canonical repair or a justified unresolved item"
            ),
            "validation_issue": str(
                record.get("validation_issue") or ""
            ).strip(),
        }
        expected_schema = record.get("expected_schema")
        if isinstance(expected_schema, dict):
            item["expected_schema"] = deepcopy(expected_schema)
        feedback.append(item)

    represented_issues = {
        (
            str(item.get("task_id") or "").strip(),
            str(item.get("validation_issue") or "").strip(),
        )
        for item in issue_records
        if isinstance(item, dict)
    }
    for ledger_item in validation_issue_ledger:
        if not isinstance(ledger_item, dict):
            continue
        ledger_key = (
            str(ledger_item.get("task_id") or "").strip(),
            str(ledger_item.get("validation_issue") or "").strip(),
        )
        if ledger_key in represented_issues:
            continue
        feedback.append(
            {
                "path": "",
                "reason": (
                    "open platform validation obligation was not discharged; "
                    "select its destination from the canonical catalog or return "
                    "a justified unresolved item"
                ),
                "validation_issue": ledger_key[1],
                "localization": str(
                    ledger_item.get("localization") or ""
                ).strip(),
                "localized_json_pointers": deepcopy(
                    ledger_item.get("localized_json_pointers") or []
                ),
            }
        )
    return feedback


def _discard_unmaterialized_output_refs(request_envelope: Dict[str, Any]) -> None:
    """A future deliverable cannot also be a present input artifact.

    The graph planner may copy requested output paths into artifact_refs.
    Remove only exact paths declared as this graph's outputs that do not yet
    exist. A pre-existing file at the same path remains available as an input.
    Dependencies carry generated task artifacts to later graph steps.
    """
    outputs = {
        str(item.get("path") or "").strip()
        for item in request_envelope.get("final_outputs") or []
        if isinstance(item, dict) and str(item.get("path") or "").strip()
    }
    pending = {path for path in outputs if not Path(path).expanduser().exists()}
    tasks = [task for task in request_envelope.get("tasks") or [] if isinstance(task, dict)]
    task_ids = {str(task.get("task_id") or "").strip() for task in tasks}
    task_types = {str(task.get("task_id") or "").strip(): task_dependencies._normalize_task_type_value(task.get("task_type"))
                  for task in tasks}
    dependencies: Dict[str, Set[str]] = {}
    for item in request_contracts._normalize_request_dependencies(request_envelope.get("task_dependencies"), task_ids, tasks):
        dependencies.setdefault(str(item.get("downstream_task_id") or "").strip(), set()).add(
            str(item.get("upstream_task_id") or "").strip())
    output_tasks = {str(item.get("task_id") or "").strip()
                    for item in request_envelope.get("final_outputs") or []
                    if isinstance(item, dict) and str(item.get("path") or "").strip()}
    request_text = str(request_envelope.get("request_text") or "")
    for task in request_envelope.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        context = task.get("context")
        if not isinstance(context, dict):
            continue
        task_id = str(task.get("task_id") or "").strip()
        generated_dependencies = {dep for dep in dependencies.get(task_id, set())
                                  if task_types.get(dep) == "design_new_asos" and dep in output_tasks}
        holders = [context]
        if isinstance(context.get("structured_goal"), dict):
            holders.append(context["structured_goal"])
        for holder in holders:
            refs = holder.get("artifact_refs")
            if not isinstance(refs, list):
                continue
            holder["artifact_refs"] = [
                ref for ref in refs
                if not (isinstance(ref, dict) and (
                    str(ref.get("path") or "").strip() in pending
                    or (generated_dependencies
                        and str(ref.get("artifact_type") or "").strip() == "design_output"
                        and not Path(str(ref.get("path") or "")).expanduser().exists()
                        and str(ref.get("path") or "").strip() not in request_text)
                ))
            ]


def _review_coordinate_convention_question(request_text, qa_history, request_envelope):
    """Review answers semantically; mentioning a convention is not adopting it."""
    from . import planning_agents
    from ..coordinate_conversion import coordinate_convention_question
    question = coordinate_convention_question(request_text, [], request_envelope)
    if not question:
        return None
    planned = {'status':'need_clarification', 'questions':[question],
               'reason':'explicit_genomic_coordinate_convention_missing',
               'request_envelope':deepcopy(request_envelope)}
    if not qa_history:
        return planned
    evidence = json.dumps({'request':request_text, 'clarification_history':qa_history},
                          ensure_ascii=False)
    return run_async_from_sync(
        lambda: planning_agents._review_request_clarifications_if_needed(evidence, planned))


def _repair_request_envelope_if_needed(
    *,
    request_text: str,
    run_dir: str,
    structured_goal: Optional[Dict[str, Any]],
    request_envelope: Dict[str, Any],
    qa_history: List[Dict[str, str]],
    semantic_audit: bool = False,
    required_goal_fields: Optional[List[str]] = None,
) -> Dict[str, Any]:
    from . import planning_agents
    request_envelope = deepcopy(request_envelope)
    if not qa_history and not structured_goal:
        from ..inline_records import normalize_inline_question
        normalize_inline_question(request_envelope, request_text, input_paths._artifact_ref_path)
    _discard_unmaterialized_output_refs(request_envelope)
    from ..translation_start_contract import canonicalize_translation_start_program_windows
    for task in request_envelope.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        context = task.get("context")
        if isinstance(context, dict) and isinstance(context.get("structured_goal"), dict):
            canonicalize_translation_start_program_windows(context["structured_goal"])
    required_goal_fields = list(required_goal_fields or [])
    coordinate_review = _review_coordinate_convention_question(request_text, qa_history, request_envelope)
    if coordinate_review is not None:
        if str(coordinate_review.get('status') or '') != 'ready' or coordinate_review.get('error'):
            return coordinate_review
        # The normal evidence-bound contract audit below still verifies the
        # selected convention and its provenance; no coordinates are filled here.
    evidence_sources = goal_audit._goal_audit_evidence_sources(request_text, qa_history)
    retrieval_attempted = False
    previous_signature = ""
    repair_feedback: List[Dict[str, Any]] = []
    unresolved_feedback: List[Dict[str, Any]] = []
    seen_envelope_signatures: Dict[str, int] = {}
    repair_history: List[Dict[str, Any]] = []
    previous_rejection_signature = ""

    repairs_applied = False
    max_repair_rounds = _goal_contract_audit_max_rounds() + 2
    # A successful repair on the last correction round still requires an
    # independent semantic verification call. Reserve that call explicitly
    # instead of treating an otherwise clean repaired envelope as a failure.
    total_audit_rounds = max_repair_rounds + 1
    for audit_round in range(total_audit_rounds):
        goal_audit._extend_goal_audit_evidence_from_declared_artifacts(
            evidence_sources,
            request_envelope,
        )
        validation = goal_checks._request_validation_summary(request_envelope)
        tasks = [
            task
            for task in (request_envelope.get("tasks") or [])
            if isinstance(task, dict)
        ]
        task_ids = {
            str(task.get("task_id") or "").strip()
            for task in tasks
            if str(task.get("task_id") or "").strip()
        }
        explicit_blocked_ids = {
            task_id
            for task_id in goal_checks._explicit_blocked_tasks_by_id(
                request_envelope,
                task_ids,
            ).keys()
            if isinstance(validation.get("tasks"), dict)
            and str(
                (validation["tasks"].get(task_id) or {}).get("status") or ""
            ).strip().lower()
            == "blocked"
        }
        tasks_present = bool(tasks)
        must_pause_for_clarification = bool(
            validation.get("orphan_blocked_tasks")
            or goal_checks._validation_has_blocked_design_tasks(validation)
            or (
                validation.get("clarification_queue")
                and not validation.get("runnable_task_ids")
            )
            or (explicit_blocked_ids and not validation.get("runnable_task_ids"))
        )
        if must_pause_for_clarification and not (
            semantic_audit and tasks_present
        ):
            questions = goal_checks._clarification_questions_for_request_issues(
                [],
                request_envelope,
            )
            if questions:
                return {
                    "status": "need_clarification",
                    "questions": questions,
                    "reason": "blocking_request_fields_missing",
                }

        issues = goal_checks._request_envelope_validation_issues(request_envelope)
        issue_records = goal_audit._goal_contract_issue_records(
            request_envelope,
            validation,
        )
        if semantic_audit:
            for task_index, task in enumerate(tasks):
                if task_dependencies._normalize_task_type_value(task.get("task_type")) != "design_new_asos":
                    continue
                context = task.get("context") or {}
                if isinstance(context.get("structured_goal"), dict) and context["structured_goal"]:
                    for field in required_goal_fields:
                        if field in context["structured_goal"]:
                            continue
                        pointer = f"/tasks/{task_index}/context/structured_goal/{goal_audit._json_pointer_escape(field)}"
                        if any(record["json_pointer"] == pointer for record in issue_records):
                            continue
                        issue_records.append({
                            "task_id": str(task.get("task_id") or ""),
                            "validation_issue": f"context.structured_goal.{field}",
                            "canonical_path": f"context.structured_goal.{field}",
                            "json_pointer": pointer, "required_operation": "add",
                            "expected_schema": deepcopy(CANONICAL_GOAL_FIELD_SCHEMAS[field]),
                        })
                    continue
                required_schema = canonical_structured_goal_schema()
                required_schema["required"] = sorted(set(required_schema["required"]) | set(required_goal_fields))
                issue_records.append({
                    "task_id": str(task.get("task_id") or ""),
                    "validation_issue": "context.structured_goal",
                    "canonical_path": "context.structured_goal",
                    "json_pointer": f"/tasks/{task_index}/context/structured_goal",
                    "required_operation": "replace" if "structured_goal" in context else "add",
                    "expected_schema": required_schema,
                })
        validation_issue_instances = goal_audit._goal_validation_issue_instances(
            validation,
            issue_records,
        )
        validation_issue_ledger: List[Dict[str, Any]] = []
        if validation_issue_instances:
            candidate_destinations = (
                goal_audit._goal_validation_candidate_destinations(
                    request_envelope,
                    validation_issue_instances,
                )
            )
            localization = goal_audit._run_goal_validation_issue_localization_sync(
                {
                    "validation_issue_instances": (
                        validation_issue_instances
                    ),
                    "candidate_destinations": candidate_destinations,
                }
            )
            localization_error = str(
                localization.get("error") or ""
            ).strip()
            if localization_error:
                return {
                    "status": "model_failure",
                    "reason": localization_error,
                    "model_reason": str(
                        localization.get("reason") or ""
                    ).strip(),
                }
            localized_records, validation_issue_ledger = (
                goal_audit._goal_validation_localization_records(
                    request_envelope,
                    validation_issue_instances,
                    candidate_destinations,
                    localization,
                )
            )
            existing_pointers = {
                str(record.get("json_pointer") or "").strip()
                for record in issue_records
                if isinstance(record, dict)
                and str(record.get("json_pointer") or "").strip()
            }
            issue_records.extend(
                record
                for record in localized_records
                if str(record.get("json_pointer") or "").strip()
                not in existing_pointers
            )
        noncanonical_findings = (
            []
            if issue_records
            else goal_audit._noncanonical_goal_field_findings(request_envelope)
        )
        should_semantically_audit = bool(
            tasks_present
            and not issues
            # Calculation-only graphs have no native ASO goal to synthesize.
            # Their compiler and program contract reviews own these checks.
            and ((semantic_audit and any(
                task_dependencies._normalize_task_type_value(task.get("task_type"))
                not in {"sandbox_analysis", "build_composite_report"}
                for task in tasks
            )) or noncanonical_findings)
        )
        if not issues and not should_semantically_audit:
            ready_envelope = deepcopy(request_envelope)
            if validation.get("clarification_queue"):
                ready_envelope["blocked_tasks"] = deepcopy(
                    validation.get("clarification_queue")
                )
            else:
                ready_envelope.pop("blocked_tasks", None)
            return {
                "status": "ready",
                "request_envelope": request_contracts._finalize_request_envelope_contract(
                    ready_envelope
                ),
            }

        signature = json.dumps(
            {
                "request_envelope": request_envelope,
                "issues": issue_records,
                "noncanonical_fields": noncanonical_findings,
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        if signature == previous_signature:
            return {
                "status": "model_failure",
                "reason": "goal_contract_audit_no_progress",
                "remaining_issues": issues,
            }
        cycle_start = seen_envelope_signatures.get(signature)
        repair_cycle_history = (
            deepcopy(repair_history[cycle_start:])
            if isinstance(cycle_start, int)
            else []
        )
        seen_envelope_signatures.setdefault(signature, len(repair_history))
        previous_signature = signature

        prompt = goal_audit._goal_audit_prompt(
            request_envelope=request_envelope,
            validation_issues=issues,
            issue_records=issue_records,
            evidence_sources=evidence_sources,
            validation_issue_ledger=validation_issue_ledger,
            semantic_audit=should_semantically_audit,
            post_repair_verification=(
                should_semantically_audit and repairs_applied
            ),
            repair_feedback=repair_feedback,
            unresolved_feedback=unresolved_feedback,
            repair_cycle_history=repair_cycle_history,
            latest_repair_transition=repair_history[-1] if repair_history else None,
            required_goal_fields=required_goal_fields,
        )
        unresolved_feedback = []
        audited = goal_audit._run_goal_audit_sync(prompt)
        if audited.get("status") == "model_failure":
            return audited

        if (should_semantically_audit and not issue_records and not noncanonical_findings
                and str(audited.get("status") or "").lower() == "valid"):
            # A broad schema audit can overlook compound executable semantics.
            # Verify each independent constraint scope with the same model,
            # evidence-bound patch protocol and unchanged user evidence. Repairs
            # rejoin the normal bounded apply/verify loop below.
            protocol = planning_agents._goal_audit_protocol_payload(prompt)
            for entry in protocol.get("region_constraint_execution") or []:
                for scope in entry["scopes"]:
                    pointer = entry["goal_pointer"] + scope["scope"].rstrip("/") + "/region_constraints"
                    focused_prompt = goal_audit._goal_audit_prompt(
                        request_envelope=request_envelope, validation_issues=[], issue_records=[],
                        evidence_sources=evidence_sources, semantic_audit=True,
                        post_repair_verification=repairs_applied,
                        latest_repair_transition=repair_history[-1] if repair_history else None,
                        required_goal_fields=required_goal_fields,
                        semantic_scope_pointers=[pointer],
                    )
                    focused = goal_audit._run_goal_audit_sync(focused_prompt)
                    if str(focused.get("status") or "").lower() != "valid":
                        audited = focused
                        break
                if audited is not None and str(audited.get("status") or "").lower() != "valid":
                    break
            if audited.get("status") == "model_failure":
                return audited

            if str(audited.get("status") or "").lower() == "valid":
                for entry in protocol.get("coordinate_execution") or []:
                    focused_prompt = goal_audit._goal_audit_prompt(
                        request_envelope=request_envelope, validation_issues=[], issue_records=[],
                        evidence_sources=evidence_sources, semantic_audit=True,
                        post_repair_verification=repairs_applied,
                        latest_repair_transition=repair_history[-1] if repair_history else None,
                        required_goal_fields=required_goal_fields,
                        semantic_scope_pointers=[entry["goal_pointer"] + pointer
                                                 for pointer in entry["audit_scope_pointers"]],
                    )
                    focused = goal_audit._run_goal_audit_sync(focused_prompt)
                    if str(focused.get("status") or "").lower() != "valid":
                        audited = focused
                        break
                if audited.get("status") == "model_failure":
                    return audited

        audit_status = str(audited.get("status") or "").strip().lower()
        raw_patches = (
            audited.get("patches")
            if isinstance(audited.get("patches"), list)
            else []
        )
        patches = _goal_audit_effective_patches(
            request_envelope,
            raw_patches,
        )
        patches, conflicting_patches = _coalesce_goal_audit_patches(
            patches, evidence_sources=evidence_sources)
        replacements = (
            audited.get("goal_replacements")
            if isinstance(audited.get("goal_replacements"), list)
            else []
        )
        field_dispositions = (
            audited.get("field_dispositions")
            if isinstance(audited.get("field_dispositions"), list)
            else []
        )
        disposition_result: Dict[str, Any] = {
            "findings": [],
            "accepted": [],
            "rejected": [],
        }
        if not issue_records:
            disposition_result = _validate_goal_field_dispositions(
                request_envelope,
                field_dispositions,
                evidence_sources=evidence_sources,
            )
            if disposition_result.get("rejected"):
                repair_feedback = _goal_audit_repair_feedback(
                    disposition_result.get("rejected")
                )
                if audit_round + 1 < total_audit_rounds:
                    previous_signature = ""
                    continue
                return {
                    "status": "model_failure",
                    "reason": "goal_contract_audit_rejected_field_disposition",
                    "rejected_dispositions": disposition_result.get(
                        "rejected"
                    ),
                }
        elif field_dispositions and not (patches or replacements):
            repair_feedback = _goal_audit_repair_feedback(
                [
                    {
                        "source_path": item.get("source_path"),
                        "reason": "field_dispositions_deferred_until_contract_issues_are_repaired",
                    }
                    for item in field_dispositions
                    if isinstance(item, dict)
                ]
            )
            if audit_round + 1 < total_audit_rounds:
                previous_signature = ""
                continue
            return {
                "status": "model_failure",
                "reason": "goal_contract_audit_field_dispositions_without_canonical_repairs",
            }

        accepted_dispositions = disposition_result.get("accepted") or []
        if accepted_dispositions and (patches or replacements):
            repair_feedback = _goal_audit_repair_feedback(
                [
                    {
                        "source_path": item.get("source_path"),
                        "reason": "field_disposition_deferred_until_canonical_patches_are_applied",
                    }
                    for item in accepted_dispositions
                    if isinstance(item, dict)
                ]
            )
            accepted_dispositions = []
        contract_gaps = [
            item
            for item in accepted_dispositions
            if str(item.get("action") or "") == "contract_gap"
        ]
        if contract_gaps:
            return {
                "status": "model_failure",
                "reason": "goal_contract_registry_gap",
                "details": {"field_dispositions": contract_gaps},
            }
        unresolved = (
            audited.get("unresolved")
            if isinstance(audited.get("unresolved"), list)
            else []
        )
        no_op_only_verdict = bool(
            audit_status in {"repairable", "needs_clarification"}
            and raw_patches
            and not patches
            and not replacements
            and not field_dispositions
            and not unresolved
            and not issues
            and not noncanonical_findings
        )
        if no_op_only_verdict:
            audit_status = "valid"
        executable_repairs = bool(
            patches or replacements or accepted_dispositions
        )
        if unresolved:
            adjudication = goal_audit._run_goal_unresolved_adjudication_sync(
                {
                    "evidence_sources": planning_agents._evidence_sources_with_quote_spans(
                        evidence_sources
                    ),
                    "current_request_envelope": request_envelope,
                    "platform_execution_validation": validation,
                    "canonical_contract_issues": issue_records,
                    "canonical_destination_catalog": (
                        canonical_goal_destination_catalog()
                    ),
                    "canonical_requirement_catalog": (
                        canonical_goal_requirement_catalog()
                    ),
                    "proposed_unresolved": (
                        _goal_unresolved_with_path_context(
                            request_envelope,
                            unresolved,
                        )
                    ),
                }
            )
            adjudication_error = str(adjudication.get("error") or "").strip()
            if adjudication_error:
                return {
                    "status": "model_failure",
                    "reason": adjudication_error,
                    "model_reason": str(adjudication.get("reason") or "").strip(),
                }
            verdicts = {
                int(item.get("unresolved_index")): item
                for item in adjudication.get("verdicts") or []
                if isinstance(item, dict)
                and isinstance(item.get("unresolved_index"), int)
                and not isinstance(item.get("unresolved_index"), bool)
            }
            repair_dispositions = {
                "repair_from_evidence",
                "remove_model_authored_field",
            }
            unresolved_feedback = [
                {
                    "path": str(verdict.get("canonical_path") or "").strip(),
                    "required_action": str(verdict.get("disposition") or "").strip(),
                    "reason": str(verdict.get("reason") or "").strip(),
                    "rejected_unresolved": deepcopy(unresolved[index]),
                }
                for index, verdict in sorted(verdicts.items())
                if str(verdict.get("disposition") or "").strip()
                in repair_dispositions
            ]
            if unresolved_feedback:
                if executable_repairs:
                    previous_signature = ""
                elif audit_round + 1 < total_audit_rounds:
                    previous_signature = ""
                    continue
                else:
                    return {
                        "status": "model_failure",
                        "reason": "goal_contract_unresolved_adjudication_not_repaired",
                        "details": {"feedback": unresolved_feedback},
                    }
            source_questions = [
                str(unresolved[index].get("question") or "").strip()
                for index, verdict in sorted(verdicts.items())
                if str(verdict.get("disposition") or "").strip()
                == "source_retrieval"
                and isinstance(unresolved[index], dict)
                and str(unresolved[index].get("question") or "").strip()
            ]
            user_questions = [
                str(unresolved[index].get("question") or "").strip()
                for index, verdict in sorted(verdicts.items())
                if str(verdict.get("disposition") or "").strip() == "user_input"
                and isinstance(unresolved[index], dict)
                and str(unresolved[index].get("question") or "").strip()
            ]
            if (
                not source_questions
                and not user_questions
                and not unresolved_feedback
            ):
                audit_status = (
                    "repairable" if executable_repairs else "valid"
                )
        else:
            source_questions = _goal_audit_questions(
                unresolved,
                resolution="source_retrieval",
            )
            user_questions = _goal_audit_questions(
                unresolved,
                resolution="user_input",
            )
        if source_questions and not executable_repairs and not retrieval_attempted:
            retrieval_attempted = True
            retrieval = model_calls._run_answer_web_retrieval(
                request_text=request_text,
                config={
                    "needed": True,
                    "required": True,
                    "reason": "Resolve externally answerable goal-contract audit findings before asking the user.",
                    "queries": source_questions,
                    "source_policy": "primary_sources_only",
                    "max_searches": min(len(source_questions), 3),
                },
            )
            if retrieval.get("success"):
                _extend_goal_audit_evidence_from_retrieval(
                    evidence_sources,
                    retrieval,
                )
                previous_signature = ""
                continue
            return {
                "status": "model_failure",
                "reason": "goal_contract_source_retrieval_failed",
                "details": {
                    "queries": source_questions,
                    "errors": retrieval.get("errors") or [],
                },
            }

        needs_user_dispositions = [
            item
            for item in accepted_dispositions
            if str(item.get("action") or "") == "needs_user_input"
        ]
        if needs_user_dispositions and not user_questions:
            return {
                "status": "model_failure",
                "reason": "goal_contract_field_disposition_question_missing",
                "details": {"field_dispositions": needs_user_dispositions},
            }
        if user_questions and not executable_repairs:
            return {
                "status": "need_clarification",
                "questions": user_questions,
                "reason": "blocking_request_fields_missing_from_evidence",
            }
        if source_questions and not executable_repairs:
            return {
                "status": "model_failure",
                "reason": "goal_contract_source_retrieval_unresolved",
                "details": {"queries": source_questions},
            }

        if audit_status == "valid":
            if (
                issues
                or issue_records
                or patches
                or replacements
                or field_dispositions
                or noncanonical_findings
            ):
                obligation_feedback = _goal_audit_obligation_feedback(
                    issue_records,
                    validation_issue_ledger,
                )
                if (
                    obligation_feedback
                    and audit_round + 1 < total_audit_rounds
                ):
                    repair_feedback = obligation_feedback
                    previous_signature = ""
                    continue
                return {
                    "status": "model_failure",
                    "reason": "goal_contract_audit_invalid_valid_verdict",
                    "remaining_issues": issues,
                    "open_obligations": obligation_feedback,
                }
            if should_semantically_audit and any(
                task_dependencies._normalize_task_type_value(task.get("task_type"))
                == "design_new_asos"
                and not (
                    isinstance(task.get("context"), dict)
                    and isinstance(task["context"].get("structured_goal"), dict)
                    and task["context"]["structured_goal"]
                )
                for task in tasks
            ):
                return {
                    "status": "model_failure",
                    "reason": "goal_contract_audit_valid_with_missing_design_goal",
                }
            return {
                "status": "ready",
                "request_envelope": request_contracts._finalize_request_envelope_contract(
                    request_envelope
                ),
            }
        if audit_status not in {"repairable", "needs_clarification"} or not (
            patches or replacements or accepted_dispositions
        ):
            obligation_feedback = _goal_audit_obligation_feedback(
                issue_records,
                validation_issue_ledger,
            )
            if conflicting_patches:
                obligation_feedback = [
                    *obligation_feedback,
                    *_goal_audit_repair_feedback(conflicting_patches),
                ]
            if obligation_feedback and audit_round + 1 < total_audit_rounds:
                repair_feedback = obligation_feedback
                previous_signature = ""
                continue
            return {
                "status": "model_failure",
                "reason": "goal_contract_audit_missing_repairs_or_clarification",
                "remaining_issues": issues,
                "open_obligations": obligation_feedback,
            }
        replacement_result = _goal_replacement_patches(
            request_envelope,
            replacements,
        )
        patch_result = _apply_goal_audit_patches(
            request_envelope,
            [*replacement_result["patches"], *patches],
            issue_records=issue_records,
            evidence_sources=evidence_sources,
        )
        patch_result["rejected"] = [
            *replacement_result["rejected"],
            *conflicting_patches,
            *patch_result.get("rejected", []),
        ]
        if accepted_dispositions:
            executable_dispositions = [
                item
                for item in accepted_dispositions
                if str(item.get("action") or "") in {"relocate", "remove"}
            ]
            if not executable_dispositions:
                return {
                    "status": "model_failure",
                    "reason": "goal_contract_audit_no_executable_field_dispositions",
                }
            repair_payload = _run_goal_field_repair_sync(
                _goal_field_repair_prompt(
                    request_envelope,
                    executable_dispositions,
                )
            )
            if repair_payload.get("status") == "model_failure":
                return repair_payload
            field_repair_result = _apply_goal_field_repair_operations(
                request_envelope,
                executable_dispositions,
                repair_payload,
            )
            patch_result = {
                "request_envelope": field_repair_result[
                    "request_envelope"
                ],
                "applied": field_repair_result.get("applied") or [],
                "rejected": [
                    *patch_result.get("rejected", []),
                    *field_repair_result.get("rejected", []),
                ],
            }
        if patch_result.get("rejected") and not patch_result.get("applied"):
            repair_feedback = _goal_audit_repair_feedback(
                patch_result.get("rejected")
            )
            rejection_signature = json.dumps(
                repair_feedback,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            repeated_rejection = bool(
                rejection_signature
                and rejection_signature == previous_rejection_signature
            )
            previous_rejection_signature = rejection_signature
            if audit_round + 1 < total_audit_rounds and not repeated_rejection:
                previous_signature = ""
                continue
            return {
                "status": "model_failure",
                "reason": "goal_contract_audit_rejected_patch",
                "rejected_patches": patch_result.get("rejected"),
            }
        if not patch_result.get("applied"):
            return {
                "status": "model_failure",
                "reason": "goal_contract_audit_no_applicable_patches",
            }
        repairs_applied = True
        previous_rejection_signature = ""
        repair_feedback = _goal_audit_repair_feedback(
            patch_result.get("rejected")
        )
        before_repair = deepcopy(request_envelope)
        patched_envelope, _declared_contract_paths_resolved = (
            goal_checks._resolved_declared_contract_blocks(
                patch_result["request_envelope"]
            )
        )
        request_envelope = request_contracts._build_request_envelope(
            request_text=request_text,
            request_id=task_dependencies._default_request_id(request_text, run_dir),
            structured_goal={},
            raw_envelope=patched_envelope,
            finalize_design_contract=False,
        )
        from ..goal_repair_verification import envelope_changes
        repair_history.append({
            "audit_round": audit_round + 1,
            "applied_repairs": deepcopy(patch_result.get("applied") or []),
            "field_dispositions": deepcopy(accepted_dispositions),
            "changes": envelope_changes(before_repair, request_envelope),
        })

    final_validation = goal_checks._request_validation_summary(request_envelope)
    final_issues = goal_checks._request_envelope_validation_issues(request_envelope)
    if semantic_audit and repairs_applied:
        return {
            "status": "model_failure",
            "reason": "goal_contract_audit_verification_not_completed",
            "remaining_issues": final_issues,
        }
    if final_issues or goal_checks._validation_has_blocked_design_tasks(final_validation):
        return {
            "status": "model_failure",
            "reason": "goal_contract_audit_attempts_exhausted",
            "remaining_issues": final_issues,
        }
    request_envelope.pop("blocked_tasks", None)
    return {
        "status": "ready",
        "request_envelope": request_contracts._finalize_request_envelope_contract(
            request_envelope
        ),
    }
