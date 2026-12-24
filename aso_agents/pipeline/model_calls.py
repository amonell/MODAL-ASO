"""Run schema-checked model calls and handle recoverable response errors."""

import json
import os
from copy import deepcopy
from jsonschema import Draft202012Validator
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    clarifications as clarification_rules, runtime as runtime_services, task_graph as task_dependencies,
)
from .runtime import _coerce_bool
from agents import Agent, Runner
from aso_agents.llm_provider import build_hosted_web_search_tool, create_response
from aso_agents.model_defaults import DEFAULT_MODEL, RoleOutputLimit
from aso_agents.request_workbench_agent import request_workbench_agent
from aso_agents.structured_outputs import (
    DESIGN_GOAL_SYNTHESIS_OUTPUT_SCHEMA, GOAL_CONTRACT_AUDIT_OUTPUT_SCHEMA, normalize_strict_output,
    REQUEST_GRAPH_REVIEW_OUTPUT_SCHEMA, REQUEST_WORKBENCH_OUTPUT_SCHEMA,
)


def _json_schema_validation_error_details(
    payload: Any,
    schema: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return [{"path": "$", "message": "$: expected a JSON object", "schema": schema}]
    validator = Draft202012Validator(schema)
    root_errors = list(validator.iter_errors(payload))

    def _leaf_errors(error: Any) -> List[Any]:
        context = getattr(error, "context", None)
        if not isinstance(context, list) or not context:
            return [error]
        # Nullable objects must be repaired as objects. The error from the
        # alternative null branch merely repeats the entire invalid payload
        # and obscures the field-level correction. Select compatible types
        # for diagnostics only; never relax the schema used for validation.
        if error.validator in {"anyOf", "oneOf"}:
            compatible = set()
            for index, branch in enumerate(error.validator_value):
                if not isinstance(branch, dict):
                    continue
                types = branch.get("type")
                if types is None:
                    compatible.add(index)
                    continue
                types = types if isinstance(types, list) else [types]
                if any(validator.TYPE_CHECKER.is_type(error.instance, kind) for kind in types):
                    compatible.add(index)
            relevant = [child for child in context
                        if child.schema_path and child.schema_path[0] in compatible]
            if relevant:
                context = relevant
        # Path-bound patch schemas are discriminated by op/path. Errors from
        # unrelated union branches give contradictory repair instructions and
        # can fill the diagnostic limit before the actual value error appears.
        # Narrow diagnostics only; the full schema still decides validity.
        if error.validator in {"anyOf", "oneOf"} and isinstance(error.instance, dict):
            matching_branches: Set[int] = set()
            for index, branch in enumerate(error.validator_value):
                if not isinstance(branch, dict):
                    continue
                properties = branch.get("properties")
                if not isinstance(properties, dict):
                    continue
                discriminators = {
                    key: child
                    for key, child in properties.items()
                    if isinstance(child, dict)
                    and ("const" in child or "enum" in child)
                }
                if discriminators and all(
                    key in error.instance
                    and ("const" not in child or error.instance[key] == child["const"])
                    and ("enum" not in child or error.instance[key] in child["enum"])
                    for key, child in discriminators.items()
                ):
                    matching_branches.add(index)
            relevant = [
                child for child in context
                if child.schema_path and child.schema_path[0] in matching_branches
            ]
            if relevant:
                context = relevant
        leaves: List[Any] = []
        for child in context:
            leaves.extend(_leaf_errors(child))
        return leaves

    detailed_errors = [
        leaf
        for error in root_errors
        for leaf in _leaf_errors(error)
    ]
    errors = sorted(
        detailed_errors or root_errors,
        key=lambda error: tuple(str(item) for item in error.absolute_path),
    )
    details: List[Dict[str, Any]] = []
    for error in errors:
        path = "$"
        for item in error.absolute_path:
            path += f"[{item}]" if isinstance(item, int) else f".{item}"
        message = f"{path}: {error.message}"
        # Distinct union schemas can emit the same message. Retain their
        # contracts here so deduplicating diagnostics cannot invent certainty.
        details.append({"path": path, "message": message,
                        "schema": error.schema if isinstance(error.schema, dict) else {}})
    return details


def _json_schema_validation_errors(
    payload: Any,
    schema: Dict[str, Any],
) -> List[str]:
    messages: List[str] = []
    for item in _json_schema_validation_error_details(payload, schema):
        if item["message"] not in messages:
            messages.append(item["message"])
        if len(messages) >= 12:
            break
    return messages


def _request_workbench_contract_errors(payload: Any) -> List[str]:
    errors = _json_schema_validation_errors(
        payload,
        REQUEST_WORKBENCH_OUTPUT_SCHEMA,
    )
    if errors or not isinstance(payload, dict):
        return errors
    status = str(payload.get("status") or "").strip().lower()
    questions = payload.get("questions")
    reason = payload.get("reason")
    envelope = payload.get("request_envelope")
    if status == "ready":
        if not isinstance(envelope, dict):
            errors.append("$.request_envelope: ready output requires a complete envelope")
        if questions != []:
            errors.append("$.questions: ready output requires an empty array")
        if reason is not None:
            errors.append("$.reason: ready output requires null")
    elif status == "need_clarification":
        # The transport schema permits null before a graph can be constructed.
        # Only a ready response must contain an executable envelope.
        if not isinstance(questions, list) or not questions:
            errors.append(
                "$.questions: clarification output requires at least one question"
            )
    elif status == "out_of_scope" and envelope is not None:
        errors.append("$.request_envelope: out_of_scope output requires null")
    if status == "ready" and isinstance(envelope, dict):
        task_ids = {task.get("task_id") for task in envelope.get("tasks") or []}
        for index, output in enumerate(envelope.get("final_outputs") or []):
            if isinstance(output, dict) and output.get("task_id") and output["task_id"] not in task_ids:
                errors.append(f"$.request_envelope.final_outputs[{index}].task_id: unknown output producer")
        from ..species_targets import scope_contract_errors
        for index, task in enumerate(envelope.get("tasks") or []):
            context = task.get("context") or {}
            goal = {**context, **(context.get("structured_goal") or {})}
            # Task context is a graph proposal, while the goal is synthesized
            # separately. Cross-object disagreements belong to the evidence-bound
            # envelope repair below; rejecting here makes that repair unreachable.
            for field, reason in scope_contract_errors(goal).items():
                errors.append(f"$.request_envelope.tasks[{index}].context.structured_goal.{field}: {reason}")
    return errors


def _request_parse_contract_errors(
    payload: Any,
    *,
    reused_envelope_preseed: bool,
) -> List[str]:
    if not reused_envelope_preseed:
        # The reviewer attaches field help after the workbench has returned.
        # Validate it separately. The planner cannot supply its own review.
        if isinstance(payload, dict) and "question_details" in payload:
            draft = dict(payload)
            details = draft.pop("question_details")
            errors = _request_workbench_contract_errors(draft)
            if errors:
                return errors
            if draft.get("status") != "need_clarification":
                return ["$.question_details: only valid for pending questions"]
            questions = draft["questions"]
            detail_schema = {
                "type": "array", "maxItems": len(questions),
                "items": {"type": "object", "additionalProperties": False,
                          "required": ["question", "reason"],
                          "properties": {"question": {"type": "string", "enum": questions},
                                         "reason": {"type": "string", "minLength": 1},
                                         "why_this_matters": {"type": "string", "minLength": 1}}},
            }
            if not Draft202012Validator(detail_schema).is_valid(details):
                return ["$.question_details: expected explanations for current questions"]
            if len({item["question"] for item in details}) != len(details):
                return ["$.question_details: repeated explanation for one question"]
            return []
        return _request_workbench_contract_errors(payload)
    if not isinstance(payload, dict):
        return ["$: expected an internal request-parse object"]
    errors: List[str] = []
    if str(payload.get("status") or "").strip().lower() != "ready":
        errors.append("$.status: internal envelope preseed must be ready")
    if payload.get("questions") != []:
        errors.append("$.questions: internal envelope preseed requires an empty array")
    if payload.get("reason") is not None:
        errors.append("$.reason: internal envelope preseed requires null")
    envelope = payload.get("request_envelope")
    if not isinstance(envelope, dict) or not envelope:
        errors.append(
            "$.request_envelope: internal envelope preseed requires a canonical envelope"
        )
    elif not isinstance(envelope.get("tasks"), list) or not envelope.get("tasks"):
        errors.append(
            "$.request_envelope.tasks: internal envelope preseed requires at least one task"
        )
    return errors


def _request_graph_review_contract_errors(
    payload: Any,
    schema: Optional[Dict[str, Any]] = None,
) -> List[str]:
    errors = _json_schema_validation_errors(
        payload,
        schema or REQUEST_GRAPH_REVIEW_OUTPUT_SCHEMA,
    )
    if errors or not isinstance(payload, dict):
        return errors
    status = str(payload.get("status") or "").strip().lower()
    issues = payload.get("issues")
    if status == "valid" and issues != []:
        errors.append("$.issues: valid graph review requires an empty array")
    elif status == "revise" and (not isinstance(issues, list) or not issues):
        from ..input_file_roles import has_non_candidate_file
        if has_non_candidate_file(payload):
            return errors
        errors.append("$.issues: revise graph review requires at least one issue")
    return errors


def _upstream_task_ids(task_id: str, dependencies: Dict[str, Set[str]]) -> Set[str]:
    upstream: Set[str] = set()
    pending = list(dependencies.get(task_id, ()))
    while pending:
        parent = pending.pop()
        if parent != task_id and parent not in upstream:
            upstream.add(parent)
            pending.extend(dependencies.get(parent, ()))
    return upstream


def _executor_capability_issues(
    request_envelope: Dict[str, Any], request_evidence: str = "",
) -> List[Dict[str, Any]]:
    """Reject graph nodes whose declared inputs exceed their executor's capabilities.

    This is a topology check, not an interpretation of request prose.  A
    self-contained calculation cannot satisfy a declared mandatory external
    reference lookup, regardless of what the requested molecule or gene is.
    """
    issues: List[Dict[str, Any]] = []
    task_items = [task for task in request_envelope.get("tasks") or [] if isinstance(task, dict)]
    task_types = {task_dependencies._normalize_task_type_value(task.get("task_type")) for task in task_items}
    tasks_by_id = {str(task.get("task_id")): task for task in task_items if task.get("task_id")}
    # The V3 workbench schema declares edges in task_dependencies.  Later
    # normalized graphs may also attach depends_on to task objects.  Inspect
    # both representations so a valid raw graph is not rejected before it can
    # be normalized or executed.
    dependencies_by_downstream: Dict[str, Set[str]] = {
        task_id: {str(name) for name in task.get("depends_on") or []}
        for task_id, task in tasks_by_id.items()
    }
    for edge in request_envelope.get("task_dependencies") or []:
        if not isinstance(edge, dict):
            continue
        upstream = str(edge.get("upstream_task_id") or "").strip()
        downstream = str(edge.get("downstream_task_id") or "").strip()
        if upstream in tasks_by_id and downstream in tasks_by_id:
            dependencies_by_downstream.setdefault(downstream, set()).add(upstream)
    # A missing file cannot be both a task's input and its own future output.
    # Compare explicit absolute paths only: relative inputs and outputs use
    # different runtime roots, which are not available during graph planning.
    # Existing files permit in-place analysis, and a declared ancestor producer
    # can make the same path available before this task runs.
    def absolute_declared_path(value: Any) -> Optional[Path]:
        if not isinstance(value, str) or not value.strip():
            return None
        path = Path(value.strip()).expanduser()
        return Path(os.path.normpath(str(path))) if path.is_absolute() else None

    producers_by_path: Dict[Path, Set[str]] = {}
    for output in request_envelope.get("final_outputs") or []:
        if not isinstance(output, dict):
            continue
        path = absolute_declared_path(output.get("path"))
        producer = str(output.get("task_id") or "").strip()
        if path is not None and producer in tasks_by_id:
            producers_by_path.setdefault(path, set()).add(producer)
    for index, task in enumerate(request_envelope.get("tasks") or []):
        if not isinstance(task, dict):
            continue
        task_id = str(task.get("task_id") or "").strip()
        context = task.get("context") if isinstance(task.get("context"), dict) else {}
        for field in ("artifact_refs", "provided_aso_files"):
            for ref_index, ref in enumerate(context.get(field) or []):
                path = absolute_declared_path(ref.get("path") if isinstance(ref, dict) else ref)
                producers = producers_by_path.get(path, set())
                if (path is None or task_id not in producers or path.is_file()
                        or _upstream_task_ids(task_id, dependencies_by_downstream) & producers):
                    continue
                issues.append({
                    "category": "wrong_dependency",
                    "task_ids": [task_id],
                    "path": f"/tasks/{index}/context/{field}/{ref_index}",
                    "reason": f"The input {path} does not exist and is declared as this task's "
                              "own output, with no earlier producer at that path. Consume the "
                              "recorded artifacts of an explicitly connected upstream task, "
                              "or declare an upstream operation that creates the input before "
                              "this task runs. Keep the requested calculation and final output; "
                              "do not invent placeholder source records or future input paths.",
                })
    classifications = {
        str(item).strip().casefold().replace(" ", "_")
        for item in request_envelope.get("request_classifications") or []
        if isinstance(item, str)
    }
    # A target-relative evaluation can supply the physical evidence for a
    # comparison, but its executor does not perform the separate set-level
    # comparison operation. Check the typed request classification against
    # graph capabilities before a per-molecule table is mislabeled as a set
    # comparison deliverable.
    # The planner's typed label may qualify the compared set by its target or
    # provenance (for example, ``submitted_set_comparison``).  The stable
    # operation is the terminal ``set_comparison`` type, independent of that
    # qualifier.  Keep this check on typed metadata, not request prose.
    if (any(label == "set_comparison" or label.endswith("_set_comparison")
            for label in classifications)
            and task_types.intersection({"evaluate_existing_aso_set", "design_new_asos"})):
        sources = [task for task in task_items if task_dependencies._normalize_task_type_value(task.get("task_type"))
                   in {"evaluate_existing_aso_set", "design_new_asos"}]
        comparisons = [task for task in task_items if task_dependencies._normalize_task_type_value(task.get("task_type"))
                       == "compare_aso_sets"]
        source_ids = {str(task.get("task_id")) for task in sources if task.get("task_id")}
        compare_ids = {str(task.get("task_id")) for task in comparisons if task.get("task_id")}
        if not comparisons:
            issues.append({
                "category": "missing_comparison_operation",
                "task_ids": sorted(source_ids),
                "path": "/tasks",
                "reason": "The typed request asks for an ASO set comparison, but the graph only "
                          "produces target-relative molecule evidence. Add a compare_aso_sets task "
                          "that consumes the relevant completed set evidence; an evaluation table "
                          "or its export cannot substitute for a set-level comparison.",
            })
        else:
            if not any(_upstream_task_ids(str(task.get("task_id")), dependencies_by_downstream) & source_ids
                       for task in comparisons if task.get("task_id")):
                issues.append({
                    "category": "missing_comparison_dependency",
                    "task_ids": sorted(compare_ids),
                    "path": "/tasks",
                    "reason": "A target-relative set comparison must depend on its completed "
                              "evaluation or design evidence. Connect compare_aso_sets to its "
                              "source task rather than describing an unexecuted comparison.",
                })
            outputs = [item for item in request_envelope.get("final_outputs") or []
                       if isinstance(item, dict)]
            report_ids = {str(task.get("task_id")) for task in task_items
                          if task.get("task_id") and
                          task_dependencies._normalize_task_type_value(task.get("task_type")) == "build_composite_report"
                          and _upstream_task_ids(str(task.get("task_id")), dependencies_by_downstream) & compare_ids}
            if outputs and not any(str(item.get("task_id")) in compare_ids | report_ids
                                   for item in outputs):
                issues.append({
                    "category": "comparison_not_delivered",
                    "task_ids": sorted(compare_ids),
                    "path": "/final_outputs",
                    "reason": "Bind at least one requested comparison deliverable to the "
                              "compare_aso_sets task or to a composite report that consumes it. "
                              "A per-molecule evaluation export does not deliver the set comparison.",
                })
    # The workbench's canonical envelope does not carry request_text.  Check
    # identities against the original user evidence passed by the caller,
    # rather than rejecting an accession merely because it was omitted from
    # the envelope or a supplied table's columns.
    visible_identity_text = (
        str(request_evidence or "") + "\n"
        + str(request_envelope.get("request_text") or "")
    )
    public_refs = list(request_envelope.get("artifact_refs") or [])
    for graph_task in request_envelope.get("tasks") or []:
        graph_context = graph_task.get("context") if isinstance(graph_task, dict) else None
        if isinstance(graph_context, dict):
            public_refs.extend(graph_context.get("artifact_refs") or [])
            public_refs.extend(graph_context.get("provided_aso_files") or [])
    for item in public_refs:
        if not isinstance(item, dict):
            continue
        source = Path(str(item.get("path") or ""))
        if source.is_file() and source.stat().st_size <= 1_000_000:
            try:
                visible_identity_text += "\n" + source.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                pass
    visible_identity_text = visible_identity_text.casefold()
    for index, task in enumerate(request_envelope.get("tasks") or []):
        if not isinstance(task, dict):
            continue
        task_type = task_dependencies._normalize_task_type_value(task.get("task_type"))
        context = task.get("context") if isinstance(task.get("context"), dict) else {}
        retrieval = context.get("web_retrieval") if isinstance(context.get("web_retrieval"), dict) else {}
        task_id = str(task.get("task_id") or "").strip()
        declared_transcripts = [context.get("transcript_id")]
        declared_transcripts.extend(item.get("transcript_id") for item in
                                    context.get("evaluation_targets") or [] if isinstance(item, dict))
        for transcript_id in declared_transcripts:
            if not isinstance(transcript_id, str) or not transcript_id.strip() or not visible_identity_text:
                continue
            accession = transcript_id.strip().split(".", 1)[0].casefold()
            if accession not in visible_identity_text:
                issues.append({
                    "category": "unattested_reference_identity",
                    "task_ids": [task_id] if task_id else [],
                    "path": f"/tasks/{index}/context/transcript_id",
                    "reason": "The graph treats a transcript accession as a user-selected reference although it is absent from the request and supplied artifacts. Keep a canonical or feature-level request unbound until the native reference resolver selects an accession from the stated catalog.",
                })
        # Target metadata alone does not establish a missing reference or a
        # native prediction requirement. The evidence-bound graph review
        # assesses those needs against the actual available inputs.
        if task_type == "sandbox_analysis" and retrieval.get("required") is True:
            issues.append({
                "category": "wrong_task_type", "task_ids": [task_id] if task_id else [],
                "path": f"/tasks/{index}/task_type",
                "reason": "The proposed task declares mandatory external reference retrieval. sandbox_analysis computes over available inputs. Select a native task that can resolve and verify the required reference, preserving the supplied records, requested outputs and dependencies.",
            })
        if task_type != "sandbox_analysis" and task.get("native") is False:
            issues.append({
                "category": "wrong_task_type", "task_ids": [task_id] if task_id else [],
                "path": f"/tasks/{index}/native",
                "reason": "A native task is marked for sandbox execution, which bypasses its reference-aware executor. Keep this task native or change its task type only if the original operation is self-contained over supplied data.",
            })
    return issues


def _explicit_output_artifact_paths(request_text: str) -> List[Path]:
    """Read literal paths in the platform's /output namespace from user evidence.

    This is path-token parsing, not inference of a biological intent or an
    output format from prose. The request graph must still bind each path to a
    producer and the delivery check must see the physical artifact.
    """
    text = str(request_text or "")
    marker = "/output/"
    allowed = frozenset(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._/"
    )
    suffixes = {".csv", ".tsv", ".md", ".markdown", ".json", ".xlsx"}
    paths: List[Path] = []
    cursor = 0
    while True:
        start = text.find(marker, cursor)
        if start < 0:
            break
        end = start + len(marker)
        while end < len(text) and text[end] in allowed:
            end += 1
        cursor = max(end, start + len(marker))
        literal = text[start:end].rstrip(".")
        path = Path(literal)
        if (
            path.suffix.lower() in suffixes
            and path.is_absolute()
            and path.parts[:2] == ("/", "output")
            and ".." not in path.parts
            and path not in paths
        ):
            paths.append(path)
    return paths


def _request_output_graph_issues(
    request_evidence: str,
    request_envelope: Dict[str, Any],
) -> List[Dict[str, Any]]:
    from . import exports as report_exports
    required = _explicit_output_artifact_paths(request_evidence)
    declared = {
        str(path)
        for path in report_exports._requested_output_paths("/", request_envelope.get("final_outputs"))
    }
    missing = [str(path) for path in required if str(path) not in declared]
    if not missing:
        return []
    return [{
        "category": "missing_final_output",
        "task_ids": [],
        "path": "/final_outputs",
        "reason": "Bind every literal requested /output artifact to its complete path and producing task: "
        + ", ".join(missing),
    }]


def _design_goal_synthesis_contract_errors(payload: Any) -> List[str]:
    errors = _json_schema_validation_errors(
        payload,
        DESIGN_GOAL_SYNTHESIS_OUTPUT_SCHEMA,
    )
    if errors or not isinstance(payload, dict):
        return errors
    status = str(payload.get("status") or "").strip().lower()
    questions = payload.get("questions")
    reason = payload.get("reason")
    goal = payload.get("structured_goal")
    if status == "ready":
        if questions != []:
            errors.append("$.questions: ready synthesis requires an empty array")
        if reason is not None:
            errors.append("$.reason: ready synthesis requires null")
        if not isinstance(goal, dict) or not goal:
            errors.append("$.structured_goal: ready synthesis requires a complete goal")
    elif status == "needs_clarification":
        if not isinstance(questions, list) or not questions:
            errors.append(
                "$.questions: needs_clarification synthesis requires at least one question"
            )
        if not isinstance(reason, str) or not reason.strip():
            errors.append(
                "$.reason: needs_clarification synthesis requires a reason"
            )
    if status == "ready" and isinstance(goal, dict):
        from ..species_targets import scope_contract_errors
        errors.extend(f"$.structured_goal.{field}: {reason}" for field, reason in scope_contract_errors(goal).items())
    return errors


def _goal_contract_audit_contract_errors(
    payload: Any,
    schema: Optional[Dict[str, Any]] = None,
) -> List[str]:
    errors = _json_schema_validation_errors(
        payload,
        schema or GOAL_CONTRACT_AUDIT_OUTPUT_SCHEMA,
    )
    if errors or not isinstance(payload, dict):
        return errors
    status = str(payload.get("status") or "").strip().lower()
    patches = payload.get("patches") if isinstance(payload.get("patches"), list) else []
    replacements = (
        payload.get("goal_replacements")
        if isinstance(payload.get("goal_replacements"), list)
        else []
    )
    dispositions = (
        payload.get("field_dispositions")
        if isinstance(payload.get("field_dispositions"), list)
        else []
    )
    unresolved = (
        payload.get("unresolved")
        if isinstance(payload.get("unresolved"), list)
        else []
    )
    if status == "valid" and any(
        (patches, replacements, dispositions, unresolved)
    ):
        errors.append("$: valid audit output cannot contain repairs or unresolved items")
    elif status == "repairable" and not any(
        (patches, replacements, dispositions)
    ):
        errors.append("$: repairable audit output requires at least one repair")
    elif status == "needs_clarification" and not unresolved:
        errors.append(
            "$: needs_clarification audit output requires an unresolved item"
        )
    return errors


def _normalize_goal_contract_audit_status(payload: Any) -> Any:
    """Derive the audit status from its typed result channels."""

    if not isinstance(payload, dict):
        return payload
    normalized = deepcopy(payload)
    patches = normalized.get("patches") if isinstance(normalized.get("patches"), list) else []
    replacements = (
        normalized.get("goal_replacements")
        if isinstance(normalized.get("goal_replacements"), list)
        else []
    )
    dispositions = (
        normalized.get("field_dispositions")
        if isinstance(normalized.get("field_dispositions"), list)
        else []
    )
    unresolved = (
        normalized.get("unresolved")
        if isinstance(normalized.get("unresolved"), list)
        else []
    )
    normalized["status"] = (
        "needs_clarification"
        if unresolved
        else "repairable"
        if any((patches, replacements, dispositions))
        else "valid"
    )
    return normalized


def _structured_output_retry_prompt(
    original_prompt: str,
    validation_errors: List[str],
    schema: Dict[str, Any],
    rejected_response: Any = None,
) -> str:
    properties = schema.get("properties")
    allowed_top_level_keys = (
        sorted(str(key) for key in properties)
        if isinstance(properties, dict)
        else []
    )
    required = schema.get("required")
    required_top_level_keys = (
        [str(key) for key in required]
        if isinstance(required, list)
        else []
    )
    def schema_node(path: str) -> Dict[str, Any]:
        """Follow the validator's JSON path without relaxing the actual schema."""
        if not path.startswith("$."):
            return {}
        tokens: List[Any] = []
        for part in path[2:].split("."):
            while "[" in part:
                head, rest = part.split("[", 1)
                if head:
                    tokens.append(head)
                if "]" not in rest:
                    return {}
                index, part = rest.split("]", 1)
                if not index.isdecimal():
                    return {}
                tokens.append(int(index))
            if part:
                tokens.append(part)
        node: Any = schema
        for token in tokens:
            if not isinstance(node, dict):
                return {}
            choices = node.get("anyOf") or node.get("oneOf")
            if isinstance(choices, list):
                expected = "array" if isinstance(token, int) else "object"
                compatible = [choice for choice in choices
                              if isinstance(choice, dict) and choice.get("type") == expected]
                node = compatible[0] if len(compatible) == 1 else {}
            if isinstance(token, int):
                node = node.get("items") if isinstance(node, dict) else None
            else:
                node = (node.get("properties") or {}).get(token) if isinstance(node, dict) else None
        if isinstance(node, dict):
            choices = node.get("anyOf") or node.get("oneOf")
            if isinstance(choices, list):
                compatible = [choice for choice in choices
                              if isinstance(choice, dict) and choice.get("type") == "object"]
                node = compatible[0] if len(compatible) == 1 else {}
        return node if isinstance(node, dict) else {}

    # A union can contain many object schemas distinguished by op/path or
    # other literals. The validator already narrows those branches against
    # the rejected instance. Reuse its actual leaf contract rather than the
    # first object branch, which may describe an entirely unrelated field.
    rejected_value = clarification_rules._decode_json_like(rejected_response) if isinstance(rejected_response, str) else rejected_response
    error_details = _json_schema_validation_error_details(rejected_value, schema)
    nested_contracts = []
    for error in validation_errors[:4]:
        path = error.split(":", 1)[0]
        matching = [item for item in error_details if item["path"] == path]
        if matching:
            schemas = {json.dumps(item["schema"], sort_keys=True) for item in matching}
            # Unmatched discriminators can leave multiple possible schemas.
            # Keep the validation errors/full schema, without an invented hint.
            if len(schemas) != 1:
                continue
            node = matching[0]["schema"]
        else:
            node = schema_node(path)
        if not node:
            continue
        fields = node.get("properties")
        contract: Dict[str, Any] = {"path": path}
        if isinstance(fields, dict):
            contract["allowed_keys"] = sorted(fields)
            contract["required_keys"] = list(node.get("required") or [])
        for name in ("type", "enum", "const", "minItems", "maxItems"):
            if name in node:
                contract[name] = node[name]
        items = node.get("items")
        if isinstance(items, dict) and isinstance(items.get("properties"), dict):
            contract["items"] = {"type": items.get("type"),
                                 "allowed_keys": sorted(items["properties"]),
                                 "required_keys": list(items.get("required") or [])}
        nested_contracts.append(contract)
    return (
        "The prior response was rejected because it did not satisfy the required "
        "JSON contract. Produce a new, complete response from the original "
        "input. Do not return a fragment, commentary, or a partial object. Preserve "
        "every user-supplied literal exactly. Begin with the required JSON object "
        "immediately, keep it compact, and do not recursively review your own "
        "analysis. Recreate the entire object: include every required key even when "
        "its value is an empty array or object, and use no top-level key outside the "
        "allowed set.\n\n"
        "Validation errors:\n"
        + json.dumps(validation_errors, ensure_ascii=False, indent=2)
        + "\n\nContracts at the rejected paths (not a replacement for the full schema):\n"
        + json.dumps(nested_contracts, ensure_ascii=False, indent=2)
        + "\n\nKeep scientific constraints and user literals in permitted fields. "
        "When a property is rejected at a nested path, correct that nested "
        "object rather than moving the property to its parent or discarding "
        "the scientific requirement. A singular field cannot contain a "
        "semicolon-joined list when the contract requires one value.\n"
        + "\n\nRejected response:\n"
        + json.dumps(rejected_response, ensure_ascii=False, default=str)
        + "\n\nTreat each validation path and its allowed enum/const values as "
        "authoritative. Correct the value at that exact path; do not rename the "
        "field or move it to another key."
        + "\n\nTop-level JSON contract:\n"
        + json.dumps(
            {
                "required_keys": required_top_level_keys,
                "allowed_keys": allowed_top_level_keys,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n\nOriginal input:\n"
        + str(original_prompt)
    )


async def _run_schema_validated_agent_once(
    *,
    agent: Agent,
    prompt: str,
    schema: Dict[str, Any],
    error_prefix: str,
    contract_validator: Optional[Any] = None,
    invalid_output_recovery: Optional[Any] = None,
    max_attempts: int = 4,
    attempt_observer: Optional[Any] = None,
) -> Dict[str, Any]:
    from ..runtime_warnings import request_check

    attempts = max(1, int(max_attempts))
    validation_errors: List[str] = []
    last_contract_invalid_output: Optional[Dict[str, Any]] = None
    rejected_response: Any = None
    for attempt in range(attempts):
        active_prompt = (
            prompt
            if attempt == 0
            else _structured_output_retry_prompt(
                prompt,
                validation_errors,
                schema,
                rejected_response,
            )
        )
        with request_check(error_prefix, retry=attempt > 0):
            result = await Runner.run(agent, input=active_prompt, max_steps=4)
        rejected_response = result.final_output
        if callable(attempt_observer):
            attempt_observer(attempt + 1, {'prompt': active_prompt, 'raw_response': result.final_output})
        try:
            parsed = clarification_rules._parse_llm_json_object(result.final_output, error_prefix)
        except RuntimeError as exc:
            validation_errors = [str(exc)]
            last_contract_invalid_output = None
            continue
        parsed = normalize_strict_output(parsed, schema)
        rejected_response = deepcopy(parsed)
        response_error = str(parsed.get("error") or "").strip()
        response_reason = str(parsed.get("reason") or "").strip()
        if (
            response_error == "incomplete_response"
            and response_reason == "max_output_tokens"
            and attempt + 1 < attempts
        ):
            validation_errors = [
                "incomplete_response: max_output_tokens; emit the complete compact "
                "JSON object before spending additional tokens on analysis"
            ]
            continue
        if (
            response_error == "invalid_structured_output"
            and attempt + 1 < attempts
        ):
            validation_errors = [
                response_reason
                or "invalid_structured_output: regenerate against the supplied schema"
            ]
            continue
        if response_error:
            return parsed
        validation_errors = (
            contract_validator(parsed)
            if callable(contract_validator)
            else _json_schema_validation_errors(parsed, schema)
        )
        if not validation_errors:
            return parsed
        last_contract_invalid_output = deepcopy(parsed)
    if callable(invalid_output_recovery) and last_contract_invalid_output is not None:
        recovered = invalid_output_recovery(
            last_contract_invalid_output,
            list(validation_errors),
        )
        if isinstance(recovered, dict):
            recovery_errors = (
                contract_validator(recovered)
                if callable(contract_validator)
                else _json_schema_validation_errors(recovered, schema)
            )
            if not recovery_errors:
                return recovered
    return {
        "error": "invalid_structured_output",
        "reason": "; ".join(validation_errors)
        or f"{error_prefix} failed structured-output validation",
    }


def _optional_json_object(payload: Any) -> Dict[str, Any]:
    try:
        parsed = clarification_rules._parse_llm_json_object(payload, "json_payload")
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _normalize_answer_web_retrieval_config(
    task_context: Dict[str, Any],
    request_envelope: Optional[Dict[str, Any]] = None,
    request_text: str = "",
) -> Dict[str, Any]:
    context = task_context if isinstance(task_context, dict) else {}
    envelope = request_envelope if isinstance(request_envelope, dict) else {}
    raw = context.get("web_retrieval")
    if not isinstance(raw, dict):
        raw = envelope.get("web_retrieval") if isinstance(envelope.get("web_retrieval"), dict) else {}
    queries = task_dependencies._normalize_text_list(raw.get("queries") if isinstance(raw, dict) else None)
    needed_value = _coerce_bool(raw.get("needed") if isinstance(raw, dict) else None)
    needed = bool(needed_value) if needed_value is not None else bool(queries)
    required_value = _coerce_bool(raw.get("required") if isinstance(raw, dict) else None)
    required = bool(required_value) if required_value is not None else False
    source_policy = str((raw.get("source_policy") if isinstance(raw, dict) else "") or "official_first").strip().lower()
    if source_policy not in {"official_first", "primary_sources_only", "general_web"}:
        source_policy = "official_first"
    if needed and not queries:
        summary = str(envelope.get("request_summary") or "").strip()
        query_seed = " ".join(part for part in (summary, request_text) if part).strip()
        if query_seed:
            queries = [query_seed[:240]]
    max_searches_raw = raw.get("max_searches") if isinstance(raw, dict) else None
    try:
        max_searches = int(max_searches_raw)
    except Exception:
        max_searches = 3
    max_searches = min(max(max_searches, 1), 3)
    return {
        "needed": needed,
        "required": required,
        "reason": str((raw.get("reason") if isinstance(raw, dict) else "") or "").strip(),
        "queries": queries[:max_searches],
        "source_policy": source_policy,
        "max_searches": max_searches,
    }


def _answer_web_retrieval_requested(context: Dict[str, Any]) -> bool:
    return bool(_normalize_answer_web_retrieval_config(context).get("needed"))


def _extract_response_text_and_citations(blocks: Any) -> Tuple[str, List[Dict[str, Any]]]:
    text_parts: List[str] = []
    citations: List[Dict[str, Any]] = []
    if not isinstance(blocks, list):
        return "", []
    for item in blocks:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "").strip()
        if kind in {"output_text", "text"}:
            text_parts.append(str(item.get("text") or ""))
            annotations = item.get("annotations")
            if isinstance(annotations, list):
                citations.extend(entry for entry in annotations if isinstance(entry, dict))
        elif kind == "message":
            for segment in item.get("content") or []:
                if not isinstance(segment, dict):
                    continue
                segment_kind = str(segment.get("type") or "").strip()
                if segment_kind in {"output_text", "text"}:
                    text_parts.append(str(segment.get("text") or ""))
                    annotations = segment.get("annotations")
                    if isinstance(annotations, list):
                        citations.extend(entry for entry in annotations if isinstance(entry, dict))
    return "\n".join(part for part in text_parts if part).strip(), citations


def _normalize_answer_web_evidence(
    evidence: Any,
    citations: Optional[List[Dict[str, Any]]] = None,
    *,
    max_items: int = 8,
) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []

    def _add_item(source: Any, url: Any, note: Any = None, title: Any = None) -> None:
        item: Dict[str, str] = {}
        source_text = str(source or "").strip()
        url_text = str(url or "").strip()
        title_text = str(title or "").strip()
        note_text = str(note or "").strip()
        if source_text:
            item["source"] = source_text
        if title_text:
            item["title"] = title_text
        if url_text:
            item["url"] = url_text
        if note_text:
            item["note"] = note_text
        if item and item not in normalized:
            normalized.append(item)

    if isinstance(evidence, list):
        for entry in evidence:
            if isinstance(entry, dict):
                _add_item(
                    entry.get("source") or entry.get("domain"),
                    entry.get("url") or entry.get("link") or entry.get("uri"),
                    entry.get("note") or entry.get("summary"),
                    entry.get("title"),
                )
            elif isinstance(entry, str) and entry.strip():
                _add_item(None, None, entry.strip(), None)

    for citation in citations or []:
        if not isinstance(citation, dict):
            continue
        source = (
            citation.get("source_name")
            or citation.get("domain")
            or ((citation.get("source") or {}).get("name") if isinstance(citation.get("source"), dict) else None)
        )
        title = (
            citation.get("title")
            or citation.get("text")
            or ((citation.get("source") or {}).get("title") if isinstance(citation.get("source"), dict) else None)
        )
        url = (
            citation.get("url")
            or citation.get("uri")
            or citation.get("link")
            or ((citation.get("source") or {}).get("url") if isinstance(citation.get("source"), dict) else None)
        )
        _add_item(source, url, None, title)
        if len(normalized) >= max_items:
            break
    return normalized[:max_items]


def _answer_web_search_prompt(
    *,
    query: str,
    request_text: str,
    source_policy: str,
    reason: str,
) -> str:
    policy_text = {
        "official_first": "Prioritize official vendor, platform, standards, or publisher documentation. Use other sources only when official sources are unavailable and clearly label them.",
        "primary_sources_only": "Use primary sources only, such as official databases, publisher documentation, or original references. Do not rely on summaries unless they link to primary sources.",
        "general_web": "Use reliable sources and clearly identify provenance.",
    }.get(source_policy, "Prioritize official or primary sources.")
    return (
        "Use web search to gather concise source-backed evidence for an ASO workbench answer.\n"
        f"{policy_text}\n"
        "Return exactly one JSON object with keys: "
        "{\"summary\": string, \"answerable\": boolean, "
        "\"evidence\": [{\"source\": string, \"title\": string, \"url\": string, \"note\": string}], "
        "\"unresolved_questions\": [string]}.\n"
        "Do not wrap the JSON in markdown fences. Do not include long quotations.\n\n"
        f"User request:\n{request_text}\n\n"
        f"Retrieval reason:\n{reason or '(not specified)'}\n\n"
        f"Focused search query:\n{query}"
    )


def _run_answer_web_search_once(
    *,
    query: str,
    request_text: str,
    source_policy: str,
    reason: str,
) -> Dict[str, Any]:
    model = (
        str(os.environ.get("ASO_ANSWER_WEB_SEARCH_MODEL") or os.environ.get("ASO_WORKBENCH_RESPONSE_MODEL") or "")
        .strip()
        or DEFAULT_MODEL
    )
    prompt = _answer_web_search_prompt(
        query=query,
        request_text=request_text,
        source_policy=source_policy,
        reason=reason,
    )
    # Reasoning tokens count against max_output_tokens.  Source-backed answers
    # need room for search reasoning plus a complete cited JSON object.
    tokens = 8192
    token_ceiling = 32768
    last_response: Dict[str, Any] = {}
    try:
        provider_config = runtime_services.get_provider_config()
        hosted_search_tool = build_hosted_web_search_tool(provider_config, max_uses=3)
    except Exception as exc:
        return {"query": query, "error": f"answer_web_search_failed: {exc}"}
    for _attempt in range(3):
        payload = {
            "model": model,
            "input": prompt,
            "tools": [hosted_search_tool],
            "max_tool_calls": 3,
            "parallel_tool_calls": False,
            "max_output_tokens": RoleOutputLimit(tokens),
        }
        try:
            from ..review_limits import before_model_request
            before_model_request()
            data = create_response(payload, provider_config)
        except Exception as exc:
            return {"query": query, "error": f"answer_web_search_failed: {exc}"}
        last_response = data if isinstance(data, dict) else {}
        if (
            last_response.get("status") == "incomplete"
            and (last_response.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
        ):
            tokens = min(tokens * 2, token_ceiling)
            continue
        break

    if not last_response:
        return {"query": query, "error": "answer_web_search_failed: empty response"}
    if last_response.get("status") == "incomplete":
        return {
            "query": query,
            "error": f"answer_web_search_incomplete: {last_response.get('incomplete_details')}",
            "response_id": last_response.get("id"),
        }
    output_text, citations = _extract_response_text_and_citations(last_response.get("output") or [])
    if not output_text:
        output_text = str(last_response.get("output_text") or "").strip()
    parsed = _optional_json_object(output_text)
    evidence = _normalize_answer_web_evidence(parsed.get("evidence"), citations)
    summary = str(parsed.get("summary") or "").strip()
    if not summary and output_text:
        summary = output_text.splitlines()[0][:500]
    answerable_value = _coerce_bool(parsed.get("answerable")) if parsed else None
    return {
        "query": query,
        "status": "ok",
        "response_id": last_response.get("id"),
        "summary": summary,
        "answerable": bool(answerable_value) if answerable_value is not None else bool(evidence),
        "evidence": evidence,
        "unresolved_questions": clarification_rules._normalize_questions_input(parsed.get("unresolved_questions")),
    }


def _run_answer_web_retrieval(
    *,
    request_text: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    queries = task_dependencies._normalize_text_list(config.get("queries"))[: int(config.get("max_searches") or 3)]
    retrieval: Dict[str, Any] = {
        "used": bool(config.get("needed")),
        "required": bool(config.get("required")),
        "reason": str(config.get("reason") or "").strip(),
        "source_policy": str(config.get("source_policy") or "official_first").strip(),
        "queries": queries,
        "evidence": [],
        "summaries": [],
        "errors": [],
    }
    if not retrieval["used"]:
        return retrieval
    if not queries:
        retrieval["errors"].append("no_queries")
        return retrieval
    seen_evidence: Set[Tuple[str, str, str]] = set()
    for query in queries:
        result = _run_answer_web_search_once(
            query=query,
            request_text=request_text,
            source_policy=str(retrieval["source_policy"]),
            reason=str(retrieval["reason"]),
        )
        if result.get("error"):
            retrieval["errors"].append(str(result.get("error")))
            continue
        summary = str(result.get("summary") or "").strip()
        if summary:
            retrieval["summaries"].append({"query": query, "summary": summary})
        for entry in result.get("evidence") or []:
            if not isinstance(entry, dict):
                continue
            key = (
                str(entry.get("source") or "").strip(),
                str(entry.get("title") or "").strip(),
                str(entry.get("url") or "").strip(),
            )
            if key in seen_evidence:
                continue
            seen_evidence.add(key)
            retrieval["evidence"].append(entry)
    retrieval["success"] = bool(retrieval["evidence"])
    return retrieval


async def _run_request_workbench_agent_once(prompt: str) -> Dict[str, Any]:
    agent = request_workbench_agent
    if os.environ.get("MODAL_ASO_SPACE_QUESTIONS") == "1":
        from copy import copy
        agent = copy(agent)
        agent.instructions += (
            "\nThe person answering is using a web form with text fields. Ask short, direct questions. "
            "For missing report entries, ask them to paste the entries into the field. "
            "Ask for the original observations in the form the reader has. Do not require them to "
            "count, group or calculate results you can derive. Ask for a separate reported result "
            "only when needed as an input, such as an independent total to check. "
            "When rows can be empty, ask for an explicit marker for each missing row. "
            "Keep any marker the reader supplied. Never ask for blank lines as they can be trimmed. "
            "Do not request extra columns, identifiers, labels or formatting unless the task needs them. "
            "Use one field per independent decision. A list, group of related values or symbol key "
            "belongs in one field. Name the items together and ask for their meanings and any "
            "required category in that field. Do not ask again for information it will supply. "
            "Keep independent inputs separate, especially when the reader asks for separate questions. "
            "Keep each question to one direct sentence with essential input instructions. "
            "When the requested output needs labels for multiple lists, explain how to separate "
            "each list's name from the entries so a heading is never mistaken for a data row. "
            "They cannot attach another file mid-run or grant access through a local file path. "
            "Ask only for details still missing after their latest reply."
        )
    return await _run_schema_validated_agent_once(
        agent=agent,
        prompt=prompt,
        schema=REQUEST_WORKBENCH_OUTPUT_SCHEMA,
        error_prefix="request_workbench_agent",
        contract_validator=_request_workbench_contract_errors,
    )


def _request_clarification_review_schema(question_count: int) -> Dict[str, Any]:
    bounded_count = max(0, int(question_count))
    return {
        "type": "object",
        "properties": {
            "blocking_question_indexes": {
                "type": "array",
                "maxItems": bounded_count,
                "uniqueItems": True,
                "items": {
                    "type": "integer",
                    **({"enum": list(range(bounded_count))} if bounded_count else {}),
                },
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
            "reason": {"type": "string", "minLength": 1},
        },
        "required": [
            "blocking_question_indexes",
            "additional_blocking_questions",
            "reason",
        ],
        "additionalProperties": False,
    }


def _goal_validation_issue_localization_schema(
    issue_instances: List[Dict[str, Any]],
    candidate_destinations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    candidate_indexes_by_task: Dict[str, List[int]] = {}
    for candidate in candidate_destinations:
        if not isinstance(candidate, dict):
            continue
        task_id = str(candidate.get("task_id") or "").strip()
        candidate_index = candidate.get("candidate_index")
        if (
            not task_id
            or isinstance(candidate_index, bool)
            or not isinstance(candidate_index, int)
        ):
            continue
        candidate_indexes_by_task.setdefault(task_id, []).append(
            candidate_index
        )

    verdict_branches: List[Dict[str, Any]] = []
    for issue_index, issue in enumerate(issue_instances):
        task_id = str(issue.get("task_id") or "").strip()
        candidate_indexes = sorted(
            set(candidate_indexes_by_task.get(task_id, []))
        )
        base_properties: Dict[str, Any] = {
            "issue_index": {
                "type": "integer",
                "enum": [issue_index],
            },
            "reason": {"type": "string", "minLength": 1},
        }
        if candidate_indexes:
            verdict_branches.append(
                {
                    "type": "object",
                    "properties": {
                        **deepcopy(base_properties),
                        "resolution": {
                            "type": "string",
                            "enum": ["localized"],
                        },
                        "candidate_indexes": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": len(candidate_indexes),
                            "uniqueItems": True,
                            "items": {
                                "type": "integer",
                                "enum": candidate_indexes,
                            },
                        },
                    },
                    "required": [
                        "issue_index",
                        "resolution",
                        "candidate_indexes",
                        "reason",
                    ],
                    "additionalProperties": False,
                }
            )
        verdict_branches.append(
            {
                "type": "object",
                "properties": {
                    **deepcopy(base_properties),
                    "resolution": {
                        "type": "string",
                        "enum": ["unlocalized"],
                    },
                    "candidate_indexes": {
                        "type": "array",
                        "maxItems": 0,
                        "items": {
                            "type": "integer",
                            "enum": candidate_indexes,
                        },
                    },
                },
                "required": [
                    "issue_index",
                    "resolution",
                    "candidate_indexes",
                    "reason",
                ],
                "additionalProperties": False,
            }
        )

    return {
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "minItems": len(issue_instances),
                "maxItems": len(issue_instances),
                "items": {"anyOf": verdict_branches},
            }
        },
        "required": ["verdicts"],
        "additionalProperties": False,
    }


def _goal_validation_issue_localization_contract_errors(
    payload: Any,
    *,
    issue_instances: List[Dict[str, Any]],
    candidate_destinations: List[Dict[str, Any]],
    schema: Dict[str, Any],
) -> List[str]:
    errors = _json_schema_validation_errors(payload, schema)
    if errors or not isinstance(payload, dict):
        return errors
    verdicts = payload.get("verdicts")
    verdict_items = verdicts if isinstance(verdicts, list) else []
    indexes = [
        verdict.get("issue_index")
        for verdict in verdict_items
        if isinstance(verdict, dict)
    ]
    if sorted(indexes) != list(range(len(issue_instances))):
        errors.append(
            "$.verdicts: requires exactly one verdict per validation issue"
        )

    candidate_by_index = {
        candidate.get("candidate_index"): candidate
        for candidate in candidate_destinations
        if isinstance(candidate, dict)
        and isinstance(candidate.get("candidate_index"), int)
        and not isinstance(candidate.get("candidate_index"), bool)
    }
    for verdict_index, verdict in enumerate(verdict_items):
        if not isinstance(verdict, dict):
            continue
        issue_index = verdict.get("issue_index")
        if (
            isinstance(issue_index, bool)
            or not isinstance(issue_index, int)
            or issue_index < 0
            or issue_index >= len(issue_instances)
        ):
            continue
        expected_task_id = str(
            issue_instances[issue_index].get("task_id") or ""
        ).strip()
        selected = verdict.get("candidate_indexes")
        selected_indexes = selected if isinstance(selected, list) else []
        if len(selected_indexes) != len(set(selected_indexes)):
            errors.append(
                f"$.verdicts[{verdict_index}].candidate_indexes: duplicates are not allowed"
            )
        for candidate_index in selected_indexes:
            candidate = candidate_by_index.get(candidate_index)
            if not isinstance(candidate, dict) or str(
                candidate.get("task_id") or ""
            ).strip() != expected_task_id:
                errors.append(
                    f"$.verdicts[{verdict_index}].candidate_indexes: destination belongs to a different task"
                )
                break
    return errors


def _goal_unresolved_adjudication_schema(item_count: int) -> Dict[str, Any]:
    def verdict_schema(dispositions: List[str], *, repair: bool, value: bool) -> Dict[str, Any]:
        properties = {
            "unresolved_index": {
                "type": "integer", "enum": list(range(max(0, int(item_count)))),
            },
            "disposition": {"type": "string", "enum": dispositions},
            "canonical_path": {"type": "string", "minLength": 1} if repair else {"type": "null"},
            "evidence_value_json": {
                "type": "string", "minLength": 1,
                "description": "Complete evidence-supported value at canonical_path encoded as a JSON literal.",
            } if value else {"type": "null"},
            "reason": {"type": "string", "minLength": 1},
        }
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    return {
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "minItems": max(0, int(item_count)),
                "maxItems": max(0, int(item_count)),
                "items": {
                    # Put disposition-dependent rules in the schema sent to
                    # the model, not just in post-response validation.
                    "anyOf": [
                        verdict_schema(["user_input", "source_retrieval", "nonblocking"],
                                       repair=False, value=False),
                        verdict_schema(["repair_from_evidence"], repair=True, value=True),
                        verdict_schema(["remove_model_authored_field"], repair=True, value=False),
                    ],
                },
            }
        },
        "required": ["verdicts"],
        "additionalProperties": False,
    }


def _goal_adjudication_evidence_value(encoded: Any) -> Any:
    """Decode one unambiguous JSON value without accepting nonfinite numbers."""
    if not isinstance(encoded, str):
        raise ValueError("an encoded JSON value is required")

    def unique_members(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON member")
            result[key] = value
        return result

    value = json.loads(encoded, object_pairs_hook=unique_members)
    # json.loads accepts NaN/Infinity and can overflow large JSON exponents.
    json.dumps(value, allow_nan=False)
    return value


def _goal_unresolved_adjudication_contract_errors(
    payload: Any,
    *,
    item_count: int,
    schema: Dict[str, Any],
) -> List[str]:
    from . import goal_audit
    errors = _json_schema_validation_errors(payload, schema)
    if errors or not isinstance(payload, dict):
        return errors
    verdicts = payload.get("verdicts")
    indexes = [
        verdict.get("unresolved_index")
        for verdict in verdicts
        if isinstance(verdict, dict)
    ] if isinstance(verdicts, list) else []
    expected = list(range(max(0, int(item_count))))
    if sorted(indexes) != expected:
        errors.append("$.verdicts: requires exactly one verdict per unresolved item")
    for index, verdict in enumerate(verdicts if isinstance(verdicts, list) else []):
        if not isinstance(verdict, dict):
            continue
        disposition = str(verdict.get("disposition") or "").strip()
        canonical_path = str(verdict.get("canonical_path") or "").strip()
        if disposition in {"repair_from_evidence", "remove_model_authored_field"}:
            if not goal_audit._json_pointer_tokens(canonical_path):
                errors.append(
                    f"$.verdicts[{index}].canonical_path: repair verdict requires a JSON Pointer"
                )
        elif canonical_path:
            errors.append(
                f"$.verdicts[{index}].canonical_path: must be null unless a repair is required"
            )
        if disposition == "repair_from_evidence":
            try:
                _goal_adjudication_evidence_value(verdict.get("evidence_value_json"))
            except (TypeError, ValueError):
                errors.append(
                    f"$.verdicts[{index}].evidence_value_json: repair verdict requires "
                    "one unambiguous finite JSON value supported by the supplied evidence"
                )
        elif verdict.get("evidence_value_json") is not None:
            errors.append(
                f"$.verdicts[{index}].evidence_value_json: must be null unless "
                "disposition is repair_from_evidence"
            )
    return errors
