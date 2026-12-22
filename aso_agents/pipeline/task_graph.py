"""Assemble the task graph and resolve prerequisites."""

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifact_paths as input_paths, artifacts as file_inventory, design_goals as goal_preparation,
    provided_inputs, state as run_state,
)
from aso_agents.goal_contract import CANONICAL_TASK_TYPES


_DAG_STAGE_ORDER: List[str] = [
    "intake",
    "resolution",
    "preflight",
    "region_assembly",
    "steric_tiling",
    "steric_scoring",
    "splice_eval",
    "routing",
    "gapmer_tiling",
    "gapmer_scoring",
    "report",
]
_RESTART_STAGE_ALIASES: Dict[str, str] = {
    "intake": "intake",
    "resolution": "resolution",
    "preflight": "preflight",
    "region_assembly": "region_assembly",
    "steric_tiling": "steric_tiling",
    "steric_scoring": "steric_scoring",
    "splice_eval": "splice_eval",
    "routing": "routing",
    "gapmer_tiling": "gapmer_tiling",
    "gapmer_scoring": "gapmer_scoring",
    "report": "report",
    "pipeline": "pipeline",
}
_REQUEST_CONTEXT_SCALAR_FIELDS: Tuple[str, ...] = (
    "artifact_operation",
    "num_mismatches",
    "off_target_screening",
    "gene_symbol",
    "gene_id",
    "transcript_id",
    "species",
    "target_context",
    "chemistry",
    "platform",
    "provided_sequence_role",
    "transcript_policy",
    "isoform_scope",
    "isoform_scope_source",
    "candidate_limit",
)
_REQUEST_CONTEXT_COLLECTION_FIELDS: Tuple[str, ...] = (
    "provided_asos",
    "provided_aso_files",
    "artifact_refs",
    "evaluation_targets",
    "species_targets",
    "web_retrieval",
    "transcript_lock",
    "splice_isoform_objectives",
    "source_sets",
    "aso_sets",
    "comparison_sets",
    "comparison_contract",
)
_SUPPORTED_V3_TASK_TYPES: Set[str] = set(CANONICAL_TASK_TYPES)
_UNSPECIFIED_TASK_TYPE = "unspecified_task"
_DESIGN_TASK_INHERITED_CONTEXT_FIELDS: Tuple[str, ...] = (
    "num_mismatches",
    "gene_symbol",
    "gene_id",
    "species",
    "target_context",
    "chemistry",
    "platform",
    "candidate_limit",
    "transcript_policy",
    "isoform_scope",
    "isoform_scope_source",
    "transcript_lock",
)


def _normalize_task_type_value(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return text or _UNSPECIFIED_TASK_TYPE


def _unique_task_id(base_task_id: Any, seen_ids: Set[str], fallback: str) -> str:
    base = str(base_task_id or "").strip() or fallback
    if base not in seen_ids:
        return base
    suffix = 2
    while True:
        candidate = f"{base}_{suffix:02d}"
        if candidate not in seen_ids:
            return candidate
        suffix += 1


def _context_value_present(value: Any) -> bool:
    return value not in (None, "", [], {})


def _structured_goal_default_context(structured_goal: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    context: Dict[str, Any] = {}
    for field in (
        "num_mismatches",
        "gene_symbol",
        "gene_id",
        "species",
        "target_context",
        "transcript_policy",
        "isoform_scope",
        "isoform_scope_source",
        "candidate_limit",
    ):
        value = goal.get(field)
        if _context_value_present(value):
            context[field] = deepcopy(value)
    transcript_lock = goal.get("transcript_lock") if isinstance(goal.get("transcript_lock"), dict) else {}
    transcript_id = str(transcript_lock.get("value") or "").strip()
    if transcript_id:
        context["transcript_id"] = transcript_id
    chemistry = goal.get("chemistry")
    if not _context_value_present(chemistry):
        constraints = goal.get("constraints") if isinstance(goal.get("constraints"), dict) else {}
        chemistry = constraints.get("chemistry")
    if _context_value_present(chemistry):
        context["chemistry"] = deepcopy(chemistry)
    for field in ("transcript_lock",):
        value = goal.get(field)
        if _context_value_present(value):
            context[field] = deepcopy(value)
    return context


def _extract_request_context_fields(source: Any) -> Dict[str, Any]:
    if not isinstance(source, dict):
        return {}
    context: Dict[str, Any] = {}
    for field in _REQUEST_CONTEXT_SCALAR_FIELDS + _REQUEST_CONTEXT_COLLECTION_FIELDS:
        value = source.get(field)
        if _context_value_present(value):
            context[field] = deepcopy(value)
    return context


def _normalize_default_request_context(
    raw_envelope: Optional[Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    envelope = raw_envelope if isinstance(raw_envelope, dict) else {}
    default_context: Dict[str, Any] = {}
    default_context.update(_structured_goal_default_context(structured_goal))
    default_context.update(_extract_request_context_fields(envelope.get("default_context")))
    default_context.update(_extract_request_context_fields(envelope.get("shared_inputs")))
    default_context.update(_extract_request_context_fields(envelope))
    return default_context


def _normalize_task_context(
    raw_task: Dict[str, Any],
    *,
    task_type: str,
    default_context: Dict[str, Any],
    structured_goal: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    context: Dict[str, Any] = deepcopy(default_context) if isinstance(default_context, dict) else {}
    if task_type == "design_new_asos":
        context.update(_structured_goal_default_context(structured_goal))
    context.update(_extract_request_context_fields(raw_task))
    context.update(_extract_request_context_fields(raw_task.get("context")))
    task_structured_goal = (
        raw_task.get("structured_goal")
        if isinstance(raw_task.get("structured_goal"), dict)
        else raw_task.get("context", {}).get("structured_goal")
        if isinstance(raw_task.get("context"), dict) and isinstance(raw_task.get("context", {}).get("structured_goal"), dict)
        else structured_goal
        if task_type == "design_new_asos" and isinstance(structured_goal, dict) and structured_goal
        else None
    )
    if isinstance(task_structured_goal, dict) and task_structured_goal:
        context["structured_goal"] = deepcopy(task_structured_goal)
    return context


def _task_context_label(context: Dict[str, Any]) -> str:
    if not isinstance(context, dict):
        return ""
    gene = str(context.get("gene_symbol") or context.get("gene_id") or "").strip()
    species = str(context.get("species") or "").strip()
    if gene and species:
        return f"{gene} ({species})"
    return gene or species


def _task_depends_on(raw_task: Dict[str, Any]) -> List[str]:
    depends = raw_task.get("depends_on")
    if isinstance(depends, str):
        depends = [depends]
    if not isinstance(depends, list):
        return []
    normalized: List[str] = []
    seen: Set[str] = set()
    for item in depends:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


def _normalize_restart_stage(stage: str) -> str:
    key = str(stage or "").strip().lower()
    return _RESTART_STAGE_ALIASES.get(key, "")


def _normalize_request_mode(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return text if text in {"single_task", "composite"} else "single_task"


def _normalize_response_mode(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return text if text in {"report", "answer", "analysis", "composite"} else "report"


def _normalize_text_list(value: Any) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    normalized: List[str] = []
    seen: Set[str] = set()
    for item in value:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


def _default_request_id(request_text: str, run_dir: str = "") -> str:
    run_dir_name = Path(run_dir).name.strip() if run_dir else ""
    if run_dir_name:
        return run_dir_name
    seed = request_text.strip() or "request"
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]
    return f"request_{digest}"


def _default_request_summary(request_text: str, structured_goal: Optional[Dict[str, Any]]) -> str:
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    gene = str(goal.get("gene_symbol") or goal.get("gene_id") or "").strip()
    species = str(goal.get("species") or "").strip()
    intent = str(goal.get("intent") or "").strip().replace("_", " ")
    if gene and intent:
        summary = f"Design {intent} ASOs for {gene}"
        if species:
            summary += f" ({species})"
        return summary
    if gene:
        return f"Design ASOs for {gene}"
    compact = " ".join(str(request_text or "").strip().split())
    return compact[:180] if len(compact) > 180 else compact


def _clean_request_artifact_path_token(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = text.strip("\"'`")
    text = text.rstrip(".,;:)]}\"'")
    return text.strip()


def _request_text_cache_key(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _artifact_refs_available(refs: Any) -> bool:
    raw_refs = refs if isinstance(refs, list) else [refs] if isinstance(refs, dict) else []
    if not raw_refs:
        return False
    paths = file_inventory._resolve_artifact_ref_paths({"artifact_refs": raw_refs})
    if not paths:
        return False
    availability = file_inventory._artifact_ref_availability(paths)
    return bool(availability.get("usable"))


def _request_text_is_analysis_only_artifact_request(request_text: str) -> bool:
    text = str(request_text or "")
    lowered = text.lower()
    if not lowered.strip():
        return False

    analysis_action = bool(
        re.search(
            r"\b(?:analy[sz]e|evaluate|inspect|review|read|look\s+at|summari[sz]e|rank|score|choose|select|return)\b",
            lowered,
        )
    )
    existing_artifact_signal = bool(
        re.search(
            r"\b(?:existing|previous|prior|generated|artifact|artifacts|output|outputs|run|report|result|results|xlsx|csv|json|top\s*\d+)\b",
            lowered,
        )
    )
    explicit_no_design = bool(
        re.search(
            r"\b(?:do\s+not|don't|dont|without|no)\s+(?:new\s+)?(?:design|redesign|re[-\s]?design|tile|tiling|rerun|re[-\s]?run)\b",
            lowered,
        )
        or re.search(r"\bno\s+(?:new\s+)?(?:design|redesign|tiling)\b", lowered)
    )
    has_ref = bool(input_paths._request_text_artifact_ref_candidates(text))

    if explicit_no_design and (analysis_action or existing_artifact_signal or has_ref):
        return True
    # A request for new designs naturally mentions files, results and candidate
    # ranking. Their presence (or absence of one narrowly phrased design verb)
    # is not evidence that design is forbidden. Leave intent classification to
    # the semantic intake unless the user explicitly prohibits new design.
    return False


def _deterministic_artifact_analysis_envelope(
    *,
    request_text: str,
    request_id: str,
    raw_envelope: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not _request_text_is_analysis_only_artifact_request(request_text):
        return None

    raw = raw_envelope if isinstance(raw_envelope, dict) else {}
    raw_default_context = raw.get("default_context") if isinstance(raw.get("default_context"), dict) else {}
    raw_tasks = raw.get("tasks") if isinstance(raw.get("tasks"), list) else []
    # This legacy repair may replace an incorrectly proposed design-only
    # graph. A no-design constraint does not authorize replacing a reviewed
    # analysis graph or discarding its computations, dependencies and exports.
    # With no complete proposal, leave classification to semantic intake.
    if not raw_tasks or any(
        not isinstance(task, dict) or task.get("task_type") != "design_new_asos"
        for task in raw_tasks
    ):
        return None
    artifact_refs = _merge_artifact_refs(
        raw.get("artifact_refs"),
        raw_default_context.get("artifact_refs"),
        *[
            (task.get("context") or {}).get("artifact_refs")
            for task in raw_tasks
            if isinstance(task, dict) and isinstance(task.get("context"), dict)
        ],
        input_paths._request_text_artifact_ref_candidates(request_text),
    )
    if _request_has_existing_aso_eval_intent(raw, request_text, artifact_refs):
        return None
    if not _artifact_refs_available(artifact_refs):
        return None

    summary = str(raw.get("request_summary") or "").strip() or _default_request_summary(request_text, {})
    context: Dict[str, Any] = {
        "artifact_refs": deepcopy(artifact_refs),
        "analysis_objective": "Analyze existing artifacts without generating or re-tiling ASO candidates.",
    }
    for field in ("gene_symbol", "gene_id", "species", "target_context", "evaluation_targets"):
        value = raw.get(field)
        if value in (None, "", [], {}):
            value = raw_default_context.get(field)
        if value not in (None, "", [], {}):
            context[field] = deepcopy(value)

    return {
        "schema_version": str(raw.get("schema_version") or "v3").strip() or "v3",
        "request_id": str(request_id or "").strip() or _default_request_id(request_text),
        "request_text": request_text,
        "request_mode": "single_task",
        "request_summary": summary,
        "request_classifications": ["analyze_artifact", "artifact_analysis"],
        "workflow_name": "analyze_artifact",
        "workflow_stage_order": ["intake", "pipeline", "report"],
        "default_context": {"artifact_refs": deepcopy(artifact_refs)},
        "artifact_refs": deepcopy(artifact_refs),
        "tasks": [
            {
                "task_id": "analyze_existing_artifacts",
                "task_type": "analyze_artifact",
                "label": "Analyze existing ASO output artifacts",
                "native": True,
                "can_run_in_parallel": False,
                "context": context,
                "inputs": ["artifact_refs"],
                "outputs": ["artifact_analysis", "top_ranked_asos", "report_md", "response_json"],
            }
        ],
        "task_dependencies": [],
        "final_outputs": [
            {"kind": "artifact_analysis", "task_id": "analyze_existing_artifacts"},
            {"kind": "top_ranked_asos", "task_id": "analyze_existing_artifacts"},
            {"kind": "report_markdown", "task_id": "analyze_existing_artifacts"},
        ],
        "response_mode": "analysis",
        "requires_execution": True,
        "assumptions": [
            "The referenced run or artifact path is treated as an input artifact; no new ASO design or tiling should be performed.",
        ],
    }


def _request_has_existing_aso_eval_intent(raw_envelope: Dict[str, Any], request_text: str, artifact_refs: Any) -> bool:
    raw = raw_envelope if isinstance(raw_envelope, dict) else {}
    for task in raw.get("tasks") if isinstance(raw.get("tasks"), list) else []:
        if isinstance(task, dict) and _normalize_task_type_value(task.get("task_type")) == "evaluate_existing_aso_set":
            return True

    if provided_inputs._collect_provided_aso_file_specs(raw) or provided_inputs._normalize_provided_asos(raw):
        return True

    ref_items = artifact_refs if isinstance(artifact_refs, list) else [artifact_refs] if isinstance(artifact_refs, dict) else []
    has_aso_table_ref = any(
        provided_inputs._looks_like_aso_table_file_ref(provided_inputs._provided_aso_file_path_from_spec(ref))
        for ref in ref_items
        if ref not in (None, "", [], {})
    )
    if not has_aso_table_ref:
        return False

    lowered = str(request_text or "").lower()
    has_eval_action = bool(re.search(r"\b(?:evaluate|score|rank|prioriti[sz]e|compare|assess|review)\b", lowered))
    has_aso_subject = bool(re.search(r"\b(?:asos?|oligos?|oligonucleotides?|gapmers?|ssos?)\b", lowered))
    return has_eval_action and has_aso_subject


def _request_task_type_set(tasks: Any) -> Set[str]:
    task_items = tasks if isinstance(tasks, list) else []
    normalized: Set[str] = set()
    for task in task_items:
        if not isinstance(task, dict):
            continue
        task_type = _normalize_task_type_value(task.get("task_type") or task.get("type"))
        if task_type:
            normalized.add(task_type)
    return normalized


def _workflow_stage_order_for_name(workflow_name: Any) -> List[str]:
    normalized = str(workflow_name or "").strip().lower()
    if normalized in {"", "design_new_asos"}:
        return list(_DAG_STAGE_ORDER)
    if normalized in {
        "answer_question",
        "analyze_artifact",
        "evaluate_existing_aso_set",
        "compare_aso_sets",
        "trace_filter_decisions",
        "build_composite_report",
        "composite_workflow",
        "sandbox_analysis",
    }:
        return ["intake", "pipeline", "report"]
    return list(_DAG_STAGE_ORDER)


def _normalize_workflow_stage_order(value: Any, workflow_name: Any) -> List[str]:
    items = value if isinstance(value, list) else []
    normalized: List[str] = []
    seen: Set[str] = set()
    for item in items:
        stage = _normalize_restart_stage(item)
        if not stage or stage in seen:
            continue
        seen.add(stage)
        normalized.append(stage)
    return normalized or _workflow_stage_order_for_name(workflow_name)


def _normalize_request_classifications(
    raw_value: Any,
    structured_goal: Optional[Dict[str, Any]],
    tasks: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    labels = _normalize_text_list(raw_value)
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    intent = str(goal.get("intent") or "").strip().lower()
    task_types = _request_task_type_set(tasks)
    normalized: List[str] = []
    seen: Set[str] = set()
    seed_items: List[str] = []
    seed_items.extend(labels)
    seed_items.extend(sorted(task_types))
    if intent:
        seed_items.append(intent)
    if not task_types and goal:
        seed_items.append("design_new_asos")
    for item in seed_items:
        text = str(item or "").strip().lower().replace(" ", "_")
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    if normalized:
        return normalized
    return ["design_new_asos"] if goal else []


def _default_design_task(structured_goal: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    gene = str(goal.get("gene_symbol") or goal.get("gene_id") or "target").strip()
    return {
        "task_id": "task_design_new_asos",
        "task_type": "design_new_asos",
        "label": f"Design new ASOs for {gene}",
        "native": True,
        "can_run_in_parallel": False,
        "context": _structured_goal_default_context(goal),
        "inputs": ["structured_goal"],
        "outputs": [
            "goal_intake_json",
            "structured_goal_json",
            "request_envelope_json",
            "report_md",
            "report_html",
        ],
    }


def _default_build_composite_report_task(existing_task_ids: Set[str], upstream_task_ids: List[str]) -> Dict[str, Any]:
    base_task_id = "task_build_composite_report"
    task_id = base_task_id
    suffix = 2
    while task_id in existing_task_ids:
        task_id = f"{base_task_id}_{suffix}"
        suffix += 1
    return {
        "task_id": task_id,
        "task_type": "build_composite_report",
        "label": "Synthesize request-level response",
        "native": True,
        "can_run_in_parallel": False,
        "depends_on": list(upstream_task_ids),
        "context": {},
        "inputs": ["task_outputs"],
        "outputs": ["report_md", "report_html", "response_json"],
    }


def _task_context_has_design_signal(context: Dict[str, Any]) -> bool:
    if not isinstance(context, dict):
        return False
    structured_goal = context.get("structured_goal")
    if isinstance(structured_goal, dict) and structured_goal:
        return True
    for field in ("gene_symbol", "gene_id", "transcript_id", "species", "target_context", "chemistry", "platform"):
        value = context.get(field)
        if isinstance(value, str) and value.strip():
            return True
    for field in ("species_targets", "evaluation_targets"):
        value = context.get(field)
        if value not in (None, "", [], {}):
            return True
    return False


def _dependency_would_create_cycle(
    adjacency: Dict[str, Set[str]],
    *,
    upstream: str,
    downstream: str,
) -> bool:
    if upstream == downstream:
        return True
    stack = [downstream]
    seen: Set[str] = set()
    while stack:
        node = stack.pop()
        if node == upstream:
            return True
        if node in seen:
            continue
        seen.add(node)
        stack.extend(adjacency.get(node, set()) - seen)
    return False


def _prune_dependency_cycles(
    dependencies: List[Dict[str, str]],
    task_order: List[str],
) -> List[Dict[str, str]]:
    order_index = {task_id: idx for idx, task_id in enumerate(task_order)}
    valid_task_ids = set(order_index)
    candidates: List[Tuple[bool, int, int, str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    for idx, item in enumerate(dependencies):
        if not isinstance(item, dict):
            continue
        upstream = str(item.get("upstream_task_id") or "").strip()
        downstream = str(item.get("downstream_task_id") or "").strip()
        if (
            not upstream
            or not downstream
            or upstream not in valid_task_ids
            or downstream not in valid_task_ids
            or upstream == downstream
        ):
            continue
        key = (upstream, downstream)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            (
                order_index.get(upstream, len(order_index)) > order_index.get(downstream, len(order_index)),
                order_index.get(downstream, len(order_index)),
                idx,
                upstream,
                downstream,
            )
        )

    adjacency: Dict[str, Set[str]] = {}
    accepted: List[Dict[str, str]] = []
    for _is_backward, _downstream_order, _idx, upstream, downstream in sorted(candidates):
        if _dependency_would_create_cycle(adjacency, upstream=upstream, downstream=downstream):
            continue
        adjacency.setdefault(upstream, set()).add(downstream)
        accepted.append({"upstream_task_id": upstream, "downstream_task_id": downstream})
    return accepted


def _prune_task_dependencies_for_dag(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = [deepcopy(task) for task in tasks if isinstance(task, dict)]
    task_order = [
        str(task.get("task_id") or "").strip()
        for task in normalized
        if str(task.get("task_id") or "").strip()
    ]
    dependencies: List[Dict[str, str]] = []
    for task in normalized:
        downstream = str(task.get("task_id") or "").strip()
        if not downstream:
            continue
        for upstream in _task_depends_on(task):
            dependencies.append({"upstream_task_id": upstream, "downstream_task_id": downstream})
    accepted = _prune_dependency_cycles(dependencies, task_order)
    by_downstream: Dict[str, List[str]] = {}
    for item in accepted:
        by_downstream.setdefault(item["downstream_task_id"], []).append(item["upstream_task_id"])
    for task in normalized:
        task_id = str(task.get("task_id") or "").strip()
        task["depends_on"] = by_downstream.get(task_id, [])
    return normalized


def _apply_default_task_dependencies(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = [deepcopy(task) for task in tasks if isinstance(task, dict)]
    prior_task_ids: List[str] = []
    prior_task_pairs: List[Tuple[str, str]] = []
    for task in normalized:
        task_id = str(task.get("task_id") or "").strip()
        task_type = _normalize_task_type_value(task.get("task_type"))
        context = task.get("context") if isinstance(task.get("context"), dict) else {}
        explicit_deps = _task_depends_on(task)
        artifact_refs = context.get("artifact_refs")
        has_artifact_refs = artifact_refs not in (None, "", [], {})
        if not explicit_deps:
            inferred: List[str] = []
            if task_type == "build_composite_report":
                inferred = [item for item in prior_task_ids if item and item != task_id]
            elif task_type in {"compare_aso_sets", "trace_filter_decisions"} and not has_artifact_refs:
                inferred = [
                    upstream_id
                    for upstream_id, upstream_type in prior_task_pairs
                    if upstream_type in {"design_new_asos", "evaluate_existing_aso_set", "analyze_artifact", "compare_aso_sets"}
                ]
            elif task_type == "evaluate_existing_aso_set" and not has_artifact_refs and not _task_context_has_design_signal(context):
                inferred = [
                    upstream_id
                    for upstream_id, upstream_type in prior_task_pairs
                    if upstream_type in {"design_new_asos", "analyze_artifact"}
                ]
            task["depends_on"] = list(dict.fromkeys(item for item in inferred if item and item != task_id))
        else:
            task["depends_on"] = explicit_deps
        if task_id:
            prior_task_ids.append(task_id)
            prior_task_pairs.append((task_id, task_type))
    if len(normalized) > 1:
        existing_ids = {
            str(task.get("task_id") or "").strip()
            for task in normalized
            if str(task.get("task_id") or "").strip()
        }
        composite_tasks = [
            task for task in normalized if _normalize_task_type_value(task.get("task_type")) == "build_composite_report"
        ]
        if composite_tasks:
            upstream_ids = [
                str(task.get("task_id") or "").strip()
                for task in normalized
                if str(task.get("task_id") or "").strip()
                and _normalize_task_type_value(task.get("task_type")) != "build_composite_report"
            ]
            for task in composite_tasks:
                if not _task_depends_on(task):
                    task["depends_on"] = list(upstream_ids)
        else:
            upstream_ids = [
                str(task.get("task_id") or "").strip()
                for task in normalized
                if str(task.get("task_id") or "").strip()
            ]
            normalized.append(_default_build_composite_report_task(existing_ids, upstream_ids))
    return _prune_task_dependencies_for_dag(normalized)


def _design_task_splice_merge_key(task: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
    from . import contracts as request_contracts
    if _normalize_task_type_value(task.get("task_type")) != "design_new_asos":
        return None
    context = task.get("context") if isinstance(task.get("context"), dict) else {}
    goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    gene = str(
        context.get("gene_symbol")
        or goal.get("gene_symbol")
        or context.get("gene_id")
        or goal.get("gene_id")
        or ""
    ).strip()
    if not gene:
        return None
    species_values = request_contracts._request_contract_species_list(context.get("species"), goal.get("species"))
    species = ",".join(species_values)
    target_context = str(context.get("target_context") or goal.get("target_context") or "").strip().lower()
    objectives = goal.get("splice_isoform_objectives")
    programs = goal.get("design_programs")
    has_splice_signal = bool(isinstance(objectives, list) and objectives) or any(
        isinstance(program, dict)
        and str(program.get("intent") or "").strip().lower()
        == "splice_modulation"
        for program in (programs if isinstance(programs, list) else [])
    )
    if not has_splice_signal:
        return None
    return (gene.lower(), species.lower(), target_context)


def _design_task_isoform_objectives_for_merge(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    context = task.get("context") if isinstance(task.get("context"), dict) else {}
    goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    preseed = goal_preparation._prepare_design_objective_preseed(goal, context)
    objectives = preseed.get("splice_isoform_objectives") if isinstance(preseed, dict) else []
    normalized = goal_preparation._normalized_design_objective_preseed(objectives).get("splice_isoform_objectives")
    return [deepcopy(item) for item in normalized if isinstance(item, dict)] if isinstance(normalized, list) else []


def _design_tasks_have_distinct_canonical_branches(
    indices: List[int],
    tasks: List[Dict[str, Any]],
) -> bool:
    programs: Set[str] = set()
    targets: Set[str] = set()
    for idx in indices:
        task = tasks[idx]
        context = task.get("context") if isinstance(task.get("context"), dict) else {}
        goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
        for program in goal.get("design_programs") if isinstance(goal.get("design_programs"), list) else []:
            if isinstance(program, dict):
                programs.add(
                    json.dumps(program, ensure_ascii=False, sort_keys=True, default=str)
                )
        raw_targets = goal.get("evaluation_targets")
        if not isinstance(raw_targets, list):
            raw_targets = context.get("evaluation_targets")
        for target in raw_targets if isinstance(raw_targets, list) else []:
            if isinstance(target, dict):
                targets.add(
                    json.dumps(target, ensure_ascii=False, sort_keys=True, default=str)
                )
    return len(indices) >= 2 and (len(programs) >= 2 or len(targets) >= 2)


def _merge_artifact_refs(*sources: Any) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    index_by_identity: Dict[str, int] = {}
    for source in sources:
        items = source if isinstance(source, list) else [source] if isinstance(source, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            path = str(item.get("path") or "").strip()
            identity = (
                f"path:{path}"
                if path
                else "value:"
                + json.dumps(
                    item,
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
            )
            existing_index = index_by_identity.get(identity)
            if existing_index is not None:
                existing = merged[existing_index]
                for field, value in item.items():
                    if field not in existing or existing.get(field) in (None, "", [], {}):
                        existing[field] = deepcopy(value)
                continue
            index_by_identity[identity] = len(merged)
            merged.append(deepcopy(item))
    return merged


def _combined_isoform_design_program(gene: str, target_context: str) -> Dict[str, Any]:
    gene_label = str(gene or "target").strip() or "target"
    safe_gene = "".join(
        character.lower() if character.isalnum() else "_"
        for character in gene_label
    ).strip("_") or "target"
    program: Dict[str, Any] = {
        "program_id": f"steric_{safe_gene}_isoform_switch",
        "label": f"{gene_label} isoform-switching steric design",
        "modality": "steric",
        "intent": "splice_modulation",
        "objective": "Design steric ASOs against splice-site or nearby splice-regulatory regions that best satisfy the combined isoform abundance objectives.",
        "targeting_policy": "default_exploratory",
        "run_splice_eval": True,
        "run_splice_router": True,
        "selection_source": "same_gene_isoform_task_merge",
    }
    if target_context:
        program["target_context"] = target_context
    return program


def _merge_same_gene_splice_design_tasks(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(tasks, list) or len(tasks) < 2:
        return tasks

    groups: Dict[Tuple[str, str, str, str], List[int]] = {}
    for idx, task in enumerate(tasks):
        if not isinstance(task, dict):
            continue
        key = _design_task_splice_merge_key(task)
        if key is not None:
            context = task.get("context") if isinstance(task.get("context"), dict) else {}
            goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
            shared = {**context, **goal}
            # A whole-task count cannot become a count shared by multiple tasks.
            # Preserve the original nodes rather than guess how to redistribute it.
            if shared.get("candidate_limit") is not None or shared.get("candidate_minimum") not in (None, 0):
                continue
            # Only these fields have explicit merge semantics below. Every other
            # setting (chemistry, filters, references, regions, etc.) must agree.
            combined_fields = {
                "structured_goal", "gene_symbol", "gene_id", "species", "target_context",
                "transcript_id", "transcript_lock", "intent", "design_programs",
                "splice_isoform_objectives", "evaluation_targets", "artifact_refs",
            }
            scope = {field: value for field, value in shared.items()
                     if field not in combined_fields and value not in (None, "", [], {})}
            scope_key = json.dumps(scope, ensure_ascii=False, sort_keys=True, default=str)
            groups.setdefault((*key, scope_key), []).append(idx)

    merge_groups: List[List[int]] = []
    for indices in groups.values():
        if len(indices) < 2:
            continue
        objective_count = 0
        for idx in indices:
            objective_count += len(_design_task_isoform_objectives_for_merge(tasks[idx]))
        if objective_count >= 2 or _design_tasks_have_distinct_canonical_branches(indices, tasks):
            merge_groups.append(indices)
    if not merge_groups:
        return tasks

    index_to_primary: Dict[int, int] = {}
    for indices in merge_groups:
        primary = indices[0]
        for idx in indices:
            index_to_primary[idx] = primary

    merged_tasks_by_primary: Dict[int, Dict[str, Any]] = {}
    removed_id_to_primary_id: Dict[str, str] = {}
    for indices in merge_groups:
        group_tasks = [tasks[idx] for idx in indices]
        primary_task = deepcopy(group_tasks[0])
        primary_id = str(primary_task.get("task_id") or "").strip()
        primary_context = primary_task.get("context") if isinstance(primary_task.get("context"), dict) else {}
        primary_goal = (
            primary_context.get("structured_goal")
            if isinstance(primary_context.get("structured_goal"), dict)
            else {}
        )

        merged_context: Dict[str, Any] = deepcopy(primary_context)
        merged_goal: Dict[str, Any] = deepcopy(primary_goal)
        merged_objectives: List[Dict[str, Any]] = []
        seen_objectives: Set[str] = set()
        merged_artifacts: List[Dict[str, Any]] = []
        merged_scoped_programs: List[Dict[str, Any]] = []
        seen_scoped_programs: Set[str] = set()
        merged_evaluation_targets: List[Dict[str, Any]] = []
        seen_evaluation_targets: Set[str] = set()
        depends_on: List[str] = []
        source_task_ids: List[str] = []

        for task in group_tasks:
            task_id = str(task.get("task_id") or "").strip()
            if task_id:
                source_task_ids.append(task_id)
                removed_id_to_primary_id[task_id] = primary_id
            context = task.get("context") if isinstance(task.get("context"), dict) else {}
            goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
            for field in ("gene_symbol", "gene_id", "species", "target_context", "chemistry", "platform"):
                value = context.get(field) if context.get(field) not in (None, "", [], {}) else goal.get(field)
                if value not in (None, "", [], {}) and merged_context.get(field) in (None, "", [], {}):
                    merged_context[field] = deepcopy(value)
                if value not in (None, "", [], {}) and merged_goal.get(field) in (None, "", [], {}):
                    merged_goal[field] = deepcopy(value)
            if isinstance(goal.get("off_target_expression"), dict):
                expression = merged_goal.get("off_target_expression")
                if not isinstance(expression, dict):
                    expression = {}
                expression.update(deepcopy(goal["off_target_expression"]))
                merged_goal["off_target_expression"] = expression
            for program in goal.get("design_programs") if isinstance(goal.get("design_programs"), list) else []:
                if not isinstance(program, dict):
                    continue
                key = json.dumps(program, ensure_ascii=False, sort_keys=True, default=str)
                if key in seen_scoped_programs:
                    continue
                seen_scoped_programs.add(key)
                merged_scoped_programs.append(deepcopy(program))
            raw_targets = goal.get("evaluation_targets")
            if not isinstance(raw_targets, list):
                raw_targets = context.get("evaluation_targets")
            for target in raw_targets if isinstance(raw_targets, list) else []:
                if not isinstance(target, dict):
                    continue
                key = json.dumps(
                    target,
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
                if key in seen_evaluation_targets:
                    continue
                seen_evaluation_targets.add(key)
                merged_evaluation_targets.append(deepcopy(target))
            merged_artifacts = _merge_artifact_refs(merged_artifacts, context.get("artifact_refs"), goal.get("artifact_refs"))
            for dep in _task_depends_on(task):
                if dep and dep not in source_task_ids and dep not in depends_on:
                    depends_on.append(dep)
            for objective in _design_task_isoform_objectives_for_merge(task):
                key = goal_preparation._isoform_objective_key(objective) or json.dumps(objective, ensure_ascii=False, sort_keys=True, default=str)
                if key in seen_objectives:
                    continue
                seen_objectives.add(key)
                merged_objectives.append(objective)

        if len(merged_objectives) < 2 and not _design_tasks_have_distinct_canonical_branches(indices, tasks):
            continue

        merged_context.pop("transcript_id", None)
        merged_context.pop("transcript_lock", None)
        merged_goal.pop("transcript_id", None)
        merged_goal.pop("transcript_lock", None)
        merged_goal["intent"] = "splice_modulation"
        merged_goal["splice_isoform_objectives"] = merged_objectives
        if merged_artifacts:
            merged_context["artifact_refs"] = deepcopy(merged_artifacts)
            merged_goal["artifact_refs"] = deepcopy(merged_artifacts)
        gene_label = str(merged_goal.get("gene_symbol") or merged_context.get("gene_symbol") or merged_goal.get("gene_id") or "target").strip()
        target_context = str(merged_goal.get("target_context") or merged_context.get("target_context") or "").strip()
        merged_goal["design_programs"] = (
            merged_scoped_programs
            if merged_scoped_programs
            else [_combined_isoform_design_program(gene_label, target_context)]
        )
        if merged_evaluation_targets:
            merged_goal["evaluation_targets"] = deepcopy(
                merged_evaluation_targets
            )
            merged_context["evaluation_targets"] = deepcopy(
                merged_evaluation_targets
            )
        if target_context:
            expression = merged_goal.get("off_target_expression")
            if not isinstance(expression, dict):
                expression = {}
            expression.setdefault("target_context", target_context)
            merged_goal["off_target_expression"] = expression
        merged_context["structured_goal"] = merged_goal

        primary_task["context"] = merged_context
        primary_task["depends_on"] = [dep for dep in dict.fromkeys(depends_on) if dep not in source_task_ids and dep != primary_id]
        primary_task["can_run_in_parallel"] = False
        primary_task["merged_from_task_ids"] = list(source_task_ids)
        primary_task["label"] = f"Design {gene_label} isoform-switching ASOs"
        primary_task["outputs"] = ["aso_candidates_isoform_switch", "route_rankings", "design_report"]
        merged_tasks_by_primary[indices[0]] = primary_task

    merged_tasks: List[Dict[str, Any]] = []
    skipped_indices: Set[int] = set()
    for indices in merge_groups:
        skipped_indices.update(indices[1:])
    for idx, task in enumerate(tasks):
        if idx in skipped_indices:
            continue
        task_copy = deepcopy(merged_tasks_by_primary.get(idx) or task)
        remapped_deps: List[str] = []
        task_id = str(task_copy.get("task_id") or "").strip()
        for dep in _task_depends_on(task_copy):
            mapped = removed_id_to_primary_id.get(dep, dep)
            if mapped and mapped != task_id and mapped not in remapped_deps:
                remapped_deps.append(mapped)
        task_copy["depends_on"] = remapped_deps
        merged_tasks.append(task_copy)
    design_tasks = [
        task
        for task in merged_tasks
        if isinstance(task, dict) and _normalize_task_type_value(task.get("task_type")) == "design_new_asos"
    ]
    non_report_tasks = [
        task
        for task in merged_tasks
        if isinstance(task, dict)
        and _normalize_task_type_value(task.get("task_type")) not in {"design_new_asos", "build_composite_report"}
    ]
    if len(design_tasks) == 1 and not non_report_tasks and design_tasks[0].get("merged_from_task_ids"):
        return [design_tasks[0]]
    return merged_tasks


def _task_type_for_id(state: Dict[str, Any], task_id: str) -> str:
    task_graph = state.get("task_graph") if isinstance(state.get("task_graph"), dict) else {}
    tasks = task_graph.get("tasks") if isinstance(task_graph.get("tasks"), list) else []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        if str(task.get("task_id") or "").strip() == str(task_id or "").strip():
            return _normalize_task_type_value(task.get("task_type"))
    return ""


def _current_task_type(state: Dict[str, Any]) -> str:
    return _task_type_for_id(state, str(state.get("current_task_id") or "").strip())


def _task_is_logically_complete(state: Dict[str, Any], task_type: str) -> bool:
    normalized = _normalize_task_type_value(task_type)
    status = str(state.get("status") or "").strip().lower()
    if normalized == "design_new_asos":
        return status in {"design_task_ready", "report_ready", "completed"}
    if normalized == "evaluate_existing_aso_set":
        return status in {"provided_aso_eval_ready", "report_ready", "completed"}
    if normalized == "answer_question":
        return status in {"question_answer_ready", "report_ready", "completed"}
    if normalized == "analyze_artifact":
        return status in {"artifact_analysis_ready", "report_ready", "completed"}
    if normalized == "compare_aso_sets":
        return status in {"comparison_ready", "report_ready", "completed"}
    if normalized == "trace_filter_decisions":
        return status in {"filter_trace_ready", "report_ready", "completed"}
    if normalized == "build_composite_report":
        return status in {"partial_report_ready", "report_ready", "completed"}
    if normalized == "sandbox_analysis":
        return status in {"sandbox_analysis_ready", "report_ready", "completed"}
    return status == "completed"


def _task_completed_by_type(state: Dict[str, Any], task_type: str) -> bool:
    from . import tasks as task_results
    normalized = _normalize_task_type_value(task_type)
    if not normalized:
        return False
    task_statuses = state.get("task_statuses") if isinstance(state.get("task_statuses"), dict) else {}
    for task in task_results._task_graph_tasks(state):
        if not isinstance(task, dict):
            continue
        if _normalize_task_type_value(task.get("task_type")) != normalized:
            continue
        task_id = str(task.get("task_id") or "").strip()
        entry = task_statuses.get(task_id) if isinstance(task_statuses.get(task_id), dict) else {}
        entry_status = str(entry.get("status") or "").strip().lower()
        if entry_status == "completed":
            return True
        if task_id and task_id == str(state.get("current_task_id") or "").strip() and _task_is_logically_complete(state, normalized):
            return True
    return False


def _activate_task_by_type(state: Dict[str, Any], task_type: str) -> Dict[str, Any]:
    normalized = _normalize_task_type_value(task_type)
    task_graph = state.get("task_graph") if isinstance(state.get("task_graph"), dict) else {}
    tasks = task_graph.get("tasks") if isinstance(task_graph.get("tasks"), list) else []
    task_statuses = state.get("task_statuses")
    if not isinstance(task_statuses, dict):
        task_statuses = {}
        state["task_statuses"] = task_statuses
    current_task_id = str(state.get("current_task_id") or "").strip()
    current_type = _task_type_for_id(state, current_task_id)
    if current_task_id and current_type and _task_is_logically_complete(state, current_type):
        current_entry = task_statuses.get(current_task_id)
        if isinstance(current_entry, dict):
            current_entry["status"] = "completed"
            current_entry["updated_at"] = run_state._timestamp()
    for task in tasks:
        if not isinstance(task, dict):
            continue
        if _normalize_task_type_value(task.get("task_type")) != normalized:
            continue
        task_id = str(task.get("task_id") or "").strip()
        if not task_id:
            continue
        entry = task_statuses.get(task_id)
        entry_status = (
            str(entry.get("status") or "").strip().lower()
            if isinstance(entry, dict)
            else ""
        )
        if entry_status in {"completed", "blocked", "invalid"}:
            continue
        state["current_task_id"] = task_id
        if not isinstance(entry, dict):
            entry = {}
            task_statuses[task_id] = entry
        entry["task_type"] = normalized
        entry["native"] = bool(task.get("native", True))
        entry["status"] = "in_progress"
        entry["updated_at"] = run_state._timestamp()
        # A completed task leaves a report-ready global phase behind. Reset it
        # before state synchronization so it cannot complete the next task.
        state["status"] = "request_parsed_ready"
        state["phase"] = "request_parsed_ready"
        return task
    return {}


def _normalize_request_tasks(
    raw_value: Any,
    structured_goal: Optional[Dict[str, Any]],
    default_context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    tasks = raw_value if isinstance(raw_value, list) else []
    normalized: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    inherited_context = default_context if isinstance(default_context, dict) else {}
    for idx, task in enumerate(tasks, start=1):
        if not isinstance(task, dict):
            continue
        normalized_task = dict(task)
        raw_task_id = str(normalized_task.get("task_id") or normalized_task.get("id") or "").strip()
        task_id = _unique_task_id(raw_task_id, seen_ids, f"task_{idx:02d}")
        normalized_task["task_id"] = task_id
        if raw_task_id and raw_task_id != task_id:
            normalized_task["original_task_id"] = raw_task_id
        seen_ids.add(task_id)
        raw_task_type = normalized_task.get("task_type") or normalized_task.get("type")
        task_type = _normalize_task_type_value(raw_task_type)
        normalized_task["task_type"] = task_type
        normalized_task["native"] = bool(normalized_task.get("native", task_type != "sandbox_analysis"))
        normalized_task["can_run_in_parallel"] = bool(normalized_task.get("can_run_in_parallel", False))
        normalized_task["depends_on"] = _task_depends_on(normalized_task)
        normalized_task["context"] = _normalize_task_context(
            normalized_task,
            task_type=task_type,
            default_context=inherited_context,
            structured_goal=structured_goal,
        )
        if not str(normalized_task.get("label") or "").strip():
            context_label = _task_context_label(normalized_task.get("context") if isinstance(normalized_task.get("context"), dict) else {})
            normalized_task["label"] = (
                f"{task_type.replace('_', ' ')} for {context_label}"
                if context_label
                else task_type.replace("_", " ")
            )
        normalized.append(normalized_task)
    if normalized:
        normalized = _merge_same_gene_splice_design_tasks(normalized)
        return _apply_default_task_dependencies(normalized)
    default_task = _default_design_task(structured_goal)
    default_task["context"] = _normalize_task_context(
        default_task,
        task_type="design_new_asos",
        default_context=inherited_context,
        structured_goal=structured_goal,
    )
    return _apply_default_task_dependencies([default_task])
