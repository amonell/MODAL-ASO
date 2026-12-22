"""Declare controller transitions and ordering of available operations."""

from typing import Dict, List, Optional


_DEFAULT_ALLOWED_NEXT_TOOLS: List[str] = [
    "tool_parse_goal_request",
    "tool_validate_goal_schema",
    "tool_resolve_isoforms_and_sites",
    "tool_reference_preflight",
    "tool_download_reference_assets",
    "tool_materialize_region_constraints",
    "tool_derive_exploratory_steric_regions",
    "tool_build_steric_regions",
    "tool_build_gapmer_regions",
    "tool_emit_tiling_config",
    "tool_run_steric_tiling",
    "tool_collect_steric_results",
    "tool_filter_steric_tiles",
    "tool_annotate_offtarget_expression",
    "tool_score_steric_uniqueness",
    "tool_run_splice_eval",
    "tool_build_routing_plan",
    "tool_execute_route_goal",
    "tool_summarize_routes",
    "tool_run_gapmer_tiling",
    "tool_score_gapmer_uniqueness",
    "tool_apply_gapmer_constraints",
    "tool_build_report_payload",
    "tool_write_markdown_report",
    "tool_write_aux_exports",
    "tool_execute_design_task",
    "tool_answer_question",
    "tool_analyze_artifact",
    "tool_evaluate_existing_aso_set",
    "tool_compare_aso_sets",
    "tool_trace_filter_decisions",
    "tool_run_sandbox_analysis",
    "tool_build_composite_report",
    "tool_persist_run_outputs",
    "finalize_run_state",
    "inspect_run_outputs",
    "evaluate_step_output",
    "request_clarification",
    "apply_clarification_to_goal",
    "restart_from_stage",
]


def _available_except(*excluded: str) -> List[str]:
    return [tool for tool in _DEFAULT_ALLOWED_NEXT_TOOLS if tool not in excluded]


_TOOL_TRANSITIONS: Dict[str, List[str]] = {
    "initialize_run_state": ["tool_parse_goal_request", "request_clarification", "inspect_run_outputs"],
    "tool_parse_goal_request": [
        "tool_validate_goal_schema",
        "tool_execute_design_task",
        "tool_answer_question",
        "tool_analyze_artifact",
        "tool_evaluate_existing_aso_set",
        "tool_build_composite_report",
        "request_clarification",
        "inspect_run_outputs",
        "restart_from_stage",
    ],
    "tool_validate_goal_schema": ["tool_resolve_isoforms_and_sites", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_resolve_isoforms_and_sites": ["tool_reference_preflight", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_reference_preflight": ["tool_download_reference_assets", "tool_materialize_region_constraints", "tool_build_report_payload", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_download_reference_assets": ["tool_reference_preflight", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_materialize_region_constraints": ["tool_derive_exploratory_steric_regions", "tool_build_gapmer_regions", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_derive_exploratory_steric_regions": ["tool_build_steric_regions", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_build_steric_regions": ["tool_build_gapmer_regions", "tool_emit_tiling_config", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_build_gapmer_regions": ["tool_emit_tiling_config", "tool_run_gapmer_tiling", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_emit_tiling_config": ["tool_run_steric_tiling", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_run_steric_tiling": ["tool_collect_steric_results", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_collect_steric_results": ["tool_filter_steric_tiles", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_filter_steric_tiles": ["tool_annotate_offtarget_expression", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_annotate_offtarget_expression": ["tool_run_splice_eval", "tool_score_steric_uniqueness", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_score_steric_uniqueness": ["tool_run_splice_eval", "tool_build_routing_plan", "tool_run_gapmer_tiling", "tool_build_report_payload", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_run_splice_eval": ["tool_build_routing_plan", "tool_score_steric_uniqueness", "tool_run_gapmer_tiling", "tool_build_report_payload", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_build_routing_plan": ["tool_execute_route_goal", "tool_score_steric_uniqueness", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_execute_route_goal": ["tool_execute_route_goal", "tool_summarize_routes", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_summarize_routes": ["tool_score_steric_uniqueness", "tool_run_gapmer_tiling", "tool_build_report_payload", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_run_gapmer_tiling": ["tool_score_gapmer_uniqueness", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_score_gapmer_uniqueness": ["tool_apply_gapmer_constraints", "tool_build_report_payload", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_apply_gapmer_constraints": ["tool_build_report_payload", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_build_report_payload": ["tool_write_markdown_report", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_write_markdown_report": ["tool_write_aux_exports", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_write_aux_exports": ["tool_persist_run_outputs", "request_clarification", "inspect_run_outputs", "restart_from_stage"],
    "tool_execute_design_task": ["tool_execute_design_task", "tool_answer_question", "tool_analyze_artifact", "tool_evaluate_existing_aso_set", "tool_compare_aso_sets", "tool_trace_filter_decisions", "tool_build_composite_report", "finalize_run_state", "inspect_run_outputs", "restart_from_stage"],
    "tool_answer_question": ["tool_build_composite_report", "finalize_run_state", "inspect_run_outputs", "restart_from_stage"],
    "tool_analyze_artifact": ["tool_build_composite_report", "finalize_run_state", "inspect_run_outputs", "restart_from_stage"],
    "tool_evaluate_existing_aso_set": ["tool_compare_aso_sets", "tool_trace_filter_decisions", "tool_build_composite_report", "finalize_run_state", "inspect_run_outputs", "restart_from_stage"],
    "tool_compare_aso_sets": ["tool_trace_filter_decisions", "tool_build_composite_report", "finalize_run_state", "inspect_run_outputs", "restart_from_stage"],
    "tool_trace_filter_decisions": ["tool_build_composite_report", "finalize_run_state", "inspect_run_outputs", "restart_from_stage"],
    "tool_run_sandbox_analysis": ["tool_build_composite_report", "finalize_run_state", "inspect_run_outputs", "restart_from_stage"],
    "tool_build_composite_report": ["finalize_run_state", "inspect_run_outputs", "restart_from_stage"],
    "tool_persist_run_outputs": ["finalize_run_state", "inspect_run_outputs", "restart_from_stage"],
    "finalize_run_state": ["inspect_run_outputs", "restart_from_stage"],
    "evaluate_step_output": _available_except(
        "evaluate_step_output", "apply_clarification_to_goal",
    ),
    "inspect_run_outputs": _available_except(
        "inspect_run_outputs", "evaluate_step_output", "apply_clarification_to_goal",
    ),
    "request_clarification": [],
    "submit_clarification_answers": ["apply_clarification_to_goal"],
    "apply_clarification_to_goal": [
        "restart_from_stage",
        "tool_build_report_payload",
        "tool_execute_design_task",
        "tool_answer_question",
        "tool_analyze_artifact",
        "tool_evaluate_existing_aso_set",
        "tool_compare_aso_sets",
        "tool_trace_filter_decisions",
        "tool_run_sandbox_analysis",
        "tool_build_composite_report",
    ],
    "restart_from_stage": _available_except(
        "tool_materialize_region_constraints", "tool_run_sandbox_analysis", "evaluate_step_output",
        "request_clarification", "apply_clarification_to_goal", "restart_from_stage",
    ),
}


def _is_execution_tool_name(tool_name: str) -> bool:
    name = str(tool_name or "").strip()
    if not name:
        return False
    return name.startswith("tool_")


def _allowed_tools_after_last_tool(last_tool: Optional[str]) -> List[str]:
    def _inject_evaluate(tools: List[str], tool_name: str) -> List[str]:
        if _is_execution_tool_name(tool_name) and "evaluate_step_output" not in tools:
            return ["evaluate_step_output", *tools]
        return tools

    if isinstance(last_tool, str):
        key = last_tool.strip()
        if key in _TOOL_TRANSITIONS:
            return _inject_evaluate(list(_TOOL_TRANSITIONS[key]), key)
    return list(_DEFAULT_ALLOWED_NEXT_TOOLS)
