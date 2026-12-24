"""Deliver actionable runtime warnings even while the CLI captures tool logs."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator


_handler: ContextVar[Callable[[dict[str, Any]], Any] | None] = ContextVar(
    "modal_aso_warning_handler", default=None,
)


@contextmanager
def warning_handler(handler: Callable[[dict[str, Any]], Any]) -> Iterator[None]:
    token = _handler.set(handler)
    try:
        yield
    finally:
        _handler.reset(token)


def emit_warning(message: str, *, category: str = "Reference setup") -> None:
    handler = _handler.get()
    if handler is None:
        print(f"{category}: {message}", flush=True)
    else:
        handler({"type": "warning", "message": message, "category": category})


def request_model_installation(model: str, root: str, detail: str) -> bool:
    """Only an explicit CLI response may authorize an optional download."""
    handler = _handler.get()
    if handler is None:
        emit_warning(
            f"{detail} Continuing without {model} efficacy predictions.",
            category="Model setup",
        )
        return False
    return handler({"type": "model_installation", "model": model,
                    "root": root, "message": detail}) is True


def emit_progress(message: str) -> None:
    """Use the CLI's existing run-scoped event channel from nested tools."""
    handler = _handler.get()
    if handler is None:
        print(message, flush=True)
    else:
        handler({"type": "progress", "message": message})


def model_retry_notice(http, wait):
    """Only trusted status and timing fields can reach the progress channel."""
    from math import ceil, isfinite
    if not (handler := _handler.get()):
        return
    line = ("The model service is busy." if http == 429 else "The model service did not respond.")
    if type(wait) in (int, float) and 1 < wait < 86400 and isfinite(wait):
        line += f" Retrying in about {ceil(wait)} seconds."
    else:
        line += " Retrying."
    handler({"type": "progress", "message": line})


# The same closed vocabulary drives terminal and app status. Never use model
# output, user text, validation errors or file names as an activity label.
_REQUEST_CHECKS = {
    "analysis_program": "Preparing the calculation",
    "analysis_execute": "Running the calculation",
    "analysis_program_repair": "Correcting the calculation",
    "analysis_contract_review": "Checking the results against your request",
    "evaluation_evidence_consistency_review": "Checking the report against the supplied information",
    "request_workbench_agent": "Organizing the requested tasks",
    "request_clarification_review_agent": "Checking whether more information is needed",
    "request_execution_completeness_review_agent": "Checking that every requested task is covered",
    "request_graph_review_agent": "Checking the inputs and order of the requested tasks",
    "request_graph_coverage": "Checking that each step has the information it needs",
    "request_graph_evidence": "Rechecking the details against your original request",
    "request_graph_adjudication": "Checking whether the proposed changes are needed",
    "design_goal_synthesis_agent": "Preparing the design plan",
    "goal_contract_audit_agent": "Checking the plan against your request",
    "resolved_target_consistency_agent": "Checking the target details",
    "resolved_target_consistency_verification_agent": "Verifying the target details",
    "resolved_target_consistency_adjudication_agent": "Reviewing conflicting target details",
    "clarification_request_scope_agent": "Checking which task needs clarification",
    "goal_unresolved_adjudication_agent": "Reviewing unresolved parts of the request",
    "goal_validation_issue_localization_agent": "Finding which part of the plan needs correction",
    "goal_contract_repair_agent": "Correcting the plan",
}


def request_check_label(event: dict[str, Any]) -> str | None:
    stage = event.get("stage")
    label = _REQUEST_CHECKS.get(stage) if isinstance(stage, str) else None
    if label and event.get("retry") is True:
        return "Retrying. " + label
    return label


_graph_stage = ContextVar("request_graph_stage", default="request_graph_review_agent")


@contextmanager
def graph_review_stage(stage: str) -> Iterator[None]:
    """Identify the current review without changing its model inputs or error codes."""
    token = _graph_stage.set(stage)
    try:
        yield
    finally:
        _graph_stage.reset(token)


@contextmanager
def request_check(stage: str, *, retry: bool) -> Iterator[None]:
    """Announce a nested request check only to the current run's UI."""
    handler = _handler.get()
    if stage == "request_graph_review_agent":
        stage = _graph_stage.get()
    if handler is None or stage not in _REQUEST_CHECKS:
        yield
        return
    handler({"type": "request_check", "stage": stage, "retry": retry})
    try:
        yield
    finally:
        handler({"type": "request_check", "stage": None})
