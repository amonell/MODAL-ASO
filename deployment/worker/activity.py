"""Summarize CLI events without copying model-generated labels, messages or arguments."""
from math import isfinite


def provider_observer(log):
    from aso_agents.provider_recovery import LENGTH_CODES, REJECTION_CODES, TRANSIENT_CODES
    reasons = LENGTH_CODES | REJECTION_CODES | TRANSIENT_CODES | {
        "APIConnectionError", "APITimeoutError", "ReadTimeout", "TimeoutError", "ConnectError",
        "RemoteProtocolError", "incomplete_response", "invalid_structured_output", "content_filter",
    }

    def observe(status, *, error=None, reason=None, http=None, attempt=None, wait=None, usage=None):
        if status not in ("started", "completed", "failed", "incomplete", "interrupted",
                          "transport_retry", "context_retry", "length_retry", "transport_error",
                          "client_configuration_error", "response_parsing_error"):
            status = "other"
        fields = {}
        for label, value in (("error", error), ("reason", reason)):
            if isinstance(value, str) and value in reasons:
                fields[label] = value
        for label, value in (("http", http), ("attempt", attempt), ("wait_s", wait)):
            if type(value) in (int, float) and isfinite(value):
                fields[label] = value
        if usage:
            for label in ("input_tokens", "output_tokens", "cost"):
                if type(usage.get(label)) in (int, float) and isfinite(usage[label]):
                    fields[label] = usage[label]
        log.record("provider", status=status, **fields)

    return observe


def known_tool(value):
    from aso_agents.pipeline_controller_agent import pipeline_controller_agent
    names = {tool._tool_name for tool in pipeline_controller_agent.tools}
    return value if isinstance(value, str) and value in names else "other"


def activity(log, event):
    kind = event.get("type")
    if kind in ("tool_call", "tool_result", "tool_call_rejected"):
        result = event.get("result")
        failed = isinstance(result, dict) and (bool(result.get("error")) or
                                               result.get("status") in ("failed", "fatal", "error"))
        log.record(kind, tool=known_tool(event.get("tool")), failed=failed or kind == "tool_call_rejected")
    elif kind == "request_check" and event.get("stage"):
        from aso_agents.runtime_warnings import request_check_label
        if request_check_label(event):
            log.record(kind, stage=event["stage"], retry=event.get("retry") is True)
    elif kind in ("warning", "progress"):
        message = str(event.get("message") or "").lower()
        if "retry" in message or "trying again" in message:
            log.record("retry")
        elif kind == "warning":
            log.record("warning")
    elif kind in ("model_call", "model_result"):
        log.record("model_step_start" if kind == "model_call" else "model_step_end")
    elif kind in ("model_installation", "final_output"):
        log.record(kind)
    return False


def outcome(log, result):
    from aso_agents.provider_recovery import LENGTH_CODES, REJECTION_CODES, TRANSIENT_CODES
    from aso_agents.review_limits import REASONS
    allowed = REASONS | LENGTH_CODES | REJECTION_CODES | TRANSIENT_CODES | {
        "provider_credit", "provider_rejection", "transport", "spending_limit", "spending_plan_changed",
        "unpriced_model", "pricing_mismatch", "analysis_timeout", "incomplete_response", "repeated_analysis",
        "repeated_clarification_answer", "pause_turn", "integrity_check_failed", "deterministic_tool_exception",
        "deterministic_tool_interrupted", "controller_failed", "content_filter",
    }
    reason = result.get("stop_reason")
    detail = result.get("interruption") or result.get("error")
    fields = {}
    if isinstance(detail, dict):
        reason = detail.get("reason") or detail.get("kind") or reason
        if detail.get("tool"):
            fields["tool"] = known_tool(detail["tool"])
        if isinstance(detail.get("blocking_errors"), list):
            fields["blocking_errors"] = len(detail["blocking_errors"])
    elif isinstance(detail, str) and detail in allowed:
        reason = detail
    if reason:
        fields["reason"] = reason if isinstance(reason, str) and reason in allowed else "other"
    status = result.get("status")
    if status not in ("completed", "run_complete", "interrupted", "needs_user_input", "out_of_scope",
                      "fatal", "failed", "error", "in_progress"):
        status = "unknown"
    log.record("cli_result", status=status, **fields)
