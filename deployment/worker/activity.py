"""Summarize CLI events without copying model-generated labels, messages or arguments."""
from math import isfinite
from pathlib import Path
import re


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


def failure_details(result):
    """Record a small set of runtime diagnoses before temporary logs disappear."""
    fields = {}
    if type(result.get("attempt")) is int:
        fields["attempt"] = result["attempt"]
    if result.get("status") in ("fatal_error", "retryable_error"):
        fields["retryable"] = result["status"] == "retryable_error"
    if result.get("error") in ("request_workbench_invalid_output", "request_workbench_model_failed",
                               "tool_parse_goal_failed", "request_graph_verification_failed"):
        fields["cause"] = result["error"]
        if isinstance(result.get("validation_errors"), list):
            fields["validation_errors"] = len(result["validation_errors"])
    match = re.fullmatch(r"snakemake_failed_rc_(-?\d{1,3})", str(result.get("message", "")))
    if not match:
        return fields
    fields["returncode"] = int(match[1])
    path = result.get("log_path")
    if not isinstance(path, str):
        return fields
    try:
        path = Path(path).resolve(strict=True)
        if not path.is_relative_to(Path.cwd() / "runs") or not path.is_file():
            return fields
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 65536))
            tail = f.read().decode("utf8", "replace")
        for issue, pattern in (("missing_awk", "awk: command not found"),
                               ("missing_executable", "command not found"),
                               ("disk_full", "No space left on device"),
                               ("out_of_memory", "Out of memory"),
                               ("permission_denied", "Permission denied")):
            if pattern in tail:
                fields["cause"] = issue
                break
    except (OSError, RuntimeError, ValueError):
        pass
    return fields


def activity(log, event):
    kind = event.get("type")
    if kind in ("tool_call", "tool_result", "tool_call_rejected"):
        result = event.get("result")
        failed = isinstance(result, dict) and (bool(result.get("error")) or
                                               result.get("status") in ("failed", "fatal", "error", "fatal_error", "retryable_error"))
        log.record(kind, tool=known_tool(event.get("tool")), failed=failed or kind == "tool_call_rejected",
                   **(failure_details(result) if failed else {}))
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


# Only fixed public progress formats can enter Activity.
# Tool output, warnings, provider messages and arbitrary progress text stay private.
_SCOPE = r"(?:shared rules for splice sites|individual splice-site pairs)"
_SUBJECT = r"for (?:the empty shortlist|ASOs? \d+(?:–\d+)? of \d+)"
_PROGRESS = re.compile(
    r"The model service (?:is busy|did not respond)\. Retrying(?: in about [0-9]{1,5} seconds)?\."
    rf"|Checking {_SCOPE} in [\d,]+ batches\."
    rf"|Processed [\d,]+ of [\d,]+ batches for {_SCOPE}\. Decisions available for [\d,]+ of [\d,]+ checks\."
    r"|Reviewing [\d,]+ ASOs for the shortlist in \d+ batches\."
    r"|Shortlist review: [\d,]+ of [\d,]+ ASOs reviewed \(\d+ of \d+ batches\)\."
    r"|Comparing [\d,]+ shortlist finalists\."
    rf"|(?:Drafting the explanation|Evidence check \d+) {_SUBJECT}\."
    rf"|Revising the explanation {_SUBJECT} (?:after evidence check \d+|before the first evidence check)\."
    r"|Reviewing \d+ additional ASOs needed for the requested panel\."
    r"|Skipping model-based shortlist review; retaining the provisional panel\."
    r"|Expanding the recommendation review to the complete library\."
    r"|Reconsidering panel choices using the detailed evidence findings\."
    r"|Shortlist review complete: \d+ ASOs recommended after reviewing [\d,]+ candidates\."
    r"|OligoAI is ready\. Predicting gapmer efficacy\."
)


def relay(log, send):
    """Use the terminal's vocabulary and repeat policy, scoped to one job."""
    from aso_agents.intake.terminal import _cli_message_for_tool
    from aso_agents.runtime_warnings import request_check_label
    counts = {}
    previous = None

    def handle(event):
        nonlocal previous
        activity(log, event)
        kind = event.get("type")
        line = None
        if kind == "tool_call":
            name = str(event.get("tool") or "").strip()
            counts[name] = counts.get(name, 0) + 1
            line = _cli_message_for_tool(name, counts[name])
            if name in {"tool_run_gapmer_tiling", "tool_run_steric_tiling"}:
                from aso_agents.design_review import current
                if current():
                    line = "Preparing the candidate list for your review."
        elif kind == "request_check":
            line = request_check_label(event)
        elif kind == "progress":
            value = str(event.get("message") or "").strip()
            if len(value) <= 240 and _PROGRESS.fullmatch(value):
                line = value
        if line:
            if line == previous and event.get("tool") != "tool_execute_route_goal":
                return False
            previous = line
            send({"status": "progress", "line": line})
        return False  # In particular, never approve runtime installation.

    return handle
