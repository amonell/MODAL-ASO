"""Prepare expression context and supervise the worker process."""

import json
import multiprocessing as mp
import os
import time
from typing import Any, Dict, List, Optional

from . import runtime as runtime_services
from .runtime import _coerce_positive_int
from aso_agents.provider_recovery import interrupt, interruptible_turn, ProviderInterruption


def _offtarget_timeout_seconds(structured_goal: Optional[Dict[str, Any]] = None) -> Optional[int]:
    if os.environ.get("ASO_OFFTARGET_TIMEOUT_SEC", "").strip().casefold() == "none":
        return None
    timeout_default = _coerce_positive_int(os.environ.get("ASO_OFFTARGET_TIMEOUT_SEC")) or 240
    if not isinstance(structured_goal, dict):
        return timeout_default
    settings_raw = structured_goal.get("off_target_expression") or structured_goal.get("cellxgene") or {}
    settings = settings_raw if isinstance(settings_raw, dict) else {}
    timeout_override = _coerce_positive_int(
        settings.get("timeout_sec") or settings.get("tool_timeout_sec") or settings.get("cellxgene_timeout_sec")
    )
    return timeout_override or timeout_default


def _target_context_to_text(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, dict):
        chunks: List[str] = []
        for field in (
            "description",
            "target_context",
            "context",
            "tissue",
            "cell_type",
            "cell_line",
            "disease",
            "model",
            "experimental_system",
            "assay",
        ):
            nested = value.get(field)
            text = _target_context_to_text(nested) if isinstance(nested, (dict, list)) else str(nested or "").strip()
            if text and text not in chunks:
                chunks.append(text)
        if chunks:
            return "; ".join(chunks)
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except Exception:
            return str(value).strip()
    if isinstance(value, list):
        chunks = [_target_context_to_text(item) for item in value]
        return "; ".join(chunk for chunk in chunks if chunk)
    return str(value or "").strip()


def _target_context_text_validation_issue(target_context: Any) -> str:
    # This boundary validates structure, not natural-language meaning.  Semantic
    # adequacy is owned by the evidence-backed completeness reviewer and goal
    # auditor.  A keyword list here rejects valid terminology, spelling variants,
    # and future biological contexts while creating an impossible repair loop:
    # the auditor can restore the exact user evidence yet the validator still
    # calls that same value missing.
    return "" if _target_context_to_text(target_context).strip() else "target_context_missing"


def _offtarget_expression_target_context(structured_goal: Optional[Dict[str, Any]]) -> str:
    if not isinstance(structured_goal, dict):
        return ""
    settings_raw = structured_goal.get("off_target_expression") or structured_goal.get("cellxgene") or {}
    settings = settings_raw if isinstance(settings_raw, dict) else {}
    settings_context = _target_context_to_text(settings.get("target_context"))
    goal_context = _target_context_to_text(structured_goal.get("target_context"))
    if settings_context and not _target_context_text_validation_issue(settings_context):
        return settings_context
    if goal_context:
        return goal_context
    return settings_context


def _target_context_validation_issue(structured_goal: Optional[Dict[str, Any]]) -> str:
    return _target_context_text_validation_issue(_offtarget_expression_target_context(structured_goal))


def _target_context_clarification_question(structured_goal: Optional[Dict[str, Any]]) -> str:
    gene = ""
    species = ""
    if isinstance(structured_goal, dict):
        gene = str(structured_goal.get("gene_symbol") or structured_goal.get("gene_id") or "").strip()
        species = str(structured_goal.get("species") or "").strip()
    prefix = "Please provide the biological target context for this ASO design"
    if gene or species:
        label = " ".join(part for part in (species, gene) if part).strip()
        prefix += f" ({label})"
    return (
        prefix
        + ": tissue and/or cell type, plus disease/model/experimental system if relevant. "
        "If you genuinely want a broad baseline context, state that explicitly."
    )


def _offtarget_expression_worker(initial_filter_json_path: str, structured_goal_json: str, output_queue: Any) -> None:
    try:
        # Fork can inherit an active controller turn. Spawn starts without one.
        # Convert either pause to a small, pickle-safe message for the parent.
        with interruptible_turn():
            result = runtime_services.annotate_off_target_expression(
                initial_filter_json_path=initial_filter_json_path,
                structured_goal_json=structured_goal_json,
            )
        output_queue.put({"result": result})
    except ProviderInterruption as pause:
        output_queue.put({"interruption": {"reason": pause.reason, "pause_batch": pause.pause_batch}})
    except Exception as exc:
        output_queue.put({"error": f"off_target_expression_failed: {type(exc).__name__}"})


def _run_offtarget_expression_with_timeout(
    *,
    initial_filter_json_path: str,
    structured_goal: Dict[str, Any],
) -> Dict[str, Any]:
    timeout_sec = _offtarget_timeout_seconds(structured_goal)
    structured_goal_json = json.dumps(structured_goal or {}, ensure_ascii=False)
    start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    ctx = mp.get_context(start_method)
    output_queue = ctx.Queue(maxsize=1)
    worker = ctx.Process(
        target=_offtarget_expression_worker,
        args=(initial_filter_json_path, structured_goal_json, output_queue),
        daemon=True,
    )
    worker.start()
    # Drain before joining: Queue's feeder can otherwise block process exit on
    # a result larger than the pipe buffer. None explicitly disables deadlines.
    from queue import Empty
    deadline = time.monotonic() + timeout_sec if timeout_sec is not None else None
    payload: Any = None
    try:
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                worker.terminate()
                worker.join(5)
                if worker.is_alive():
                    worker.kill()
                    worker.join(1)
                return {"error": f"off_target_expression_timeout: exceeded {timeout_sec}s",
                        "timeout_sec": timeout_sec}
            try:
                payload = output_queue.get(timeout=min(0.1, remaining) if remaining is not None else 0.1)
                break
            except Empty:
                if not worker.is_alive():
                    break
        worker.join()
    finally:
        try:
            output_queue.close()
        except Exception:
            pass

    if not isinstance(payload, dict):
        if worker.exitcode not in (0, None):
            return {"error": f"off_target_expression_worker_exited_nonzero: {worker.exitcode}"}
        return {"error": "off_target_expression_worker_no_result"}
    if "interruption" in payload:
        pause = payload["interruption"]
        interrupt(
            pause["reason"],
            "The model did not finish reviewing the expression context.",
            pause_batch=pause["pause_batch"],
        )
    if payload.get("error"):
        return {"error": str(payload.get("error"))}
    result = payload.get("result")
    if not isinstance(result, dict):
        return {"error": "off_target_expression_invalid"}
    return result
