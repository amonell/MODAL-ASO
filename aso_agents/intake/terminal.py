"""Present terminal progress, questions and completion messages."""

import asyncio
import json
import re
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from aso_agents.cli_progress import TerminalProgress


CLI_SILENT_TOOLS: Set[str] = {
    "read_run_state",
    "evaluate_step_output",
    "inspect_run_outputs",
    "submit_clarification_answers",
    "apply_clarification_to_goal",
    "restart_from_stage",
}


def _cli_message_for_tool(tool_name: str, count: int) -> Optional[str]:
    if tool_name in CLI_SILENT_TOOLS:
        return None
    static_messages = {
        "initialize_run_state": "Preparing the run folder.",
        "tool_parse_goal_request": "Reading your request and identifying the required work.",
        "tool_validate_goal_schema": "Checking the design objective and your requirements.",
        "tool_resolve_isoforms_and_sites": "Mapping transcripts and target sites.",
        "tool_reference_preflight": "Checking reference files needed for design and screening.",
        "tool_download_reference_assets": "Downloading reference files and preparing genome indexes.",
        "tool_materialize_region_constraints": "Locating the requested motifs and target regions.",
        "tool_derive_exploratory_steric_regions": "Identifying regions for steric-blocking ASOs.",
        "tool_build_steric_regions": "Preparing regions for steric-blocking ASO design.",
        "tool_build_gapmer_regions": "Preparing regions for gapmer design.",
        "tool_emit_tiling_config": "Preparing candidate generation.",
        "tool_run_steric_tiling": "Generating and screening steric-blocking ASOs across the target regions.",
        "tool_collect_steric_results": "Collecting generated ASOs.",
        "tool_filter_steric_tiles": "Filtering ASOs against the design requirements.",
        "tool_annotate_offtarget_expression": "Checking expression of other genes the ASOs may bind.",
        "tool_score_steric_uniqueness": "Assessing how specifically the ASOs bind the intended target.",
        "tool_run_splice_eval": "Predicting splice effects.",
        "tool_build_routing_plan": "Planning candidate selection for each design objective.",
        "tool_summarize_routes": "Summarizing candidates for each design objective.",
        "tool_run_gapmer_tiling": "Generating and screening gapmers across the target regions.",
        "tool_score_gapmer_uniqueness": "Assessing how specifically the gapmers bind the intended target.",
        "tool_apply_gapmer_constraints": "Checking gapmers against the design requirements.",
        "tool_build_report_payload": "Reviewing the results and assembling report evidence.",
        "tool_write_markdown_report": "Writing the report.",
        "tool_write_aux_exports": "Generating the HTML report and supporting files.",
        "tool_execute_design_task": "Running the next design task.",
        "tool_answer_question": "Preparing an answer to your ASO question.",
        "tool_analyze_artifact": "Analyzing the supplied results.",
        "tool_evaluate_existing_aso_set": "Preparing the supplied ASOs for evaluation.",
        "tool_compare_aso_sets": "Comparing the ASO sets.",
        "tool_trace_filter_decisions": "Checking which filters each ASO passes.",
        "tool_run_sandbox_analysis": "Running the requested analysis.",
        "tool_build_composite_report": "Combining the analyses into the report.",
        "tool_persist_run_outputs": "Saving the results.",
        "finalize_run_state": "Checking the completed output files.",
        "request_clarification": "Preparing a clarification question.",
    }
    if tool_name == "tool_execute_route_goal":
        return "Evaluating candidates for the current design objective."
    return static_messages.get(tool_name)


def _captured_log_highlights(captured_text: str, max_lines: int = 3) -> List[str]:
    highlights: List[str] = []
    seen: Set[str] = set()
    for raw_line in captured_text.splitlines():
        line = str(raw_line or "").strip()
        if not line:
            continue
        lower = line.lower()
        if "[warn]" not in lower and "[error]" not in lower and "failed" not in lower:
            continue
        if line in seen:
            continue
        seen.add(line)
        highlights.append(line)
    if len(highlights) <= max_lines:
        return highlights
    return highlights[-max_lines:]


class _CliNarrator:
    def __init__(
        self,
        *,
        stream: Any,
        enable_stream: bool = True,
        enable_spinner: bool = True,
        allow_model_install: bool = True,
    ) -> None:
        self.stream = stream
        self.enable_stream = bool(enable_stream)
        self.enable_spinner = bool(enable_spinner and getattr(stream, "isatty", lambda: False)())
        self._progress = TerminalProgress(stream, animate=self.enable_spinner)
        self._tool_counts: Dict[str, int] = {}
        self._last_message: str = ""
        self._allow_model_install = allow_model_install
        self._model_installations_offered: Set[Tuple[str, str]] = set()

    def _write(self, text: str) -> None:
        self._progress.write(text)

    def _stream_line(self, text: str) -> None:
        line = str(text or "").strip()
        if not line:
            return
        self.stop_spinner(clear=True)
        if not self.enable_stream:
            self._write(line + "\n")
            return
        chunks = re.findall(r"\S+\s*", line)
        if not chunks:
            self._write(line + "\n")
            return
        delay = min(0.03, 0.55 / max(len(chunks), 1))
        for idx, chunk in enumerate(chunks):
            self._write(chunk)
            if idx < len(chunks) - 1:
                time.sleep(delay)
        self._write("\n")

    def _start_spinner(self, message: str) -> None:
        self._progress.start(message)

    def stop_spinner(self, *, clear: bool = True) -> None:
        self._progress.stop()

    def intro(self, *, resuming: bool = False) -> None:
        self._write("\nMODAL-ASO\n")
        if resuming:
            self._stream_line("I'm picking the run back up and figuring out exactly where we left off.")
        else:
            self._stream_line("I'm taking your request and working through it step by step.")

    def _offer_model_installation(self, event: Dict[str, Any]) -> bool:
        model, root = str(event["model"]), str(event["root"])
        key = (model, root)
        if key in self._model_installations_offered:
            return False
        self._model_installations_offered.add(key)
        self.stop_spinner()
        self._write(f"{model} is unavailable at {root}. Gapmer efficacy predictions need it.\n")
        interactive = (self._allow_model_install
                       and getattr(self.stream, "isatty", lambda: False)()
                       and getattr(sys.stdin, "isatty", lambda: False)())
        try:
            if interactive:
                self._write(
                    "Installation downloads the model and its dependencies. "
                    "OligoAI requires Linux x86-64 and an NVIDIA Ampere or newer GPU.\n"
                )
                while True:
                    self._write("Install OligoAI now and continue this run? [y/N]: ")
                    try:
                        # Tool stdout is captured; the prompt must use the narrator's stream.
                        answer = input().strip().lower()
                    except (EOFError, OSError):
                        self._write("\nNo installation answer was available.\n")
                        break
                    if answer in {"y", "yes"}:
                        return True
                    if answer in {"", "n", "no"}:
                        break
                    self._write("Enter y to install, or n to continue without efficacy predictions.\n")
            self._write(
                "Continuing without gapmer efficacy predictions. "
                "Install with: modal-aso setup --features oligoai\n"
                "If OligoAI is installed elsewhere, register it with: "
                "modal-aso assets import-model oligoai PATH\n"
            )
            return False
        finally:
            self._start_spinner("Preparing gapmer efficacy predictions")

    def on_runner_event(self, event: Dict[str, Any]) -> Optional[bool]:
        if not isinstance(event, dict):
            return
        event_type = str(event.get("type") or "").strip().lower()
        if event_type == "model_installation":
            return self._offer_model_installation(event)
        if event_type == "request_check":
            from aso_agents.runtime_warnings import request_check_label
            self._start_spinner(request_check_label(event) or "Reviewing the latest result")
            return
        if event_type == "progress":
            message = str(event.get("message") or "").strip()
            if message:
                self._write(message + "\n")
                self._start_spinner(message)
            return
        if event_type == "warning":
            message = str(event.get("message") or "").strip()
            if message:
                category = str(event.get("category") or "Reference setup")
                self._write(f"{category}: {message}\n")
            return
        if event_type == "model_call":
            self._start_spinner("Waiting for the language model")
            return
        if event_type == "model_result":
            self._start_spinner("Reviewing the model response")
            return
        if event_type == "tool_call":
            tool_name = str(event.get("tool") or "").strip()
            if not tool_name:
                return
            count = self._tool_counts.get(tool_name, 0) + 1
            self._tool_counts[tool_name] = count
            message = _cli_message_for_tool(tool_name, count)
            if not message:
                self._start_spinner("Checking the run and preparing the next step")
                return
            if tool_name != "tool_execute_route_goal" and message == self._last_message:
                self._start_spinner(message)
                return
            self._last_message = message
            self._stream_line(message)
            self._start_spinner(message)
            return
        if event_type == "tool_result":
            self._start_spinner("Reviewing the latest results")

    def show_clarification(
        self,
        *,
        questions: List[str],
        reason: str = "",
        context: str = "",
        why_this_matters: str = "",
        recommendation: str = "",
        active_question_index: Optional[int] = None,
        show_intro: bool = True,
    ) -> None:
        self.stop_spinner(clear=True)
        if show_intro:
            self._stream_line("I need a bit more information before I can continue cleanly.")
            if reason:
                self._write(f"Reason: {reason}\n")
            if context:
                self._write(f"Context: {context}\n")
            if why_this_matters:
                self._write(f"Why this matters: {why_this_matters}\n")
            if recommendation:
                self._write(f"Recommended path: {recommendation}\n")
        if active_question_index is None:
            question_items = list(enumerate(questions, start=1))
        elif 1 <= active_question_index <= len(questions):
            question_items = [(active_question_index, questions[active_question_index - 1])]
        else:
            question_items = []
        for idx, question in question_items:
            self._write(f"\nQuestion {idx}/{len(questions)}\n{question}\n")

    def show_completion(self, agentic_result: Dict[str, Any]) -> None:
        self.stop_spinner(clear=True)
        limitation = agentic_result.get("execution_limitation")
        limitation = limitation.strip() if isinstance(limitation, str) else ""
        from aso_agents.recommendation_status import completion_review, review_notice
        review = agentic_result.get('recommendation_review') or completion_review(
            agentic_result.get('run_dir'), agentic_result.get('artifacts'))
        review_message = review.get('completion_notice') or review_notice(review, review.get('panel_count'))
        if limitation:
            self._stream_line("The run finished with an execution limitation. I saved the available outputs.")
            self._write(f"Execution limitation: {limitation}\n")
        elif review_message:
            self._stream_line("The analysis and exports are saved.")
        else:
            self._stream_line("The run is complete. I saved the outputs and wrapped everything into a clean run folder.")
        if review_message:
            self._write(review_message + "\n")
        run_dir = str(agentic_result.get("run_dir") or "").strip()
        if run_dir:
            self._write(f"Run folder: {run_dir}\n")
        artifacts = agentic_result.get("artifacts") if isinstance(agentic_result.get("artifacts"), dict) else {}
        report_md = str(artifacts.get("report_md") or "").strip()
        report_html = str(artifacts.get("report_html") or "").strip()
        if report_md:
            self._write(f"Report: {report_md}\n")
        if report_html:
            self._write(f"HTML summary: {report_html}\n")

    def show_failure(self, agentic_result: Dict[str, Any], captured_text: str = "") -> None:
        self.stop_spinner(clear=True)
        from aso_agents.recommendation_status import unfulfilled_panel_notice
        notice = unfulfilled_panel_notice(agentic_result)
        self._stream_line(notice or "The run stopped before completion.")
        error = agentic_result.get("error")
        error_text = ""
        if isinstance(error, dict):
            error_text = str(error.get("message") or error.get("kind") or error).strip()
        else:
            error_text = str(error or "").strip()
        if notice:
            integrity = agentic_result["integrity"]
            artifacts = agentic_result.get("artifacts")
            if integrity.get("report_exists") is True and isinstance(artifacts, dict):
                for key, label in (("report_md", "Report"), ("report_html", "HTML summary")):
                    if integrity.get(key + "_exists") is True and artifacts.get(key):
                        self._write(f"{label}: {artifacts[key]}\n")
        elif error_text:
            self._write(f"Reason: {error_text}\n")
        highlights = _captured_log_highlights(captured_text)
        if highlights:
            self._write("Recent low-level warnings:\n")
            for line in highlights:
                self._write(f"- {line}\n")
        run_dir = str(agentic_result.get("run_dir") or "").strip()
        if run_dir:
            self._write(f"Run folder: {run_dir}\n")
        state_path = str(agentic_result.get("state_path") or "").strip()
        if state_path:
            self._write(f"State file: {state_path}\n")
        decision_log_path = str(agentic_result.get("decision_log_path") or "").strip()
        if decision_log_path:
            self._write(f"Decision log: {decision_log_path}\n")

    def show_out_of_scope(self, agentic_result: Dict[str, Any]) -> None:
        self.stop_spinner(clear=True)
        self._stream_line("This is outside ASO design, evaluation, or analysis, so I closed intake instead of asking again.")
        reason = str(agentic_result.get("reason") or "").strip()
        if reason:
            self._write(f"Reason: {reason}\n")


async def _prompt_user_for_answers(questions: List[str]) -> List[str]:
    answers: List[str] = []
    for idx, q in enumerate(questions, 1):
        prompt = f"\nClarification question {idx}/{len(questions)}:\n{q}\nYour answer: "
        try:
            ans = await asyncio.to_thread(input, prompt)
        except Exception:
            ans = ""
        answers.append((ans or "").strip())
    return answers


def _normalize_prompt_items(raw_items: Any) -> List[str]:
    if isinstance(raw_items, str):
        text = raw_items.strip()
        if text.startswith("[") or text.startswith("{"):
            try:
                parsed = json.loads(text)
                raw_items = parsed
            except Exception:
                pass
    if isinstance(raw_items, dict):
        for key in ("items", "questions", "suggested_answers", "values"):
            candidate = raw_items.get(key)
            if isinstance(candidate, (list, str)):
                raw_items = candidate
                break
    if isinstance(raw_items, list):
        normalized: List[str] = []
        for item in raw_items:
            if isinstance(item, str):
                parsed_item = item
                text = item.strip()
                if text.startswith("[") or text.startswith("{"):
                    try:
                        parsed_item = json.loads(text)
                    except Exception:
                        parsed_item = item
                if isinstance(parsed_item, dict):
                    for key in ("text", "value", "label", "question", "answer"):
                        candidate = str(parsed_item.get(key) or "").strip()
                        if candidate:
                            normalized.append(candidate)
                            break
                    else:
                        dumped = json.dumps(parsed_item, ensure_ascii=False).strip()
                        if dumped:
                            normalized.append(dumped)
                else:
                    text = str(parsed_item).strip()
                    if text:
                        normalized.append(text)
            else:
                text = str(item).strip()
                if text:
                    normalized.append(text)
        return normalized
    if isinstance(raw_items, str):
        text = raw_items.strip()
        if not text:
            return []
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) > 1:
            normalized: List[str] = []
            for line in lines:
                cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
                if cleaned:
                    normalized.append(cleaned)
            return normalized
        return [text]
    return []


def _agentic_progress_signature(state_path: Optional[str]) -> Optional[Tuple[Any, ...]]:
    from aso_agents.pipeline_tools import _agentic_progress_signature as _impl

    return _impl(state_path)


def _render_clarification_history(qa_history: List[Dict[str, str]]) -> str:
    history_lines = []
    for pair in qa_history:
        request_effect = str(pair.get("request_effect") or "").strip().lower()
        effect_line = (
            f"\nRequest effect: {request_effect}"
            if request_effect in {"augment", "replace", "close"}
            else ""
        )
        history_lines.append(
            f"Q: {pair.get('question')}\nA: {pair.get('answer')}{effect_line}"
        )
    return "\n".join(history_lines) or "(none)"


def _default_goal_intake_clarification_answer(question: Any, user_request: str) -> str:
    question_text = str(question or "").strip()
    if not question_text:
        return ""
    lowered = question_text.lower()
    if "target context" not in lowered:
        return ""
    if not any(token in lowered for token in ("tissue", "cell type", "disease", "model", "no specific")):
        return ""
    request_lower = str(user_request or "").lower()
    if "mouse" in request_lower:
        species_label = "mouse"
    elif "human" in request_lower:
        species_label = "human"
    else:
        species_label = "requested-species"
    return f"No specific tissue/cell/model context; use general {species_label} baseline context."


def _partition_defaultable_goal_intake_questions(
    questions: List[str],
    user_request: str,
) -> Tuple[List[Dict[str, str]], List[str]]:
    defaulted: List[Dict[str, str]] = []
    unresolved: List[str] = []
    for question in questions:
        answer = _default_goal_intake_clarification_answer(question, user_request)
        if answer:
            defaulted.append({"question": question, "answer": answer})
        else:
            unresolved.append(question)
    return defaulted, unresolved


def _prompt_yes_no(question: str, default: bool = True) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    while True:
        response = input(question + suffix).strip().lower()
        if not response:
            return default
        if response in {"y", "yes"}:
            return True
        if response in {"n", "no"}:
            return False
        print("Please answer with 'y' or 'n'.")
