"""Parse command-line options and run the workflow with caller callbacks."""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import services, terminal
from .terminal import _agentic_progress_signature, _normalize_prompt_items
from aso_agents.llm_provider import provider_credential_help


def main(*, argv=None, clarification_resolver=None, result_callback=None, event_callback=None) -> None:
    """Run the public CLI, optionally using a host's human-input and result sinks.

    Embedders use this same controller lifecycle rather than constructing a
    separate planner loop. A resolver receives the displayed questions and their
    context, and returns one explicit answer per question; it cannot change the
    request or select a different sequence on the user's behalf.
    """
    # Importing saved-report helpers is an offline operation. Check the arguments
    # for this invocation, including when another program calls main().
    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(arg in {"-h", "--help"} for arg in argv) and not services.provider_credentials_available():
        raise SystemExit(
            f"{provider_credential_help()} Configure the selected provider before running goal intake."
        )
    parser = argparse.ArgumentParser(description="Run the MODAL-ASO pipeline controller.")
    parser.add_argument(
        "--mode",
        dest="mode",
        choices=["agentic"],
        default="agentic",
        help="Execution mode for the controller-agent runtime.",
    )
    parser.add_argument(
        "--skip-router",
        dest="skip_router",
        action="store_true",
        help="Skip running the splice strategy router stage.",
    )
    parser.add_argument(
        "--skip-shortlist",
        action="store_true",
        help="Skip model-based shortlist review; retain candidate analysis, reports and an unreviewed provisional panel.",
    )
    parser.add_argument(
        "--router-max-steps",
        dest="router_max_steps",
        type=int,
        default=25,
        help="Override the maximum tool-calling steps for the splice strategy router (default 25).",
    )
    parser.add_argument(
        "--router-log-tool-calls",
        dest="router_log_tool_calls",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--router-debug-dir",
        dest="router_debug_dir",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--router-print-summary",
        dest="router_print_summary",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--skip-ensembl-check",
        dest="skip_ensembl_check",
        action="store_true",
        help="Skip Ensembl REST connectivity probe (faster startup; failures will surface later).",
    )
    parser.add_argument(
        "--agentic-state-path",
        dest="agentic_state_path",
        default=None,
        help="Resume an existing agentic run by state path (run_state.json).",
    )
    parser.add_argument(
        "--agentic-answers-json",
        dest="agentic_answers_json",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--agentic-answer-summary",
        dest="agentic_answer_summary",
        default="",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--agentic-max-steps",
        dest="agentic_max_steps",
        type=int,
        default=120,
        help="Maximum controller tool-calling steps per agentic pass (default 120).",
    )
    parser.add_argument(
        "--raw-cli",
        dest="raw_cli",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--no-stream-ui",
        dest="no_stream_ui",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("request", nargs="*", help="Free-text ASO design request")
    args = parser.parse_args(argv)

    from aso_agents.runtime_binaries import ensure_run_runtime

    runtime_status = ensure_run_runtime()
    if str(runtime_status.get("status") or "").strip().lower() != "ok":
        raise SystemExit(
            str(
                runtime_status.get("message")
                or "Bowtie 1, Snakemake, and steric tiling CLI tools are required before a design run."
            )
        )

    router_max_steps = args.router_max_steps or 25
    if router_max_steps < 1:
        router_max_steps = 1
    router_log_tool_calls = bool(args.router_log_tool_calls)
    router_debug_dir_arg = args.router_debug_dir.strip() if args.router_debug_dir else None
    skip_router = bool(args.skip_router)
    router_print_summary = bool(args.router_print_summary)
    skip_ensembl_check = bool(args.skip_ensembl_check)
    agentic_state_path = args.agentic_state_path.strip() if args.agentic_state_path else None
    agentic_answers_json = args.agentic_answers_json
    agentic_answer_summary = str(args.agentic_answer_summary or "").strip()
    agentic_max_steps = args.agentic_max_steps or 120
    raw_cli = bool(args.raw_cli)
    no_stream_ui = bool(args.no_stream_ui)
    if agentic_max_steps < 1:
        agentic_max_steps = 1
    mode = str(args.mode or "agentic").strip().lower()

    if mode == "agentic":
        if agentic_answers_json and not agentic_state_path:
            raise SystemExit("--agentic-answers-json requires --agentic-state-path.")

        clarification_answers: Optional[List[Dict[str, Any]]] = None
        if agentic_answers_json:
            try:
                parsed_answers = json.loads(agentic_answers_json)
            except Exception as exc:
                raise SystemExit(f"Invalid --agentic-answers-json payload: {exc}")
            normalized_answers: List[Dict[str, Any]] = []
            if isinstance(parsed_answers, list):
                iterable = parsed_answers
            elif isinstance(parsed_answers, dict):
                if isinstance(parsed_answers.get("answers"), list):
                    iterable = parsed_answers.get("answers") or []
                else:
                    iterable = [{"question": str(k), "answer": str(v)} for k, v in parsed_answers.items()]
            else:
                raise SystemExit("Invalid --agentic-answers-json payload: expected list or object.")
            for item in iterable:
                if not isinstance(item, dict):
                    continue
                question = str(item.get("question") or "").strip()
                answer = str(item.get("answer") or "").strip()
                if not question and not answer:
                    continue
                normalized_answers.append({"question": question, "answer": answer})
            if not normalized_answers:
                raise SystemExit("Invalid --agentic-answers-json payload: no usable answers found.")
            clarification_answers = normalized_answers

        existing_state_path_resolved: Optional[str] = None
        if agentic_state_path:
            state_path_obj = Path(agentic_state_path).expanduser()
            if not state_path_obj.is_absolute():
                state_path_obj = (Path.cwd() / state_path_obj).resolve()
            if not state_path_obj.exists():
                raise SystemExit(f"Agentic state path not found: {state_path_obj}")
            existing_state_path_resolved = str(state_path_obj)

        user_request = " ".join(args.request).strip()
        if not user_request and not existing_state_path_resolved:
            user_request = input("Enter your ASO design request: ").strip()
            if not user_request:
                raise SystemExit("No request provided.")
        if not user_request and existing_state_path_resolved:
            try:
                payload = json.loads(Path(existing_state_path_resolved).read_text(encoding="utf-8"))
            except Exception as exc:
                raise SystemExit(f"Failed to read existing agentic state: {exc}")
            user_request = str(payload.get("request") or "").strip()
            if not user_request:
                raise SystemExit("Existing agentic state is missing request text.")

        from aso_agents.agentic_runner import run_agentic_pipeline
        from aso_agents.review_limits import pipeline_window, run_allowance
        from aso_agents.runtime_warnings import warning_handler

        allowance = run_allowance()
        current_state_path = existing_state_path_resolved
        pending_answers = clarification_answers
        pending_summary = agentic_answer_summary
        agentic_result: Dict[str, Any] = {}
        pretty_cli = bool(sys.stdout.isatty()) and not raw_cli
        narrator = terminal._CliNarrator(
            stream=sys.stdout,
            enable_stream=(pretty_cli or event_callback is not None) and not raw_cli and not no_stream_ui,
            enable_spinner=pretty_cli,
            allow_model_install=not raw_cli,
        )
        def on_event(event):
            if event_callback is not None:
                response = event_callback(event)
                if event.get('type') == 'model_installation':
                    return response is True
            return narrator.on_runner_event(event)
        if pretty_cli:
            narrator.intro(resuming=bool(existing_state_path_resolved))
        controller_pass_limit = max(64, int(agentic_max_steps) * 4)
        controller_passes = 0
        controller_stall_limit = 3
        controller_stalled_passes = 0
        last_progress_signature = _agentic_progress_signature(current_state_path)
        captured_cli_logs: List[str] = []
        from aso_agents.clarification_identity import clarification_round_key

        answered_rounds = set()
        while controller_passes < controller_pass_limit:
            if pending_answers and agentic_result.get("status") == "needs_user_input":
                signature = clarification_round_key(agentic_result, pending_answers)
                if signature in answered_rounds:
                    agentic_result = dict(agentic_result, stop_reason="repeated_clarification_answer",
                                          progress="The same answer left this choice unresolved. "
                                                   "Resume with a different answer or a specific reference.")
                    if pretty_cli:
                        print(agentic_result["progress"])
                    break
                answered_rounds.add(signature)
            controller_passes += 1
            if pretty_cli:
                stdout_buffer = io.StringIO()
                stderr_buffer = io.StringIO()
                with (
                    contextlib.redirect_stdout(stdout_buffer),
                    contextlib.redirect_stderr(stderr_buffer),
                    pipeline_window(allowance),
                    warning_handler(on_event),
                    narrator._progress.running("Preparing the next step"),
                ):
                    agentic_result = run_agentic_pipeline(
                        user_request=user_request,
                        skip_router=skip_router,
                        skip_shortlist=args.skip_shortlist,
                        skip_ensembl_check=skip_ensembl_check,
                        router_max_steps=router_max_steps,
                        router_log_tool_calls=router_log_tool_calls,
                        router_debug_dir=router_debug_dir_arg,
                        router_print_summary=router_print_summary,
                        existing_state_path=current_state_path,
                        clarification_answers=pending_answers,
                        clarification_answer_summary=pending_summary,
                        max_steps=agentic_max_steps,
                        event_callback=on_event,
                    )
                captured_text = stdout_buffer.getvalue() + stderr_buffer.getvalue()
                if captured_text.strip():
                    captured_cli_logs.append(captured_text)
            else:
                with (
                    pipeline_window(allowance),
                    warning_handler(on_event),
                    narrator._progress.running("Preparing the next step"),
                ):
                    agentic_result = run_agentic_pipeline(
                        user_request=user_request,
                        skip_router=skip_router,
                        skip_shortlist=args.skip_shortlist,
                        skip_ensembl_check=skip_ensembl_check,
                        router_max_steps=router_max_steps,
                        router_log_tool_calls=router_log_tool_calls,
                        router_debug_dir=router_debug_dir_arg,
                        router_print_summary=router_print_summary,
                        existing_state_path=current_state_path,
                        clarification_answers=pending_answers,
                        clarification_answer_summary=pending_summary,
                        max_steps=agentic_max_steps,
                        event_callback=on_event,
                    )
            status = str(agentic_result.get("status") or "").strip().lower()
            if status == "in_progress":
                state_path_for_resume = agentic_result.get("state_path")
                if isinstance(state_path_for_resume, str) and state_path_for_resume.strip():
                    current_state_path = state_path_for_resume.strip()
                    progress_signature = _agentic_progress_signature(current_state_path)
                    if progress_signature is not None and progress_signature == last_progress_signature:
                        controller_stalled_passes += 1
                    else:
                        controller_stalled_passes = 0
                        last_progress_signature = progress_signature
                    if controller_stalled_passes >= controller_stall_limit:
                        break
                    pending_answers = None
                    pending_summary = ""
                    continue
                break
            if status != "needs_user_input":
                break

            state_path_for_resume = agentic_result.get("state_path")
            if not isinstance(state_path_for_resume, str) or not state_path_for_resume.strip():
                break

            raw_questions = agentic_result.get("pending_questions")
            if not isinstance(raw_questions, list):
                raw_questions = []
            questions = [str(q).strip() for q in raw_questions if str(q).strip()]
            if not questions:
                break

            planning = agentic_result.get("planning") if isinstance(agentic_result.get("planning"), dict) else {}
            clarification_request = (
                planning.get("clarification_request")
                if isinstance(planning, dict) and isinstance(planning.get("clarification_request"), dict)
                else {}
            )
            reason = str(clarification_request.get("reason") or "").strip()
            context = str(clarification_request.get("context") or "").strip()
            why_this_matters = str(clarification_request.get("why_this_matters") or "").strip()
            recommendation = str(clarification_request.get("recommendation") or "").strip()
            suggested_answers = _normalize_prompt_items(clarification_request.get("suggested_answers"))
            if clarification_resolver is not None:
                resolved_answers = clarification_resolver(
                    questions=list(questions),
                    context=dict(clarification_request),
                )
                if resolved_answers is None:
                    current_state_path = state_path_for_resume.strip()
                    break
                if not isinstance(resolved_answers, list) or len(resolved_answers) != len(questions):
                    raise ValueError("The clarification resolver must answer every displayed question explicitly.")
                normalized_answers = []
                for index, (question, item) in enumerate(zip(questions, resolved_answers)):
                    if not isinstance(item, dict) or item.get("question") != question or not isinstance(item.get("answer"), str):
                        raise ValueError("Clarification answers must preserve the displayed question and contain answer text.")
                    suggested = suggested_answers[index] if index < len(suggested_answers) else ""
                    normalized_answers.append({"question": question, "answer": item["answer"].strip() or suggested})
                current_state_path = state_path_for_resume.strip()
                pending_answers = normalized_answers
                pending_summary = "Interactive clarification answers captured from the user."
                continue
            if pretty_cli:
                narrator.show_clarification(
                    questions=questions,
                    reason=reason,
                    context=context,
                    why_this_matters=why_this_matters,
                    recommendation=recommendation,
                    active_question_index=1,
                    show_intro=True,
                )
            else:
                print("\n[agent] Clarification needed to continue:")
                if reason:
                    print(f"Reason: {reason}")
                if context:
                    print(f"Context: {context}")
                if why_this_matters:
                    print(f"Why this matters: {why_this_matters}")
                if recommendation:
                    print(f"Recommendation: {recommendation}")
            interactive_answers: List[Dict[str, str]] = []
            input_unavailable = False
            for idx, question in enumerate(questions, start=1):
                suggested = suggested_answers[idx - 1] if idx - 1 < len(suggested_answers) else ""
                try:
                    if pretty_cli:
                        if idx > 1:
                            narrator.show_clarification(
                                questions=questions,
                                active_question_index=idx,
                                show_intro=False,
                            )
                        if suggested:
                            answer = input(f"Answer {idx}/{len(questions)} (press Enter to accept: {suggested}): ").strip()
                        else:
                            answer = input(f"Answer {idx}/{len(questions)}: ").strip()
                    else:
                        prompt_lines = [f"\nClarification question {idx}/{len(questions)}:", question]
                        if suggested:
                            prompt_lines.append(f"Suggested answer: {suggested}")
                            prompt_lines.append("Your answer (press Enter to accept suggested)")
                        else:
                            prompt_lines.append("Your answer")
                        answer = input("\n".join(prompt_lines) + ": ").strip()
                except EOFError:
                    input_unavailable = True
                    if pretty_cli:
                        narrator._write("No clarification answer was available on stdin; pausing the run.\n")
                    else:
                        print("\n[agent] No clarification answer was available on stdin; pausing the run.")
                    break
                if not answer and suggested:
                    answer = suggested
                interactive_answers.append({"question": question, "answer": answer})

            if input_unavailable:
                current_state_path = state_path_for_resume.strip()
                break
            current_state_path = state_path_for_resume.strip()
            pending_answers = interactive_answers
            pending_summary = "Interactive clarification answers captured from the user."
            continue

        if str(agentic_result.get("status") or "").strip().lower() == "in_progress":
            agentic_result = dict(agentic_result)
            agentic_result["status"] = "fatal"
            if controller_stalled_passes >= controller_stall_limit:
                agentic_result["error"] = {
                    "kind": "controller_stalled_no_progress",
                    "message": f"Controller remained in_progress without state progress for {controller_stall_limit} consecutive passes.",
                    "controller_stall_limit": controller_stall_limit,
                }
            else:
                agentic_result["error"] = {
                    "kind": "controller_pass_limit_exceeded",
                    "message": f"Controller remained in_progress after {controller_pass_limit} passes.",
                    "controller_pass_limit": controller_pass_limit,
                }
        final_captured_text = "\n".join(captured_cli_logs)
        if pretty_cli:
            final_status = str(agentic_result.get("status") or "").strip().lower()
            if final_status == "run_complete":
                narrator.show_completion(agentic_result)
            elif final_status == "needs_user_input":
                pending_questions = agentic_result.get("pending_questions")
                if not isinstance(pending_questions, list):
                    pending_questions = []
                planning = agentic_result.get("planning") if isinstance(agentic_result.get("planning"), dict) else {}
                clarification_request = (
                    planning.get("clarification_request")
                    if isinstance(planning, dict) and isinstance(planning.get("clarification_request"), dict)
                    else {}
                )
                narrator.show_clarification(
                    questions=[str(q).strip() for q in pending_questions if str(q).strip()],
                    reason=str(clarification_request.get("reason") or "").strip(),
                    context=str(clarification_request.get("context") or "").strip(),
                    why_this_matters=str(clarification_request.get("why_this_matters") or "").strip(),
                    recommendation=str(clarification_request.get("recommendation") or "").strip(),
                )
            elif final_status == "out_of_scope":
                narrator.show_out_of_scope(agentic_result)
            elif final_status == "interrupted":
                detail = agentic_result["interruption"]
                prefix = "" if detail.get("kind") == "review_pause" else "Model request interrupted. "
                print(prefix + detail["message"])
                print("Resume with --agentic-state-path " + json.dumps(agentic_result["state_path"]))
            elif final_status in {"fatal", "failed", "error"}:
                narrator.show_failure(agentic_result, captured_text=final_captured_text)
        else:
            print(f"AGENTIC_RUN_RESULT: {json.dumps(agentic_result, ensure_ascii=False)}")
            run_dir = agentic_result.get("run_dir")
            if isinstance(run_dir, str) and run_dir.strip():
                print(f"GOAL_INTAKE_RUN_DIR: {run_dir}")
            if str(agentic_result.get("status") or "").strip().lower() == "out_of_scope":
                print("[agent] This request is outside ASO intake; closed instead of asking again.")
        status = str(agentic_result.get("status") or "").strip().lower()
        if result_callback is not None:
            result_callback(dict(agentic_result))
        if status == "interrupted":
            raise SystemExit(75)
        if status in {"fatal", "failed", "error"}:
            raise SystemExit(1)
        return
