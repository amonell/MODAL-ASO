"""Expose report preparation, writing, export and persistence actions."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

from . import (
    answers as caller_answers, checkpoints as checkpoint_store, clarifications as clarification_rules,
    report_payload as report_builder, runtime as runtime_services, stage as stage_control,
    state as run_state, tasks as task_results,
)
from agents import function_tool
from aso_agents.report_explainer import render_report_markdown, report_explainer_is_valid
from aso_agents.run_layout import write_layout_manifest


def _request_exon_identity_clarification(state_path, run_dir, payload, structured_goal, final_payload, exc):
    from ..exon_identity_clarification import pending_ordinal_choice
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    # Register the execution blocker before deriving the next action. Otherwise
    # a generic intake question can replace this question and its restart stage.
    state = run_state._load_state(state_path)
    state["pending_exon_ordinal_choice"] = pending_ordinal_choice(exc)
    state['pending_questions'] = list(exc.questions)
    state['status'] = 'needs_user_input'
    state['phase'] = 'awaiting_clarification'
    request = {
        'kind': 'goal_intake', 'restart_stage': 'intake', 'questions': exc.questions, 'reason': exc.reason,
        'context': exc.context,
        'why_this_matters': 'The location determines which sequences MODAL-ASO evaluates.',
        'recommendation': 'Specify the transcript and exon number, or the genomic coordinates and assembly.',
    }
    task_results._apply_clarification_request_to_state(state, request)
    run_state._save_state(state_path, state, snapshot_reason='exon_identity_clarification_pending')
    request['clarification_kind'] = request.pop('kind')
    return caller_answers._record_clarification(state_path=state_path, from_execution=True, **request)


def _prepare_exon_identity_for_execution(state_path, run_dir, payload, structured_goal, final_payload):
    from ..exon_nomenclature_context import prepare_goal_exon_nomenclature
    from ..exon_identity_clarification import ExonIdentityClarification, require_resolved_exon_identities
    prepare_goal_exon_nomenclature(structured_goal)
    try:
        require_resolved_exon_identities(structured_goal)
    except ExonIdentityClarification as exc:
        return _request_exon_identity_clarification(state_path, run_dir, payload, structured_goal, final_payload, exc)
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return None


@function_tool
def tool_build_report_payload(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic report tool: build normalized report payload from current run outputs."""
    from aso_agents import pipeline_tools as pipeline_api
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_build_report_payload",
        stage_name="report",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="report",
        invalidation_default_summary="Report payload rerun requested; downstream outputs invalidated.",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    context = pipeline_api._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    clarification = _prepare_exon_identity_for_execution(state_path, run_dir, payload, structured_goal, final_payload)
    if clarification:
        return clarification
    if (state.get("flags") or {}).get("skip_shortlist") is True:
        final_payload.setdefault("execution_options", {})["skip_shortlist"] = True
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    existing_payload = final_payload.get("report_payload") if isinstance(final_payload.get("report_payload"), dict) else {}
    generated_artifacts = pipeline_api._emit_v2_generated_design_artifacts(run_dir, review_recommendations=True,
                                                           retry_recommendations=force_stage)
    if generated_artifacts:
        pipeline_api._publish_generated_artifacts(structured_goal, final_payload, generated_artifacts)
    report_payload = report_builder._build_report_payload_manifest(
        structured_goal=structured_goal,
        final_payload=final_payload,
        run_dir=run_dir,
    )
    payload_changed = bool(generated_artifacts)
    effective_constraints = report_payload.get("parameter_constraints")
    if isinstance(effective_constraints, dict):
        if final_payload.get("parameter_constraints") != effective_constraints:
            final_payload["parameter_constraints"] = deepcopy(effective_constraints)
            payload_changed = True
        if structured_goal.get("parameter_constraints") != effective_constraints:
            structured_goal["parameter_constraints"] = deepcopy(effective_constraints)
            payload_changed = True
    if existing_payload != report_payload or payload_changed:
        final_payload["report_payload"] = report_payload
        final_payload["report_payload_built_at"] = run_state._timestamp()
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    if existing_payload and not force_stage and "steric_jobs" in report_payload and "gapmer_jobs" in report_payload:
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_build_report_payload",
            run_dir=run_dir,
            status="report_payload_ready",
            phase="report_payload_ready",
            snapshot_reason="tool_report_payload_idempotent",
            message="Report payload already exists; skipping rerun.",
            extra={"report_payload_summary": report_builder._report_payload_tool_summary(report_payload)},
        )

    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_build_report_payload",
        status="report_payload_ready",
        phase="report_payload_ready",
        message="Report payload constructed.",
        snapshot_reason="tool_report_payload_complete",
        extra={"report_payload_summary": report_builder._report_payload_tool_summary(report_payload)},
    )


@function_tool
def tool_write_markdown_report(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic report tool: render and persist report markdown from report payload."""
    from aso_agents import pipeline_tools as pipeline_api
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_write_markdown_report",
        stage_name="report",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="report",
        invalidation_default_summary="Markdown report rerun requested; downstream outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    report_md_path = run_state._run_path(run_dir, "report.md")
    report_explainer_path = run_state._run_path(run_dir, "report_explainer.json")
    if report_md_path.exists() and report_explainer_path.exists() and not force_stage:
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_write_markdown_report",
            run_dir=run_dir,
            status="report_markdown_ready",
            phase="report_markdown_ready",
            snapshot_reason="tool_markdown_report_idempotent",
            message="Markdown report already exists; skipping rerun.",
            extra={"report_md": str(report_md_path), "report_explainer": str(report_explainer_path)},
        )

    context = pipeline_api._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    if (state.get("flags") or {}).get("skip_shortlist") is True:
        final_payload.setdefault("execution_options", {})["skip_shortlist"] = True
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    generated_artifacts = pipeline_api._emit_v2_generated_design_artifacts(run_dir, review_recommendations=True)
    if generated_artifacts:
        pipeline_api._publish_generated_artifacts(structured_goal, final_payload, generated_artifacts)
    report_payload = report_builder._build_report_payload_manifest(
        structured_goal=structured_goal,
        final_payload=final_payload,
        run_dir=run_dir,
    )
    existing_payload = final_payload.get("report_payload") if isinstance(final_payload.get("report_payload"), dict) else {}
    payload_changed = bool(generated_artifacts)
    effective_constraints = report_payload.get("parameter_constraints")
    if isinstance(effective_constraints, dict):
        if final_payload.get("parameter_constraints") != effective_constraints:
            final_payload["parameter_constraints"] = deepcopy(effective_constraints)
            payload_changed = True
        if structured_goal.get("parameter_constraints") != effective_constraints:
            structured_goal["parameter_constraints"] = deepcopy(effective_constraints)
            payload_changed = True
    if existing_payload != report_payload or payload_changed:
        final_payload["report_payload"] = report_payload
        final_payload["report_payload_built_at"] = run_state._timestamp()
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    if not report_payload:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_write_markdown_report",
            stage_name="report",
            phase="tool_markdown_report_failed",
            error_kind="tool_markdown_report_failed",
            error_message="report_payload_missing",
            details={"run_dir": run_dir},
        )
    explainer_result = report_builder._generate_report_explainer(
        run_dir=run_dir,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
        report_payload=report_payload,
    )
    explainer_payload = explainer_result.get("explainer") if isinstance(explainer_result.get("explainer"), dict) else {}
    if not report_explainer_is_valid(explainer_payload):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_write_markdown_report",
            stage_name="report",
            phase="tool_markdown_report_failed",
            error_kind="tool_markdown_report_failed",
            error_message=explainer_result.get("generation_error") or "report_explainer_unavailable",
            details={"run_dir": run_dir},
        )
    try:
        run_state._write_json(report_explainer_path, explainer_payload)
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_write_markdown_report",
            stage_name="report",
            phase="tool_markdown_report_failed",
            error_kind="tool_markdown_report_failed",
            error_message=f"report_explainer_write_failed: {exc}",
            details={"run_dir": run_dir, "report_explainer": str(report_explainer_path)},
        )

    from ..expression_report import with_expression_coverage
    markdown_text = with_expression_coverage(
        render_report_markdown(explainer_payload, report_payload, structured_goal).strip(),
        structured_goal,
        final_payload,
    )
    request_envelope = payload.get("request_envelope") if isinstance(payload, dict) else None
    final_outputs = request_envelope.get("final_outputs") if isinstance(request_envelope, dict) else None
    # A separately requested output may select, filter or reorder the native
    # candidate set. Presenting the native panel as another "final" panel in
    # report.md can contradict the actual delivered CSV/report. The native
    # evidence remains in artifacts/candidates; the requested deliverables
    # determine the final panel after their own source-bound validation.
    separately_requested_panel = any(
        isinstance(item, dict)
        and str(item.get("path") or "").lower().endswith((".csv", ".tsv"))
        and not item.get("source_artifact")
        for item in final_outputs or []
    )
    panel_path = generated_artifacts.get("design_panel_md") if isinstance(generated_artifacts, dict) else None
    if separately_requested_panel:
        markdown_text += (
            "\n\n## Final deliverables\n\nThe separately requested output files "
            "define the delivered panel. The native design-stage candidate "
            "set is retained under `artifacts/candidates/` as intermediate "
            "evidence; its rows and ordering are not the final requested selection."
        )
    elif panel_path and Path(panel_path).is_file():
        # The generic design report may summarize a search pool. A requested
        # report must also identify the actual selected physical molecules.
        # Carry the complete native selected-panel evidence into the named
        # report. Truncating at the selection section loses the source-backed
        # placement, chemistry and off-target scope that the CSV preserves.
        from ..report_presentation import read_markdown_fragment
        panel = read_markdown_fragment(panel_path, run_dir).strip()
        if panel:
            panel = panel.replace("# Candidate panel", "## Selected physical panel", 1)
            markdown_text += "\n\n" + panel
    panel_csv = generated_artifacts.get("design_panel_csv") if isinstance(generated_artifacts, dict) else None
    shortlist_path = generated_artifacts.get("recommended_shortlist_md") if isinstance(generated_artifacts, dict) else None
    if shortlist_path and Path(shortlist_path).is_file() and not separately_requested_panel:
        from ..report_presentation import append_shortlist_section
        markdown_text = append_shortlist_section(markdown_text, shortlist_path, run_dir)
    if panel_csv and not separately_requested_panel:
        from ..design_delivery import translation_start_panel_evidence
        start_evidence = translation_start_panel_evidence(structured_goal, panel_csv)
        if start_evidence:
            markdown_text += "\n\n" + start_evidence.strip()
    from ..oligoai import markdown_section
    oligoai_markdown = markdown_section(generated_artifacts.get("oligoai_evaluation") or {}, report_dir=run_dir)
    if oligoai_markdown:
        markdown_text += "\n\n" + oligoai_markdown
    from ..report_presentation import append_requested_downloads
    markdown_text = append_requested_downloads(markdown_text, run_dir)
    if not markdown_text:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_write_markdown_report",
            stage_name="report",
            phase="tool_markdown_report_failed",
            error_kind="tool_markdown_report_failed",
            error_message="markdown_generation_empty",
            details={"run_dir": run_dir},
        )
    try:
        report_md_path.write_text(markdown_text + "\n", encoding="utf-8")
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_write_markdown_report",
            stage_name="report",
            phase="tool_markdown_report_failed",
            error_kind="tool_markdown_report_failed",
            error_message=f"report_md_write_failed: {exc}",
            details={"run_dir": run_dir, "report_md": str(report_md_path)},
        )

    final_payload["report_md_path"] = str(report_md_path)
    final_payload["report_explainer_path"] = str(report_explainer_path)
    structured_goal["report_md_path"] = str(report_md_path)
    structured_goal["report_explainer_path"] = str(report_explainer_path)
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_write_markdown_report",
        status="report_markdown_ready",
        phase="report_markdown_ready",
        message="Markdown report generated.",
        snapshot_reason="tool_markdown_report_complete",
        extra={"report_md": str(report_md_path), "report_explainer": str(report_explainer_path)},
    )


@function_tool
def tool_write_aux_exports(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic report tool: generate HTML and auxiliary exports (Excel/GenBank)."""
    from aso_agents import pipeline_tools as pipeline_api
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_write_aux_exports",
        stage_name="report",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="report",
        invalidation_default_summary="Auxiliary export rerun requested; downstream outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    html_path = run_state._run_path(run_dir, "report.html")
    report_explainer_path = run_state._run_path(run_dir, "report_explainer.json")
    if html_path.exists() and report_explainer_path.exists() and not force_stage:
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_write_aux_exports",
            run_dir=run_dir,
            status="report_exports_ready",
            phase="report_exports_ready",
            snapshot_reason="tool_aux_exports_idempotent",
            message="HTML/auxiliary exports already exist; skipping rerun.",
            extra={"report_html": str(html_path), "report_explainer": str(report_explainer_path)},
        )

    context = pipeline_api._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    runtime = runtime_services._goal_runtime_module()

    excel_outputs: Dict[str, str] = {}
    write_excel = getattr(runtime, "_write_excel_for_results", None)
    if callable(write_excel):
        tiling_excel = write_excel(final_payload.get("tiling_results"))
        gapmer_excel = write_excel(final_payload.get("gapmer_tiling_results"))
        if isinstance(tiling_excel, dict):
            excel_outputs.update(tiling_excel)
        if isinstance(gapmer_excel, dict):
            excel_outputs.update(gapmer_excel)
    if excel_outputs:
        final_payload["excel_outputs"] = excel_outputs

    # Non-router steric and gapmer runs do not have a strategy summary. Emit
    # their canonical generated candidate set before GenBank export so the
    # exporter can consume it during this stage rather than only after the
    # later persistence stage.
    generated_artifacts = pipeline_api._emit_v2_generated_design_artifacts(run_dir)
    if generated_artifacts:
        pipeline_api._publish_generated_artifacts(structured_goal, final_payload, generated_artifacts)
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    genbank_export_path = None
    export_genbank = getattr(runtime, "_auto_export_genbank", None)
    if callable(export_genbank):
        try:
            genbank_path_obj = export_genbank(run_dir)
            if genbank_path_obj is not None:
                genbank_export_path = str(genbank_path_obj)
        except Exception:
            genbank_export_path = None

    generate_html = getattr(runtime, "_generate_goal_intake_html_report", None)
    html_export_path = ""
    if callable(generate_html):
        try:
            generated = generate_html(run_dir, structured_goal if isinstance(structured_goal, dict) else None)
            if isinstance(generated, str) and generated.strip():
                html_export_path = generated.strip()
        except Exception as exc:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_write_aux_exports",
                stage_name="report",
                phase="tool_aux_exports_failed",
                error_kind="tool_aux_exports_failed",
                error_message=f"html_report_generation_failed: {exc}",
                details={"run_dir": run_dir},
            )
    if not html_export_path and html_path.exists():
        html_export_path = str(html_path)
    if not html_export_path or not Path(html_export_path).exists():
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_write_aux_exports",
            stage_name="report",
            phase="tool_aux_exports_failed",
            error_kind="tool_aux_exports_failed",
            error_message="html_report_missing",
            details={"run_dir": run_dir},
        )

    final_payload["report_html_path"] = html_export_path
    final_payload["report_aux_exports"] = {
        "report_html_path": html_export_path,
        "report_explainer_path": str(report_explainer_path) if report_explainer_path.exists() else "",
        "excel_outputs": excel_outputs,
        "genbank_export_path": genbank_export_path,
    }
    structured_goal["report_html_path"] = html_export_path
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_write_aux_exports",
        status="report_exports_ready",
        phase="report_exports_ready",
        message="HTML and auxiliary exports generated.",
        snapshot_reason="tool_aux_exports_complete",
        extra={"report_html": html_export_path, "excel_outputs": excel_outputs, "genbank_export_path": genbank_export_path},
    )


@function_tool
def tool_persist_run_outputs(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic report tool: persist canonical run artifacts back to run directory."""
    from aso_agents import pipeline_tools as pipeline_api
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_persist_run_outputs",
        stage_name="report",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="report",
        invalidation_default_summary="Output persistence rerun requested; downstream outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    context = pipeline_api._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    report_md_path = run_state._run_path(run_dir, "report.md")
    report_html_path = run_state._run_path(run_dir, "report.html")
    if not report_md_path.exists() or not report_html_path.exists():
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_persist_run_outputs",
            stage_name="report",
            phase="tool_persist_outputs_failed",
            error_kind="tool_persist_outputs_failed",
            error_message="report_artifacts_missing",
            details={
                "run_dir": run_dir,
                "report_md_exists": report_md_path.exists(),
                "report_html_exists": report_html_path.exists(),
            },
        )

    runtime = runtime_services._goal_runtime_module()
    persist_outputs = getattr(runtime, "_persist_outputs", None)
    if not callable(persist_outputs):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_persist_run_outputs",
            stage_name="report",
            phase="tool_persist_outputs_failed",
            error_kind="tool_persist_outputs_failed",
            error_message="persist_outputs_helper_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )

    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    request_text = str(state.get("request") or "")
    qa_history = clarification_rules._clarification_qa_history(state)
    try:
        persist_outputs(run_dir, request_text, final_payload, qa_history)
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_persist_run_outputs",
            stage_name="report",
            phase="tool_persist_outputs_failed",
            error_kind="tool_persist_outputs_failed",
            error_message=f"persist_outputs_failed: {exc}",
            details={"run_dir": run_dir},
        )

    # Native persistence normalizes and enriches a copy of the goal. Reload it
    # so later artifact publication cannot overwrite its exon-source evidence.
    persisted_context = pipeline_api._load_goal_context_from_run_dir(run_dir)
    payload = persisted_context['payload']
    structured_goal = persisted_context['structured_goal']
    final_payload = persisted_context['final_payload']
    generated_artifacts = pipeline_api._emit_v2_generated_design_artifacts(run_dir)
    if generated_artifacts:
        pipeline_api._publish_generated_artifacts(structured_goal, final_payload, generated_artifacts)
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    write_layout_manifest(run_dir)

    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_persist_run_outputs",
        status="report_ready",
        phase="report_ready",
        message="Run outputs persisted.",
        snapshot_reason="tool_persist_outputs_complete",
        extra={"report_md": str(report_md_path), "report_html": str(report_html_path), **generated_artifacts},
    )
