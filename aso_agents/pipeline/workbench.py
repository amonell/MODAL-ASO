"""Run clarification, contract review, response and analysis agents."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import (
    clarifications as clarification_rules, goal_audit, model_calls, planning_agents,
    repair as goal_repair,
)
from .review_agents import (
    child_clarification_resolution_agent, clarification_request_scope_agent,
    cross_species_ortholog_selection_agent, goal_unresolved_adjudication_agent,
    goal_validation_issue_localization_agent,
)
from agents import Runner
from aso_agents.async_utils import run_async_from_sync
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.request_workbench_agent import goal_contract_repair_agent
from aso_agents.sandbox_analysis_agent import sandbox_analysis_agent
from aso_agents.structured_outputs import GOAL_CONTRACT_REPAIR_OUTPUT_SCHEMA
from aso_agents.workbench_response_agent import workbench_response_agent


def _clarification_request_scope_schema(answer_count: int) -> Dict[str, Any]:
    bounded_count = max(0, int(answer_count))
    replacement_index_schema: Dict[str, Any] = {"type": ["integer", "null"]}
    if bounded_count:
        replacement_index_schema.update(
            {"minimum": 0, "maximum": bounded_count - 1}
        )
    return {
        "type": "object",
        "properties": {
            "decision": {
                "type": "string",
                "enum": [
                    "augment_current_request",
                    "replace_current_request",
                    "close_out_of_scope",
                ],
            },
            "replacement_answer_index": replacement_index_schema,
            "reason": {"type": "string", "minLength": 1},
        },
        "required": ["decision", "replacement_answer_index", "reason"],
        "additionalProperties": False,
    }


def _clarification_request_scope_contract_errors(
    payload: Dict[str, Any],
    *,
    answer_count: int,
    schema: Dict[str, Any],
) -> List[str]:
    errors = model_calls._json_schema_validation_errors(payload, schema)
    if errors:
        return errors
    decision = str(payload.get("decision") or "").strip().lower()
    index = payload.get("replacement_answer_index")
    if decision == "replace_current_request":
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= max(0, int(answer_count))
        ):
            errors.append(
                "replace_current_request requires one supplied replacement answer index"
            )
    elif index is not None:
        errors.append(
            "non-replacement clarification scope decisions require a null replacement index"
        )
    return errors


async def _run_clarification_request_scope_agent_once(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    answers = payload.get("answers") if isinstance(payload.get("answers"), list) else []
    schema = _clarification_request_scope_schema(len(answers))
    agent = planning_agents._agent_with_strict_output_schema(
        clarification_request_scope_agent,
        schema_name="aso_clarification_request_scope",
        schema=schema,
    )
    return await model_calls._run_schema_validated_agent_once(
        agent=agent,
        prompt=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        schema=schema,
        error_prefix="clarification_request_scope_agent",
        contract_validator=lambda result: _clarification_request_scope_contract_errors(
            result,
            answer_count=len(answers),
            schema=schema,
        ),
    )


async def _run_goal_unresolved_adjudication_agent_once(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    unresolved = payload.get("proposed_unresolved")
    item_count = len(unresolved) if isinstance(unresolved, list) else 0
    schema = model_calls._goal_unresolved_adjudication_schema(item_count)
    agent = planning_agents._agent_with_strict_output_schema(
        goal_unresolved_adjudication_agent,
        schema_name="aso_goal_unresolved_adjudication",
        schema=schema,
    )
    result = await model_calls._run_schema_validated_agent_once(
        agent=agent,
        prompt=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        schema=schema,
        error_prefix="goal_unresolved_adjudication_agent",
        contract_validator=lambda result: (
            model_calls._goal_unresolved_adjudication_contract_errors(
                result,
                item_count=item_count,
                schema=schema,
            )
        ),
    )
    if result.get("error"):
        return result
    # The model can correctly identify the required value yet label that fact
    # as a repair even when the envelope already contains it. Do not force a
    # mutation in that case. This resolves only this proposed clarification;
    # canonical and execution validators and every other audit finding remain
    # active. Genuine changes still go through the existing evidence-bound
    # repair protocol. Raw model responses stay unchanged in the trace.
    result = deepcopy(result)
    envelope = payload.get("current_request_envelope")
    for verdict in result.get("verdicts") or []:
        if verdict.get("disposition") != "repair_from_evidence":
            continue
        exists, current = goal_repair._json_pointer_value(
            envelope, goal_audit._json_pointer_tokens(verdict.get("canonical_path"))
        )
        expected = model_calls._goal_adjudication_evidence_value(verdict["evidence_value_json"])
        if exists and json.dumps(current, sort_keys=True, allow_nan=False) == json.dumps(
            expected, sort_keys=True, allow_nan=False
        ):
            verdict.update(disposition="nonblocking", canonical_path=None,
                           evidence_value_json=None)
    return result


async def _run_goal_validation_issue_localization_agent_once(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    issue_instances = (
        payload.get("validation_issue_instances")
        if isinstance(payload.get("validation_issue_instances"), list)
        else []
    )
    candidate_destinations = (
        payload.get("candidate_destinations")
        if isinstance(payload.get("candidate_destinations"), list)
        else []
    )
    schema = model_calls._goal_validation_issue_localization_schema(
        issue_instances,
        candidate_destinations,
    )
    agent = planning_agents._agent_with_strict_output_schema(
        goal_validation_issue_localization_agent,
        schema_name="aso_goal_validation_issue_localization",
        schema=schema,
        instruction_suffix=(
            "\nThis invocation contains "
            + str(len(issue_instances))
            + " issue(s). Emit exactly that many compact verdicts and stop."
        ),
    )
    return await model_calls._run_schema_validated_agent_once(
        agent=agent,
        prompt=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        schema=schema,
        error_prefix="goal_validation_issue_localization_agent",
        contract_validator=lambda result: (
            model_calls._goal_validation_issue_localization_contract_errors(
                result,
                issue_instances=issue_instances,
                candidate_destinations=candidate_destinations,
                schema=schema,
            )
        ),
    )


async def _run_goal_contract_repair_agent_once(prompt: str) -> Dict[str, Any]:
    return await model_calls._run_schema_validated_agent_once(
        agent=goal_contract_repair_agent,
        prompt=prompt,
        schema=GOAL_CONTRACT_REPAIR_OUTPUT_SCHEMA,
        error_prefix="goal_contract_repair_agent",
    )


async def _run_workbench_response_agent_once(payload: Dict[str, Any], *, artifact_dir=None, initial_drafts=None, initial_findings=None) -> Dict[str, Any]:
    from ..provider_recovery import propagate_worker_interruptions
    from ..response_context import evaluation_response_batches, merge_evaluation_responses
    if artifact_dir is not None:
        from ..response_artifacts import write_json, digest
        write_json(Path(artifact_dir) / ('response-input-' + digest(payload) + '.json'), payload)
    from ..response_artifacts import digest
    initial_drafts = initial_drafts or {}
    initial_findings = initial_findings or {}
    batches = evaluation_response_batches(payload)
    if len(batches) == 1:
        return await _run_workbench_response_batch_once(batches[0], artifact_dir=artifact_dir, initial_response=initial_drafts.get(digest(batches[0])), initial_findings=initial_findings.get(digest(batches[0])))
    def compose(batch):
        # Runner.run wraps synchronous I/O; independent report components share
        # API admission while retaining their own complete evidence and history.
        return asyncio.run(_run_workbench_response_batch_once(batch, artifact_dir=artifact_dir, initial_response=initial_drafts.get(digest(batch)), initial_findings=initial_findings.get(digest(batch))))
    results = await asyncio.gather(
        *[asyncio.to_thread(compose, batch) for batch in batches], return_exceptions=True,
    )
    propagate_worker_interruptions(results)
    errors = [result for result in results if isinstance(result, Exception)]
    if errors:
        raise RuntimeError('workbench_response_component_failed: ' + '; '.join(str(error) for error in errors))
    from ..response_assembly import review_assembled_response
    return await review_assembled_response(payload, merge_evaluation_responses(results, payload),
        artifact_dir=Path(artifact_dir) / 'assembly' if artifact_dir is not None else None)


async def _run_workbench_response_batch_once(payload: Dict[str, Any], *, artifact_dir=None, initial_response=None, initial_findings=None) -> Dict[str, Any]:
    from ..response_artifacts import ResponseArtifacts, evaluation_report_configuration
    archive = None
    if artifact_dir is not None:
        archive = ResponseArtifacts(artifact_dir, payload, evaluation_report_configuration())
    try:
        accepted = archive.accepted() if archive else None
        if accepted is not None:
            return accepted
        if archive and initial_response is None and not initial_findings:
            initial_response = archive.interrupted_draft()
        response = await _compose_workbench_response_batch(payload, archive=archive, initial_response=initial_response, initial_findings=initial_findings)
        if archive:
            archive.accept(response)
        return response
    except ProviderInterruption:
        raise
    except Exception as exc:
        if archive:
            archive.record('failure', {'exception_type': type(exc).__name__, 'message': str(exc)})
        raise


async def _compose_workbench_response_batch(payload: Dict[str, Any], *, archive=None, initial_response=None, initial_findings=None) -> Dict[str, Any]:
    from ..response_artifacts import preserve_interrupted_review
    from ..response_contracts import response_contract_errors
    from functools import partial
    from ..response_context import render_response_context as render_context
    render_response_context = partial(render_context, share_records=payload.get("task_type") == "evaluate_existing_aso_set")
    from ..response_delivery import (evaluation_delivery_schema, normalize_evaluation_delivery,
                                    normalize_panel_ranking_rationales,
                                    normalize_structured_assessment_markdown)
    from ..evaluation_response_audit import (
        question_audit_schema, question_audit_errors, question_findings,
        response_audit_schema, response_audit_contract_errors, response_audit_repair_findings,
        response_audit_receipt, apply_bound_narrative_patch, narrative_repair_schema, response_audit_context,
        orientation_audit_packets, panel_comparison_audit_packet, panel_comparison_finding_errors,
        chemical_position_audit_packets, filter_chemical_position_findings,
        correct_native_chemical_position_claims,
        splice_metric_audit_packet, splice_metric_finding_errors, filter_splice_metric_findings,
    )
    from ..workbench_response_agent import (question_role, evaluation_evidence_audit_agent,
                                           orientation_evidence_audit_agent,
                                           chemical_position_audit_agent,
                                           panel_comparison_audit_agent,
                                           splice_metric_audit_agent,
                                           evaluation_evidence_repair_agent)
    # A short explanation of a saved field can make factual claims in both
    # the summary and the body. Apply the existing source-bound repair loop.
    guided_question = (payload.get('task_type') == 'answer_question'
                       and bool(payload.get('installed_report_definitions')))
    composer = question_role(workbench_response_agent) if guided_question else workbench_response_agent
    reviewer = (question_role(evaluation_evidence_audit_agent, reviewing=True)
                if guided_question else evaluation_evidence_audit_agent)
    review_errors = question_audit_errors if guided_question else response_audit_contract_errors
    delivery_schema = evaluation_delivery_schema(payload)
    prompt = render_response_context({**payload, "output_schema": delivery_schema} if delivery_schema else payload)
    errors = []
    review_attempts = 0
    preceding_response = None
    bounded_repair_findings = []
    if initial_findings:
        if initial_response is None:
            raise ValueError('Saved review findings require their exact preceding draft.')
        preceding_response = deepcopy(initial_response)
        bounded_repair_findings = response_audit_repair_findings(
            {'findings': initial_findings}, preceding_response, payload)
        if archive:
            archive.record('retained-initial-draft', initial_response)
            archive.record('retained-unresolved-findings', bounded_repair_findings)
        prompt = render_response_context({
            'source': payload, 'preceding_response': preceding_response,
            'evidence_consistency_findings': bounded_repair_findings,
            'allowed_narrative_repair_paths': sorted({item['response_path'] for item in bounded_repair_findings}),
            'output_schema': narrative_repair_schema(bounded_repair_findings),
        })
    field_repairs = {}
    conservative_fields = set()
    rejected_focused_findings = 0
    rejected_metric_findings = 0
    serialization_attempts = 0
    attempt = -1
    while True:
        attempt += 1
        scoped = preceding_response is not None and bool(bounded_repair_findings)
        fallback_draft = None
        agent = composer
        if delivery_schema and not scoped:
            agent = planning_agents._agent_with_strict_output_schema(
                agent, schema_name="aso_observation_response", schema=delivery_schema)
        if scoped:
            paths = {item['response_path'] for item in bounded_repair_findings}
            exhausted = sorted(path for path in paths if field_repairs.get(path, 0) >= 3)
            if exhausted:
                if conservative_fields.intersection(exhausted):
                    raise RuntimeError('workbench_response_contract_failed: conservative narrative still contradicted: '
                                       + ', '.join(exhausted) + '; ' + '; '.join(errors))
                # Preserve the computational evidence and every accepted
                # sibling component. A repeatedly contradicted narrative is
                # withheld explicitly, then independently audited again;
                # it must never be returned as an unchecked success.
                fallback_findings = [item for item in bounded_repair_findings
                                     if item['response_path'] in exhausted]
                fallback_text = ('Assessment withheld for this narrative field because its interpretation '
                                 'could not be reconciled with the recorded evidence. Consult the structured '
                                 'per-molecule results and their declared measurement scope.')
                if guided_question:
                    fallback_text = ("Explanation withheld because the stated conclusion could not be "
                                     "verified against the supplied evidence.")
                fallback_draft = apply_bound_narrative_patch(
                    preceding_response,
                    {'corrections': {path: fallback_text for path in exhausted}},
                    fallback_findings, payload)
                # Markdown is a view of the structured assessments. Rebuild
                # it so a superseded claim cannot survive in that view.
                if not guided_question and isinstance(fallback_draft.get('markdown'), str):
                    fallback_draft['markdown'] = ''
                    fallback_draft = normalize_structured_assessment_markdown(fallback_draft)
                conservative_fields.update(exhausted)
                if archive:
                    archive.record(f'round-{attempt + 1}-conservative-narrative',
                                   {'paths': exhausted, 'response': fallback_draft})
                preceding_response = fallback_draft
                bounded_repair_findings = []
                scoped = False
            else:
                for path in paths:
                    field_repairs[path] = field_repairs.get(path, 0) + 1
                agent = planning_agents._agent_with_strict_output_schema(
                    evaluation_evidence_repair_agent, schema_name='aso_evidence_narrative_corrections',
                    schema=narrative_repair_schema(bounded_repair_findings))
        if archive and fallback_draft is None:
            archive.record(f'round-{attempt + 1}-request', {'agent': agent.name, 'prompt': prompt})
        if fallback_draft is not None:
            raw_output = json.dumps(fallback_draft, ensure_ascii=False)
        elif attempt == 0 and initial_response is not None and not scoped:
            raw_output = json.dumps(initial_response, ensure_ascii=False)
            if archive:
                archive.record('retained-initial-draft', initial_response)
        else:
            if not scoped:
                if serialization_attempts >= 3:
                    raise RuntimeError('workbench_response_contract_failed: ' + '; '.join(errors))
                serialization_attempts += 1
            result = await Runner.run(agent, input=prompt, max_steps=4)
            raw_output = result.final_output
        if archive:
            archive.record(f'round-{attempt + 1}-raw-response', {'final_output': raw_output})
        response, rejected_repair_candidate = None, None
        try:
            candidate = clarification_rules._parse_llm_json_object(raw_output, 'workbench_response_agent')
            rejected_repair_candidate = candidate
            response = (apply_bound_narrative_patch(preceding_response, candidate, bounded_repair_findings, payload)
                        if scoped else normalize_evaluation_delivery(candidate, payload))
            if not scoped:
                response = normalize_panel_ranking_rationales(response, payload)
            if not scoped and payload.get('task_type') != 'evaluate_existing_aso_set':
                response = normalize_structured_assessment_markdown(response)
            if archive and not scoped and response != candidate:
                archive.record(f'round-{attempt + 1}-delivery-normalization', response)
            if scoped and response == preceding_response:
                raise ValueError('The scoped correction did not change the reviewed narrative.')
            errors = response_contract_errors(response, payload)
        except (RuntimeError, ValueError) as exc:
            errors = [str(exc)]
        next_repair_findings = []
        if errors and scoped:
            response = deepcopy(preceding_response)
            next_repair_findings = bounded_repair_findings
        if not errors and (guided_question or payload.get('task_type') in {
            'evaluate_existing_aso_set', 'compare_aso_sets', 'build_composite_report',
        }):
            if payload.get('task_type') == 'evaluate_existing_aso_set':
                corrected, chemical_corrections = correct_native_chemical_position_claims(
                    payload, response)
                if chemical_corrections:
                    if archive:
                        archive.record(f'round-{attempt + 1}-native-chemical-correction', {
                            'before': response, 'after': corrected,
                            'corrections': chemical_corrections})
                    response = corrected
                    errors = response_contract_errors(response, payload)
                    if errors:
                        raise RuntimeError('Native chemical correction broke response contract: '
                                           + '; '.join(errors))
            review_attempts += 1
            audit_schema = (question_audit_schema(response, has_replies=bool(payload.get("clarification_history")))
                            if guided_question else response_audit_schema(response))
            audit_agent = planning_agents._agent_with_strict_output_schema(
                reviewer, schema_name='aso_evaluation_evidence_consistency', schema=audit_schema)
            audit_input = ({"source": payload, "draft_response": response} if guided_question
                           else response_audit_context(payload, response))
            audit_prompt = render_response_context(audit_input)
            if archive:
                archive.record(f'round-{attempt + 1}-audited-draft', response)
                archive.record(f'round-{attempt + 1}-audit-request', {'prompt': audit_prompt})
            with preserve_interrupted_review(archive, response,
                    first_pass=attempt == 0 and not scoped and not initial_findings):
                audit = await model_calls._run_schema_validated_agent_once(
                    agent=audit_agent, prompt=audit_prompt, schema=audit_schema,
                    error_prefix='evaluation_evidence_consistency_review',
                    contract_validator=lambda result: model_calls._json_schema_validation_errors(result, audit_schema)
                        or review_errors(result, response, payload),
                    attempt_observer=(lambda number, data: archive.record(f'round-{attempt + 1}-audit-call-{number}', data)) if archive else None,
                )
            if archive:
                archive.record(f'round-{attempt + 1}-audit', audit)
            if audit.get('error'):
                raise RuntimeError('evaluation_evidence_consistency_review_failed: ' + str(audit))
            if guided_question:
                audit = {**audit, "findings": question_findings(audit, response)}
            findings = response_audit_repair_findings(audit, response, payload)
            if guided_question and audit.get('reply_check') == 'needs_revision':
                # A changed interpretation can affect the entire calculation.
                # Use the bounded full-response retry, then review both fields again.
                errors = [
                    "Recalculate from the request and the latest applicable answers in clarification_history. "
                    "Use the supplied information directly in both fields. Do not ask for it again."
                ]
                errors.extend('Evidence consistency finding: ' + json.dumps(f, ensure_ascii=False) for f in findings)
            elif findings:
                next_repair_findings = findings
                errors = ['Evidence consistency finding: ' + json.dumps(finding, ensure_ascii=False) for finding in findings]
            else:
                orientation_packets = (orientation_audit_packets(payload, response)
                                       if not errors and payload.get('task_type') == 'evaluate_existing_aso_set' else [])
                for packet_index, packet in enumerate(orientation_packets, 1):
                    review_attempts += 1
                    focused_agent = planning_agents._agent_with_strict_output_schema(
                        orientation_evidence_audit_agent,
                        schema_name='aso_orientation_evidence_consistency', schema=audit_schema)
                    focused_prompt = json.dumps(packet, ensure_ascii=False)
                    if archive:
                        archive.record(f'round-{attempt + 1}-orientation-audit-request-{packet_index}',
                                       {'prompt': focused_prompt})
                    focused = await model_calls._run_schema_validated_agent_once(
                        agent=focused_agent, prompt=focused_prompt, schema=audit_schema,
                        error_prefix='orientation_evidence_consistency_review',
                        contract_validator=lambda result: model_calls._json_schema_validation_errors(result, audit_schema)
                            or response_audit_contract_errors(result, response, payload),
                        attempt_observer=(lambda number, data, packet_index=packet_index:
                            archive.record(f'round-{attempt + 1}-orientation-audit-{packet_index}-call-{number}', data))
                            if archive else None,
                    )
                    if archive:
                        archive.record(f'round-{attempt + 1}-orientation-audit-{packet_index}', focused)
                    if focused.get('error'):
                        raise RuntimeError('orientation_evidence_consistency_review_failed: ' + str(focused))
                    focused_findings = response_audit_repair_findings(focused, response, payload)
                    if focused_findings:
                        next_repair_findings = focused_findings
                        errors = ['Orientation evidence consistency finding: ' + json.dumps(
                            finding, ensure_ascii=False) for finding in focused_findings]
                        break
            metric_packet = splice_metric_audit_packet(payload, response) if not errors else None
            if metric_packet:
                review_attempts += 1
                metric_agent = planning_agents._agent_with_strict_output_schema(
                    splice_metric_audit_agent, schema_name='aso_splice_metric_identity', schema=audit_schema)
                if archive:
                    archive.record(f'round-{attempt + 1}-splice-metric-audit-request', metric_packet)
                metric_audit = await model_calls._run_schema_validated_agent_once(
                    agent=metric_agent, prompt=render_response_context(metric_packet), schema=audit_schema,
                    error_prefix='splice_metric_identity_review',
                    contract_validator=lambda result: model_calls._json_schema_validation_errors(result, audit_schema)
                        or splice_metric_finding_errors(result, response, payload),
                    attempt_observer=(lambda number, data: archive.record(
                        f'round-{attempt + 1}-splice-metric-audit-call-{number}', data)) if archive else None,
                )
                if archive:
                    archive.record(f'round-{attempt + 1}-splice-metric-audit', metric_audit)
                if metric_audit.get('error'):
                    raise RuntimeError('splice_metric_identity_review_failed: ' + str(metric_audit))
                admissible, rejected = filter_splice_metric_findings(metric_audit)
                rejected_metric_findings += len(rejected)
                if archive and rejected:
                    archive.record(f'round-{attempt + 1}-splice-metric-rejected-findings', rejected)
                metric_findings = response_audit_repair_findings({'findings': admissible}, response, payload)
                if metric_findings:
                    next_repair_findings = metric_findings
                    errors = ['Splice metric identity finding: ' + json.dumps(
                        finding, ensure_ascii=False) for finding in metric_findings]
            chemical_packets = (chemical_position_audit_packets(payload, response)
                                if not errors and payload.get('task_type') == 'evaluate_existing_aso_set' else [])
            for packet_index, packet in enumerate(chemical_packets, 1):
                review_attempts += 1
                focused_agent = planning_agents._agent_with_strict_output_schema(
                    chemical_position_audit_agent,
                    schema_name='aso_chemical_position_consistency', schema=audit_schema)
                if archive:
                    archive.record(f'round-{attempt + 1}-chemical-position-audit-request-{packet_index}', packet)
                focused = await model_calls._run_schema_validated_agent_once(
                    agent=focused_agent, prompt=json.dumps(packet, ensure_ascii=False), schema=audit_schema,
                    error_prefix='chemical_position_consistency_review',
                    contract_validator=lambda result: model_calls._json_schema_validation_errors(result, audit_schema)
                        or response_audit_contract_errors(result, response, payload),
                    attempt_observer=(lambda number, data, packet_index=packet_index:
                        archive.record(f'round-{attempt + 1}-chemical-position-audit-{packet_index}-call-{number}', data))
                        if archive else None,
                )
                if archive:
                    archive.record(f'round-{attempt + 1}-chemical-position-audit-{packet_index}', focused)
                if focused.get('error'):
                    raise RuntimeError('chemical_position_consistency_review_failed: ' + str(focused))
                admissible, rejected = filter_chemical_position_findings(focused, response, payload)
                rejected_focused_findings += len(rejected)
                if archive and rejected:
                    archive.record(f'round-{attempt + 1}-chemical-position-audit-{packet_index}-rejected-findings', rejected)
                focused_findings = response_audit_repair_findings(
                    {'findings': admissible}, response, payload)
                if focused_findings:
                    next_repair_findings = focused_findings
                    errors = ['Chemical position consistency finding: ' + json.dumps(
                        finding, ensure_ascii=False) for finding in focused_findings]
                    break
            panel_packet = (panel_comparison_audit_packet(payload, response)
                            if not errors and payload.get('task_type') == 'evaluate_existing_aso_set' else None)
            if panel_packet:
                review_attempts += 1
                panel_schema = response_audit_schema(response)
                panel_schema['properties']['findings']['items']['properties']['response_path']['enum'] = list(
                    panel_packet['draft_narrative_fields'])
                panel_agent = planning_agents._agent_with_strict_output_schema(
                    panel_comparison_audit_agent,
                    schema_name='aso_full_panel_comparison_consistency', schema=panel_schema)
                if archive:
                    archive.record(f'round-{attempt + 1}-panel-audit-request', {'packet': panel_packet})
                panel_audit = await model_calls._run_schema_validated_agent_once(
                    agent=panel_agent, prompt=render_response_context(panel_packet), schema=panel_schema,
                    error_prefix='full_panel_comparison_consistency_review',
                    contract_validator=lambda result: model_calls._json_schema_validation_errors(result, panel_schema)
                        or panel_comparison_finding_errors(result, response, payload),
                    attempt_observer=(lambda number, data: archive.record(
                        f'round-{attempt + 1}-panel-audit-call-{number}', data)) if archive else None,
                )
                if archive:
                    archive.record(f'round-{attempt + 1}-panel-audit', panel_audit)
                if panel_audit.get('error'):
                    raise RuntimeError('full_panel_comparison_consistency_review_failed: ' + str(panel_audit))
                panel_findings = response_audit_repair_findings(panel_audit, response, payload)
                if panel_findings:
                    next_repair_findings = panel_findings
                    errors = ['Full-panel comparison finding: ' + json.dumps(
                        finding, ensure_ascii=False) for finding in panel_findings]
            if not errors:
                response['native_consistency_review'] = response_audit_receipt(
                    response, payload, attempts=review_attempts, model=str(evaluation_evidence_audit_agent.model))
                if guided_question:
                    response['native_consistency_review']['conditions'] = audit['conditions']
                    if payload.get("clarification_history"):
                        response['native_consistency_review']['reply_check'] = audit['reply_check']
                response['native_consistency_review']['orientation_audit_packets'] = len(
                    orientation_packets if payload.get('task_type') == 'evaluate_existing_aso_set' else [])
                response['native_consistency_review']['chemical_position_audit_packets'] = len(chemical_packets)
                response['native_consistency_review']['chemical_position_findings_rejected_as_unverified'] = rejected_focused_findings
                response['native_consistency_review']['full_panel_comparison_audit'] = bool(panel_packet)
                response['native_consistency_review']['splice_metric_identity_audit'] = bool(metric_packet)
                response['native_consistency_review']['splice_metric_findings_rejected_outside_scope'] = rejected_metric_findings
                if conservative_fields:
                    response['native_consistency_review']['conservative_narrative_fields'] = sorted(conservative_fields)
        if errors and not scoped and all('Unknown evaluation measurement reference' in error for error in errors):
            from ..evaluation_evidence import unsupported_measurement_reference_findings
            citation_findings = unsupported_measurement_reference_findings(response, payload)
            if citation_findings:
                next_repair_findings = response_audit_repair_findings(
                    {'findings': citation_findings}, response, payload)
        if archive:
            archive.record(f'round-{attempt + 1}-validation', {'errors': errors, 'findings': next_repair_findings, 'field_repair_attempts': dict(field_repairs)})
        if not errors:
            return response
        preceding_response = response
        bounded_repair_findings = next_repair_findings
        correction = {
            'source': payload, 'contract_errors': errors,
            'preceding_response': response if response is not None else raw_output,
            'rejected_repair_candidate': rejected_repair_candidate,
            'evidence_consistency_findings': bounded_repair_findings,
            'allowed_narrative_repair_paths': sorted({finding['response_path'] for finding in bounded_repair_findings}),
        }
        if bounded_repair_findings:
            correction['output_schema'] = narrative_repair_schema(bounded_repair_findings)
        else:
            if delivery_schema:
                correction['output_schema'] = delivery_schema
            correction['instruction'] = 'Correct the listed errors in the preceding response. Preserve evidence, row identities and biological uncertainty. Return the complete response.'
        prompt = render_response_context(correction)


def _analysis_agent_prompt_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Remove identical serialized context from model-facing copies only."""
    context_keys = ("request_text", "task_request_text", "request_summary", "request_envelope")
    prompt = payload
    for container in ("declared_inputs", "request_envelope"):
        nested = payload.get(container)
        if not isinstance(nested, dict):
            continue
        repeated = {key for key in context_keys
                    if key != container and key in payload and key in nested
                    and json.dumps(payload[key], ensure_ascii=False)
                    == json.dumps(nested[key], ensure_ascii=False)}
        if repeated:
            prompt = {**prompt, container: {
                key: value for key, value in nested.items() if key not in repeated}}
    return prompt


async def _run_sandbox_analysis_agent_once(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = _analysis_agent_prompt_payload(payload)
    repair_context = payload.get("execution_repair")
    if isinstance(repair_context, dict) and repair_context.get("previous_code"):
        from ..analysis_repair import repair_schema, apply_program_repair
        from ..sandbox_analysis_agent import analysis_program_repair_agent
        code = repair_context["previous_code"]
        schema = repair_schema(code, repair_context.get("previous_plan") or {})
        agent = planning_agents._agent_with_strict_output_schema(
            analysis_program_repair_agent, schema_name="aso_analysis_program_repair", schema=schema)
        def validate(candidate):
            errors = model_calls._json_schema_validation_errors(candidate, schema)
            if errors:
                return errors
            try:
                apply_program_repair(repair_context.get("previous_plan") or {}, code, candidate)
            except (ValueError, SyntaxError) as exc:
                return [str(exc)]
            return []
        # Numbered source_lines provide the program once. Keep the full original
        # plan locally for hash validation and application of the returned edits.
        prompt_repair = {key: value for key, value in repair_context.items()
                         if key != "previous_code"}
        prompt_repair["previous_plan"] = {
            key: value for key, value in (repair_context.get("previous_plan") or {}).items()
            if key != "python_code"}
        repair = await model_calls._run_schema_validated_agent_once(
            agent=agent, prompt=json.dumps({**payload, "execution_repair": prompt_repair, "output_schema": schema,
                "source_lines": [{"line": index, "text": line} for index, line in enumerate(code.splitlines(), 1)]},
                ensure_ascii=False), schema=schema, error_prefix="analysis_program_repair",
            contract_validator=validate)
        if repair.get("error"):
            return {"python_code": "", "error": repair}
        return apply_program_repair(repair_context.get("previous_plan") or {}, code, repair)
    from ..sandbox_analysis_agent import design_workbook_analysis_agent
    from ..runtime_warnings import request_check
    agent = design_workbook_analysis_agent if payload.get("source_bound_design_workbooks") else sandbox_analysis_agent
    with request_check("analysis_program", retry=False):
        result = await Runner.run(
            agent,
            input=json.dumps(payload, ensure_ascii=False, indent=2),
            max_steps=4,
        )
    return clarification_rules._parse_llm_json_object(result.final_output, "sandbox_analysis_agent")


async def _run_child_clarification_resolution_agent_once(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = await Runner.run(
        child_clarification_resolution_agent,
        input=json.dumps(payload, ensure_ascii=False, indent=2),
        max_steps=4,
    )
    return clarification_rules._parse_llm_json_object(result.final_output, "child_clarification_resolution_agent")


async def _run_analysis_contract_review_agent_once(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = _analysis_agent_prompt_payload(payload)
    from ..analysis_review import review_schema
    from ..sandbox_analysis_agent import analysis_contract_review_agent
    schema = review_schema(payload["program"])
    agent = planning_agents._agent_with_strict_output_schema(
        analysis_contract_review_agent, schema_name="aso_analysis_contract_review", schema=schema)
    return await model_calls._run_schema_validated_agent_once(
        agent=agent, prompt=json.dumps(payload, ensure_ascii=False), schema=schema,
        error_prefix="analysis_contract_review")


async def _run_cross_species_ortholog_selection_agent_once(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = await Runner.run(
        cross_species_ortholog_selection_agent,
        input=json.dumps(payload, ensure_ascii=False, indent=2),
        max_steps=4,
    )
    return clarification_rules._parse_llm_json_object(result.final_output, "cross_species_ortholog_selection_agent")


def _run_child_clarification_resolution_sync(payload: Dict[str, Any]) -> Dict[str, Any]:
    return run_async_from_sync(
        lambda: _run_child_clarification_resolution_agent_once(payload)
    )


def _run_cross_species_ortholog_selection_sync(payload: Dict[str, Any]) -> Dict[str, Any]:
    return run_async_from_sync(
        lambda: _run_cross_species_ortholog_selection_agent_once(payload)
    )


def _normalize_child_clarification_resolution(
    resolution: Any,
    child_questions: List[str],
) -> List[Dict[str, str]]:
    questions = clarification_rules._normalize_questions_input(child_questions)
    if not isinstance(resolution, dict) or not questions:
        return []
    status = str(resolution.get("status") or "").strip().lower()
    if status not in {"resolved", "ready"}:
        return []
    raw_answers = resolution.get("answers")
    normalized = clarification_rules._normalize_clarification_answers(raw_answers, questions)
    answers_by_question: Dict[str, str] = {}
    ordered_answers: List[str] = []
    for item in normalized:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if answer:
            ordered_answers.append(answer)
        if question and answer:
            answers_by_question[question] = answer
    resolved: List[Dict[str, str]] = []
    for idx, question in enumerate(questions):
        answer = answers_by_question.get(question)
        if not answer and idx < len(ordered_answers):
            answer = ordered_answers[idx]
        if not answer:
            return []
        resolved.append({"question": question, "answer": answer})
    return resolved


def _resolve_child_clarification_from_inherited_context(
    *,
    parent_request: str,
    parent_qa_history: List[Dict[str, str]],
    task: Dict[str, Any],
    task_context: Dict[str, Any],
    child_questions: List[str],
    child_reason: str = "",
    child_context: str = "",
    direct_artifact_context: Optional[Dict[str, Any]] = None,
    completed_dependency_results: Optional[List[Dict[str, Any]]] = None,
    resolver: Optional[Any] = None,
) -> List[Dict[str, str]]:
    questions = clarification_rules._normalize_questions_input(child_questions)
    if not questions:
        return []
    task_id = str(task.get("task_id") or "") if isinstance(task, dict) else ""
    parent_qa_history = [item for item in parent_qa_history or [] if isinstance(item, dict)
                         and (not item.get("task_id") or item["task_id"] == task_id)]
    inherited_target_context = clarification_rules._target_context_from_clarification_answers(parent_qa_history)
    if inherited_target_context and all(clarification_rules._clarification_question_mentions_target_context(question) for question in questions):
        return [{"question": question, "answer": inherited_target_context} for question in questions]
    context = task_context if isinstance(task_context, dict) else {}
    structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    payload = {
        "parent_request": str(parent_request or "").strip(),
        "parent_clarification_history": deepcopy(parent_qa_history if isinstance(parent_qa_history, list) else []),
        "task": deepcopy(task if isinstance(task, dict) else {}),
        "task_context": deepcopy(context),
        "task_structured_goal": deepcopy(structured_goal),
        "direct_artifact_context": deepcopy(
            direct_artifact_context
            if isinstance(direct_artifact_context, dict)
            else {}
        ),
        "completed_dependency_results": deepcopy(
            completed_dependency_results
            if isinstance(completed_dependency_results, list)
            else []
        ),
        "child_questions": questions,
        "child_reason": str(child_reason or "").strip(),
        "child_context": str(child_context or "").strip(),
    }
    try:
        resolution = resolver(payload) if callable(resolver) else _run_child_clarification_resolution_sync(payload)
    except Exception:
        return []
    return _normalize_child_clarification_resolution(resolution, questions)
