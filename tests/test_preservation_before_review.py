"""Screen forbidden primary actions before requesting reviews. Keep all mandatory checks."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

import run_goal_intake as runtime
from aso_agents import pipeline_tools as pipeline, safeguard_review as review
from test_preservation_measurement_scope import fixture

from aso_agents.pipeline import checkpoints as pipeline_checkpoints
from aso_agents.pipeline import jobs as pipeline_jobs
from aso_agents.pipeline import route_planning as pipeline_route_planning
from aso_agents.pipeline import route_sites as pipeline_route_sites
from aso_agents.pipeline import routing as pipeline_routing
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import state as pipeline_state
from aso_agents.pipeline import tiling as pipeline_tiling


def setup_plan(monkeypatch, tmp_path, modes):
    goal = fixture()
    sites = [{'site': site, 'position': pos, 'chrom': 'chr8', 'strand': '+',
              'delta_direction': direction} for site, pos, direction in modes]
    goal['splice_site_plan'] = deepcopy(sites)
    goal['splice_strategy_analysis'] = {'analysis': {'test': True}}
    goal['safeguard_selection_audit'] = {'stale': True}
    scores = tmp_path / 'scores.json'
    scores.write_text(json.dumps({'rows': [{
        'delta_names': 'acceptor@201,donor@230,donor@250',
        'delta_deletion': '-.1,-.1,-.3', 'delta_replacement': '-.2,-.2,-.3'}]}))
    goal['tiling_results'] = {'scored_tiles_path': str(scores)}
    entries = [dict(site, label=runtime._canonical_site_label(site),
                    decision_direction=site['delta_direction']) for site in sites]
    batches, rankings = [], []

    def rank(**kwargs):
        rankings.append([(s['label'], s['decision_direction']) for s in kwargs['routing_entries']])
        return {'ranked_entries': kwargs['routing_entries']}

    def decide(payload, traces=None):
        cases = payload['cases']
        batches.extend(cases)
        return {'decisions': [dict(case_id=c['case_id'], candidate_label=c['candidate_label'],
                              policy='keep_explicit' if c['locked'] else 'protect_both',
                              increase_role='uncertain', decrease_role='uncertain',
                              rationale='Keep both directions bounded.') for c in cases]}

    monkeypatch.setattr(pipeline_route_planning, '_routing_target_entries', lambda *args, **kw: entries)
    monkeypatch.setattr(pipeline_route_planning, '_rank_routing_entries_with_llm', rank)
    monkeypatch.setattr(review, '_review_batch', decide)
    return goal, scores, batches, rankings


@pytest.mark.parametrize('legacy', [True, False])
def test_no_provider_work_when_every_primary_conflicts(tmp_path, monkeypatch, legacy):
    goal, scores, batches, rankings = setup_plan(monkeypatch, tmp_path, [
        ('acceptor', 201, 'decrease'), ('donor', 230, 'decrease'), ('acceptor', 201, 'decrease')])
    before = deepcopy(goal['splice_site_plan'])
    if legacy:
        result = runtime._run_splice_strategy_routing(goal, str(tmp_path / 'legacy'))
    else:
        result = pipeline._build_atomic_routing_plan(structured_goal=goal, scored_path=str(scores),
                                                     run_dir=str(tmp_path / 'atomic'), flags={})
    assert batches == rankings == []
    assert result['error'] == 'router_no_directional_targets'
    assert 'preserv' in result['message'].lower() and '2' in result['message']
    assert 'planner_plan' not in result
    assert goal['splice_site_plan'] == before
    assert goal['safeguard_selection_audit']['model_review']['status'] == 'not_needed'
    assert [r['label'] for r in result['excluded_preservation_routes']] == ['acceptor@201', 'donor@230']
    assert all(r['reference_evidence'] for r in result['excluded_preservation_routes'])
    assert [r['label'] for r in result['route_audits']['routes']] == ['acceptor@201', 'donor@230']
    for row in result['route_audits']['routes']:
        assert row['recommendation_status'] == 'not_recommended'
        assert row['row_count'] == 1 and Path(row['path']).is_file()


@pytest.mark.parametrize('direction,position', [('decrease', 250), ('increase', 230)])
def test_exclusions_apply_to_an_action_not_all_uses_of_a_label(monkeypatch, tmp_path, direction, position):
    goal, scores, batches, rankings = setup_plan(monkeypatch, tmp_path, [
        ('acceptor', 201, 'decrease'), ('donor', 230, 'decrease'), ('donor', position, direction)])
    result = pipeline._build_atomic_routing_plan(structured_goal=goal, scored_path=str(scores),
                                                run_dir=str(tmp_path / 'atomic'), flags={})
    label = f'donor@{position}'
    assert rankings == [[(label, direction)]]
    assert {c['primary_label'] for c in batches} == {label}
    assert any(c['candidate_label'] == 'acceptor@201' and c['locked'] for c in batches)
    plan = result['planner_plan']
    assert len(plan['steps']) == 1
    args = plan['steps'][0]['args']
    assert (args['primary_label'], args['primary_direction']) == (label, direction)
    required = [c for c in json.loads(args['safeguards_json']) if c.get('required')]
    assert {c['label'] for c in required} >= {'acceptor@201', 'donor@230'}
    assert len(plan['excluded_preservation_routes']) == 2
    assert plan['safeguard_selection_audit']['model_review']['status'] == 'completed'


@pytest.mark.parametrize("cause", ["ranking", "limit", "failure"])
def test_review_is_scoped_to_planned_primaries_without_dropping_checks(monkeypatch, tmp_path, cause):
    goal, scores, batches, _ = setup_plan(monkeypatch, tmp_path, [
        ("acceptor", 201, "increase"), ("donor", 230, "increase"), ("donor", 250, "increase")])

    def rank(*, structured_goal, routing_entries, **kwargs):
        assert not batches and "safeguard_selection_audit" not in structured_goal
        assert len(routing_entries) == 3
        if cause == "failure":
            return {"error": "ranking_error"}
        first, second, third = routing_entries
        ranked = [None, {}, third, third, second]
        if cause == "limit":
            ranked.append(first)
        return {"ranked_entries": ranked}

    monkeypatch.setattr(pipeline_route_planning, "_rank_routing_entries_with_llm", rank)
    result = pipeline._build_atomic_routing_plan(
        structured_goal=goal, scored_path=str(scores), run_dir=str(tmp_path),
        flags={"router_max_steps": 2 if cause == "limit" else 10})
    if cause == "failure":
        assert result["error"] == "ranking_error" and not batches
        assert "safeguard_selection_audit" not in goal
        return
    plan = result["planner_plan"]
    assert [step["args"]["primary_label"] for step in plan["steps"]] == ["donor@250", "donor@230"]
    assert {c["primary_label"] for c in batches} == {"donor@250", "donor@230"}
    assert {r["label"] for r in plan["route_audits"]["routes"]} == {"acceptor@201"}
    for step in plan["steps"]:
        guards = json.loads(step["args"]["safeguards_json"])
        assert any(item["label"] == "acceptor@201" and item["required"] for item in guards)
    assert plan["safeguard_selection_audit"]["model_review"]["status"] == "completed"


def test_unbound_preservation_does_not_remove_a_route(monkeypatch, tmp_path):
    goal, scores, batches, rankings = setup_plan(monkeypatch, tmp_path, [('acceptor', 201, 'decrease')])
    goal['preservation_targets'] = [dict(isoform_label='unknown', transcript_id='NOT_IN_REFERENCE',
                                        action='preserve', preservation_target_type='isoform')]
    plan = pipeline._build_atomic_routing_plan(structured_goal=goal, scored_path=str(scores),
                                              run_dir=str(tmp_path / 'atomic'), flags={})['planner_plan']
    assert rankings == [[('acceptor@201', 'decrease')]]
    assert not plan['excluded_preservation_routes']


@pytest.mark.parametrize('mixed', [False, True])
def test_controller_and_user_see_the_exclusion_with_other_work_intact(monkeypatch, tmp_path, mixed):
    from aso_agents import html_report
    from aso_agents.preservation import preservation_conflict_message

    note = preservation_conflict_message(2)
    goal, final, results = {}, {}, {}
    context = {'structured_goal': goal, 'final_payload': final, 'payload': {}}
    old = {'skipped': True, 'reason': 'old', 'preservation_conflicts': ['Old explanation']}
    for item in (goal, final):
        item.update(strategy_routing_skipped=old,
                    strategy_routing_plan={'preservation_conflicts': ['Stale plan']})
    jobs = [{'job_id': 'a', 'label': 'First request'}]
    if mixed:
        jobs.append({'job_id': 'b', 'label': 'Second request'})
    for job in jobs:
        scores = tmp_path / (job['job_id'] + '.json')
        scores.write_text('{"rows":[]}')
        results[job['job_id']] = {'scored_tiles_path': str(scores)}

    def planning(**kw):
        if kw['plan_label'] == 'b':
            return {'planner_plan': {'steps': [{'tool': 'ok'}]}, 'total_steps': 1}
        return {'error': 'router_no_directional_targets', 'message': note,
                'route_audits': {'routes': [{'label': 'one'}, {'label': 'two'}]},
                'excluded_preservation_routes': [{'label': 'one'}, {'label': 'two'}]}

    monkeypatch.setattr(pipeline_stage, '_prepare_execution_stage', lambda **kw: {
        'status': 'ok', 'state': {}, 'run_dir': str(tmp_path), 'force_stage': True})
    monkeypatch.setattr(pipeline_stage, '_resolve_run_splice_router', lambda _: True)
    monkeypatch.setattr(pipeline_tiling, '_load_goal_context_from_run_dir', lambda _: context)
    monkeypatch.setattr(pipeline_jobs, '_ensure_design_results_map', lambda **kw: results)
    monkeypatch.setattr(pipeline_jobs, '_steric_jobs_requiring_splice_router', lambda *args: jobs)
    monkeypatch.setattr(pipeline_route_sites, '_goal_for_routing_job', lambda **kw: {})
    monkeypatch.setattr(pipeline_routing, '_build_atomic_routing_plan', planning)
    monkeypatch.setattr(pipeline_stage, '_artifact_markers_for_run', lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline_state, '_discover_core_artifacts', lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline_checkpoints, '_save_goal_payload', lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline_state, '_save_state', lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline_state, '_mark_last_tool', lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline_state, '_event', lambda *args, **kwargs: {})
    reply = pipeline.tool_build_routing_plan(state_path=str(tmp_path / 'state.json'))
    assert note in json.dumps(reply)
    decision = results['a']['strategy_routing']
    assert decision['message'] == note and decision['skipped']
    assert len(decision['route_audits']['routes']) == len(decision['excluded_preservation_routes']) == 2
    if mixed:
        assert reply['total_jobs'] == reply['total_steps'] == 1
        assert 'strategy_routing_skipped' not in goal and 'strategy_routing_skipped' not in final
    else:
        assert reply['skipped'] and reply['reason'] == 'router_no_directional_targets'
        assert 'strategy_routing_plan' not in goal and 'strategy_routing_plan' not in final
    manifest = pipeline._build_report_payload_manifest(structured_goal=goal, final_payload=final)
    warnings = html_report._collect_alerts({}, manifest, goal, final)
    assert len(warnings) == 1
    assert 'First request' in warnings[0] and note in warnings[0]
    assert 'Second request' not in warnings[0]
    from aso_agents.report_explainer import render_report_markdown
    for view in (manifest, {**manifest, 'tiling': {'count': 1}}):
        markdown = render_report_markdown({}, view)
        assert markdown.count(warnings[0]) == 1
    payload = html_report.build_goal_intake_html_payload(
        run_dir=str(tmp_path), core_payload={}, report_manifest=manifest, structured_goal=goal,
        final_payload=final, qa_history=[], report_markdown=markdown, report_explainer={})
    assert payload['overview']['alerts'] == warnings
    html = html_report.render_goal_intake_html(payload)
    visible = html.split('id="quick-overview-alerts">', 1)[1].split('</div>', 1)[0]
    assert visible.count(warnings[0]) == 1
