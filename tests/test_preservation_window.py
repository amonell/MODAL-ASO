"""Report impossible combinations of prediction windows without weakening any requirement."""
from copy import deepcopy
from importlib import import_module
import json
from types import SimpleNamespace
import pytest
from aso_agents import pipeline_tools as pipeline, runtime_warnings
from aso_agents.preservation_window import (
    confirmed_window_messages,
    disjoint_windows,
    plan_conflicts,
    record_warnings,
)
from aso_agents.route_checks import RouteChecks

from aso_agents.pipeline import regions as pipeline_regions
from aso_agents.pipeline import route_sites as pipeline_route_sites
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import tiling as pipeline_tiling

splicing_agent = import_module("aso_agents.splicing_agent")


def sites(positions, strand="+"):
    refs, entries = {}, []
    for i, position in enumerate(positions):
        kind = "acceptor" if i % 2 else "donor"
        key = f"{kind}@{position}"
        point = {"chrom": "chr8", "strand": strand, "position": position}
        refs[key] = [{"site": kind, **point}]
        entries.append({"canonical_label": key, "site_kind": kind, kind: deepcopy(point)})
    return refs, entries


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("span", [3999, 4000, 4001, 6000])
def test_window_is_closed_at_both_boundaries(strand, span):
    refs, entries = sites([100, 100 + span], strand)
    before = deepcopy((refs, entries))
    result = disjoint_windows(refs, set(refs), entries, 2000)
    if span > 4000:
        assert result["span_bp"] == span and result["strand"] == strand
        assert result["witnesses"] == list(refs)
    else:
        assert result is None
    assert before == (refs, entries)


@pytest.mark.parametrize(
    "issue",
    [
        "ref",
        "duplicate",
        "strand",
        "chrom",
        "absent",
        "advisory",
        "ambiguous",
        "kind",
        "coordinate",
        "position",
    ],
)
def test_no_unsubstantiated_conflict_from_unrelated_or_unverified_positions(issue):
    refs, entries = sites([100, 8000])
    required = set(refs)
    last = "acceptor@8000"
    if issue == "ref":
        refs[last] = []
    if issue == "duplicate":
        refs[last].append({**refs[last][0], "chrom": "chr9"})
    if issue == "absent":
        entries.pop()
    if issue == "advisory":
        required.remove(last)
    if issue == "strand":
        entries[1]["acceptor"]["strand"] = refs[last][0]["strand"] = "-"
    if issue == "chrom":
        entries[1]["acceptor"]["chrom"] = refs[last][0]["chrom"] = "chr9"
    if issue == "ambiguous":
        entries.append({**entries[1], "site_kind": None})
    if issue == "kind":
        entries[1]["site_kind"] = "donor"
    if issue == "coordinate":
        entries[1]["acceptor"]["position"] = refs[last][0]["position"] = 8010
    if issue == "position":
        entries[1]["acceptor"]["position"] = None
    assert disjoint_windows(refs, required, entries, 2000) is None


def fixture():
    refs, entries = sites([101, 401, 8101, 8301])
    goal = {
        "species": "human",
        "preservation_targets": [{"action": "preserve"}],
        "intent": "splice_modulation",
        "steric_bed": {"rows": [{"chrom": "chr8"}]},
    }

    def resolve(local, plan):
        return refs, set(plan)

    runtime = SimpleNamespace(
        _build_splice_sites_for_eval=lambda *a, **k: entries, _routing_preservation_context=resolve
    )
    jobs = [
        {"job_id": str(i + 1), "allow_full_copy": True, "run_splice_router": True, "labels": labels}
        for i, labels in enumerate([list(refs)[:2], list(refs)[2:], list(refs)])
    ]
    return (
        goal,
        jobs,
        dict(
            scope_job=lambda structured_goal, job: job,
            effective_plan=lambda job: job["labels"],
            runtime=runtime,
        ),
    )


def test_per_job_radius_comes_from_actual_evaluator(monkeypatch):
    goal, jobs, kw = fixture()
    copy = deepcopy((goal, jobs))
    (conflict,) = plan_conflicts(goal, jobs, **kw)
    assert conflict["job_id"] == "3" and conflict["job_number"] == 3
    assert conflict["span_bp"] == 8200
    assert plan_conflicts(goal, jobs[:2], **kw) == []
    monkeypatch.setattr(splicing_agent, "SPLICE_EVAL_NEARBY_SITE_RADIUS_BP", 4100)
    assert plan_conflicts(goal, jobs, **kw) == []
    assert copy == (goal, jobs)


def test_other_backends_and_unprotected_plans_do_not_inherit_human_midpoint_policy(monkeypatch):
    goal, jobs, kw = fixture()
    assert plan_conflicts({**goal, "preservation_targets": []}, jobs, **kw) == []
    monkeypatch.setattr(
        splicing_agent, "resolve_splice_eval_backend", lambda _: {"backend": "openspliceai"}
    )
    assert plan_conflicts(goal, jobs, **kw) == []


def test_current_job_warns_before_work_and_refreshes_obsolete_warning(tmp_path, monkeypatch):
    goal, jobs, kw = fixture()
    payload = {"steric_design_jobs": jobs}
    assert pipeline._steric_jobs_requiring_splice_router(payload, goal) == jobs
    assert len(plan_conflicts(goal, jobs, **kw)) == 1
    before = deepcopy((goal, payload))
    events = []
    monkeypatch.setattr(
        pipeline_stage,
        "_prepare_execution_stage",
        lambda **kw: {"status": "ok", "run_dir": str(tmp_path), "state": {}},
    )
    monkeypatch.setattr(pipeline_stage, "_artifact_markers_for_run", lambda root: {})
    monkeypatch.setattr(
        pipeline_tiling,
        "_load_goal_context_from_run_dir",
        lambda root: {"structured_goal": goal, "payload": {}, "final_payload": payload},
    )
    monkeypatch.setattr(pipeline_tiling, "_materialize_atomic_homopolymer_constraints", lambda **kw: None)
    monkeypatch.setattr(pipeline_route_sites, "_goal_for_routing_job", kw["scope_job"])
    monkeypatch.setattr(pipeline_route_sites, "_effective_routing_splice_site_plan", kw["effective_plan"])
    monkeypatch.setattr(pipeline_runtime, "_goal_runtime_module", lambda: kw["runtime"])
    path = tmp_path / "artifacts/design/preservation_windows.json"

    class ReachedTiling(Exception):
        pass

    def preparing(**kwargs):
        (event,) = events
        assert event["type"] == "warning" and "8,200 bases apart" in event["message"]
        (conflict,) = json.loads(path.read_bytes())["conflicts"]
        assert conflict["job_id"] == "3" and len(conflict["required_sites"]) == 4
        raise ReachedTiling

    monkeypatch.setattr(pipeline_regions, "_emit_steric_group_tiling_configs", preparing)
    with runtime_warnings.warning_handler(events.append), pytest.raises(ReachedTiling):
        pipeline.tool_run_steric_tiling(state_path="state.json")
    assert before == (goal, payload)
    record_warnings(tmp_path, [])
    assert json.loads(path.read_bytes())["conflicts"] == []


def reported():
    goal, jobs, kw = fixture()
    (plan,) = plan_conflicts(goal, jobs, **kw)
    plan["message"] = "Unverified prior message"
    record = {"stage": "before_tiling", "conflicts": [plan]}
    guards = [{"label": label, "required": True} for label in plan["required_sites"]]
    tally = RouteChecks()
    for i in range(2):
        tally.check_required(
            [
                {
                    **g,
                    "measurement_count": 0 if g["label"] == plan["witnesses"][i] else 2,
                    "passes": None if g["label"] == plan["witnesses"][i] else True,
                }
                for g in guards
            ]
        )
    route = {
        "job_id": "3",
        "count": 0,
        "rank": 1,
        "goal_label": "example",
        "threshold_pass_count": 0,
        "threshold_checks": tally.result(),
        "safeguards_applied": guards,
    }
    return record, {"goals": [route]}


@pytest.mark.parametrize(
    "issue",
    [
        "other-job",
        "bad-count",
        "method",
        "radius",
        "status",
        "wrong-witness",
        "missing",
        "other-check",
        "nonrequired",
        "positive",
        "stage",
        "invalid-label",
        "no-record",
        "different-span",
        "wrong-site",
    ],
)
def test_stale_conflicting_or_incomplete_receipts_cannot_explain_results(issue):
    record, summary = reported()
    plan = record["conflicts"][0]
    route = summary["goals"][0]
    counts = route["threshold_checks"]
    if issue == "other-job":
        route["job_id"] = "1"
    if issue == "bad-count":
        counts["examined"] += 1
    if issue == "method":
        plan["backend"] = "openspliceai"
    if issue == "radius":
        plan["radius_bp"] += 1
    if issue == "status":
        plan["status"] = "pending"
    if issue == "wrong-witness":
        plan["witnesses"][0] = "donor@8101"
    if issue == "missing":
        del counts["required_sites_missing"]
    if issue == "other-check":
        counts["required_sites_missing"] = {"donor@8101": 2}
    if issue == "nonrequired":
        route["safeguards_applied"][0]["required"] = False
    if issue == "positive":
        route["count"] = 1
    if issue == "stage":
        record["stage"] = "unverified"
    if issue == "invalid-label":
        plan["witnesses"][1] = ["acceptor@8301"]
    if issue == "no-record":
        record = None
    if issue == "different-span":
        plan["span_bp"] = 8201
    if issue == "wrong-site":
        route["safeguards_applied"][0]["label"] = "acceptor@2222"
    assert confirmed_window_messages(record, summary) == []


def test_final_report_connects_job_geometry_to_the_observed_missing_checks(tmp_path):
    from aso_agents.report_explainer import _build_design_output_summary_markdown

    record, summary = reported()
    record_warnings(tmp_path, record["conflicts"])
    (tmp_path / "artifacts/design/strategy_router_summary.json").write_text(json.dumps(summary))
    table = tmp_path / "artifacts/candidates/scored_tiles.json"
    table.parent.mkdir()
    table.write_text('{"rows":[]}')
    text = _build_design_output_summary_markdown(
        {
            "structured_goal": {"gene_symbol": "EXAMPLE", "intent": "splice_modulation"},
            "tiling": {"scored_tiles_path": str(table)},
        }
    )
    assert text.count("8,200 bases apart") == 1 and "within 2,000 bases" in text
    assert "No EXAMPLE ASOs qualified" in text and "Unverified prior message" not in text
