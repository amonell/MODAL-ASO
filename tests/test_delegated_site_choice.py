"""Exercise the audit, reference check, job materialization and saved state."""
import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import run_goal_intake as runtime
from aso_agents import pipeline_tools as pipe
from aso_agents.delegated_site_choice import quoted_delegation, saved_delegation, verified_alternatives

from aso_agents.pipeline import clarifications as pipeline_clarifications
from aso_agents.pipeline import stage as pipeline_stage

QUOTE = "Please decide which junction to investigate."
REQUEST = f"Change the relative isoform abundance. {QUOTE} Retain the other transcript."


def fixture(strand="+", preferred="donor", effect="skipping"):
    direction = {"skipping": "decrease", "inclusion": "increase"}[effect]
    program = dict(
        program_id="test_route",
        label=f"Try {preferred}",
        objective=f"Test the {preferred}",
        intent="splice_modulation",
        modality="steric",
        transcript_id="TX",
        desired_delta=direction,
        desired_effect=effect,
        targeting_policy="default_exploratory",
        site_kind=preferred,
        target_type=f"splice_{preferred}",
        run_splice_router=True,
        run_splice_eval=True,
        length=18,
    )
    bounds = [(10, 60), (402, 495), (810, 900)]
    if strand == "-":
        bounds.reverse()
    catalog = {
        "tx": dict(
            chrom="chr1",
            strand=strand,
            transcript_id="TX.2",
            exons_tx=[dict(index=i, start=a, end=b) for i, (a, b) in enumerate(bounds, 1)],
        )
    }
    sites = [
        dict(
            chrom="chr1",
            strand=strand,
            position=pos,
            site=kind,
            delta_direction=direction,
            exon_indices={"tx": 2},
            present_in=["tx"],
            absent_in=["other"],
            uniqueness="unique",
            covers_all_isoforms=False,
        )
        for pos, kind in zip((402, 495) if strand == "+" else (495, 402), ("acceptor", "donor"))
    ]
    goal = dict(
        intent="splice_modulation",
        gene_symbol="GENE",
        desired_effect=effect,
        isoform_transcripts=catalog,
        splice_site_plan=sites,
        design_programs=[program],
        steric_targeting_policy="default_exploratory",
        run_splice_router=True,
        run_splice_eval=True,
    )
    return goal, program, sites


def payload(goal):
    receipt = dict(status="accepted", delegated_site_choice=quoted_delegation(QUOTE, REQUEST, []))
    return dict(
        request=REQUEST,
        qa_history=[],
        final_payload=dict(status="ready", structured_goal=goal, request_obligation_audit=receipt),
    )


@pytest.mark.parametrize(
    "quote,source,history",
    [
        (None, REQUEST, []),
        ({"text": QUOTE}, REQUEST, []),
        ("", REQUEST, []),
        ("decide", REQUEST, []),
        (QUOTE, "Don't " + QUOTE, []),
        (QUOTE, REQUEST + QUOTE, []),
        (QUOTE, REQUEST, [{"answer": "Use one end."}]),
        ("Pick an end", "Pick an end of the specified donor region.", []),
        ("Decide for me.", REQUEST, []),
    ],
)
def test_incomplete_or_superseded_instruction_does_not_authorize_a_change(quote, source, history):
    assert quoted_delegation(quote, source, history) is None


@pytest.mark.parametrize("change", ["request", "answer", "programs", "missing", "unresolved", "tamper"])
def test_recheck_scope_on_resume(change):
    g, p, _ = fixture()
    saved = payload(g)
    audit = saved["final_payload"]["request_obligation_audit"]
    assert saved_delegation(saved, [p])["quote"] == QUOTE
    if change == "request":
        saved["request"] += " Use the donor."
    if change == "answer":
        saved["qa_history"].append({"answer": "Fix the boundary."})
    if change == "programs":
        g["design_programs"].append(deepcopy(p))
    if change == "missing":
        audit.clear()
    if change == "unresolved":
        audit["status"] = "unresolved"
    if change == "tamper":
        audit["delegated_site_choice"]["quote"] = "Retain the other transcript"
    assert saved_delegation(saved, g["design_programs"]) is None


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("preferred", ["donor", "acceptor"])
@pytest.mark.parametrize("effect", ["skipping", "inclusion"])
def test_compare_only_verified_pair_and_preserve_input(strand, preferred, effect):
    g, p, entries = fixture(strand, preferred, effect)
    before = deepcopy(g)
    old, _ = pipe._derive_exploratory_steric_programs(structured_goal=g, base_program=p)
    assert old[0]["site_kind"] == preferred and len(old[0]["anchor_sites"]) == 1
    change = saved_delegation(payload(g), [p])
    result, meta = pipe._derive_exploratory_steric_programs(
        structured_goal=g, base_program=p, delegated_site_choice=change
    )
    (plan,) = result
    assert g == before and plan["site_kind"] == "both" and "target_type" not in plan
    assert set(plan["anchor_sites"]) == {f"{s['site']}@{s['position']}" for s in entries}
    assert {k: v for k, v in meta["delegated_site_comparison"].items() if k != "quote"} == plan[
        "delegated_site_comparison"
    ]
    assert meta["delegated_site_comparison"]["quote"] == QUOTE
    assert meta["delegated_site_comparison"]["initial_site_kind"] == preferred
    assert meta["delegated_site_comparison"]["reference_transcript_id"] == "TX.2"
    sub = pipe._goal_for_routing_job(structured_goal=g, job=plan)
    assert {s["site"] for s in pipe._routing_anchor_source_entries(sub)} == {"donor", "acceptor"}


@pytest.mark.parametrize(
    "change",
    [
        {"targeting_policy": "explicit_user_region"},
        {"target_region": "exon_body"},
        {"site_context": "upstream_intron"},
        {"region_constraints": [{"label": "restricted"}]},
        {"candidate_sites": ["acceptor@402"]},
        {"explicit_splice_targets": [{"position": 402}]},
        {"transcript_id": "TX.7"},
        {"isoform_label": "other"},
        {"exon_index": 3},
        {"exon_label": 3},
        {"target_type": "splice_acceptor"},
        {"desired_effect": "inclusion"},
        {"desired_delta": "increase"},
        {"execution_policy": {"role": "fallback"}},
        {"intent": "binding"},
        {"site_kind": None},
        {"splice_event": "alternative_donor"},
        {"position": 495},
        {"site": "donor"},
    ],
)
def test_keep_explicit_location_and_other_scopes(change):
    g, p, entries = fixture()
    p.update(change)
    assert verified_alternatives(g, p, entries, "donor") is None


@pytest.mark.parametrize(
    "change",
    [
        {"position": 401},
        {"site": "donor"},
        {"exon_indices": {"tx": 1}},
        {"strand": "-"},
        {"chrom": "chr2"},
        {"delta_direction": "increase"},
        {"delta_direction": "context"},
        {"covers_all_isoforms": True},
        {"uniqueness": "shared"},
        {"required": True},
        {"monitoring_purpose": "preserve"},
        {"max_abs_delta": 0},
        {"shared_with_beneficial": True},
        {"conflict_between_objectives": True},
        {"preserved_isoforms": ["other"]},
    ],
)
def test_no_new_action_from_context_or_conflicting_evidence(change):
    g, p, entries = fixture()
    entries[0].update(change)
    assert verified_alternatives(g, p, entries, "donor") is None


def test_incomplete_or_ambiguous_pair_stays_unmodified():
    g, p, entries = fixture()
    for observed in (entries[:1], [], entries + [deepcopy(entries[0])]):
        assert verified_alternatives(g, p, observed, "donor") is None
    assert verified_alternatives(g, p, [{**s, "position": None} for s in entries], "donor") is None
    g["region_constraints"] = [{"operator": "exclude"}]
    assert verified_alternatives(g, p, entries, "donor") is None


@pytest.mark.parametrize("answer", [QUOTE, "invented instruction", None])
def test_real_audit_and_file_backed_derivation(tmp_path, monkeypatch, answer):
    g, p, _ = fixture()
    calls = []

    async def fake(agent, **kwargs):
        calls.append(agent.name)
        return SimpleNamespace(final_output=json.dumps({"delegated_site_choice": answer}))

    monkeypatch.setattr(runtime.Runner, "run", fake)
    saved = payload(g)
    f = saved["final_payload"]
    f.pop("request_obligation_audit")
    saved["final_payload"] = asyncio.run(runtime._audit_request_obligations(f, REQUEST, []))
    assert len(calls) == 1
    assert bool(saved_delegation(saved, [p])) == (answer == QUOTE)
    run = tmp_path / "test"
    run.mkdir()
    (run / "goal_intake.json").write_text(json.dumps(saved))
    state = tmp_path / "run_state.json"
    state.write_text(
        json.dumps(
            dict(
                run_dir=str(run),
                request=REQUEST,
                pending_questions=[],
                status="region_constraints_ready",
                phase="region_constraints_ready",
            )
        )
    )
    monkeypatch.setattr(pipeline_clarifications, "_reject_disallowed_tool_call", lambda **kw: None)
    monkeypatch.setattr(pipeline_stage, "_resolve_intent_steric", lambda *_: True)
    monkeypatch.setattr(pipeline_stage, "_resolve_run_splice_eval", lambda *_: True)
    response = pipe.tool_derive_exploratory_steric_regions(str(state))
    assert response["status"] == "ok"
    updated = pipe._load_goal_context_from_run_dir(str(run))
    (actual,) = updated["structured_goal"]["design_programs"]
    assert actual["site_kind"] == ("both" if answer == QUOTE else "donor")
    assert bool(actual.get("delegated_site_comparison")) == (answer == QUOTE)
    from aso_agents.report_explainer import _build_design_output_summary_markdown

    report = _build_design_output_summary_markdown(
        {
            "structured_goal": pipe._compact_structured_goal_for_report(updated["structured_goal"]),
            "tiling": {"scored_tiles_path": str(tmp_path / "missing.json")},
        }
    )
    assert ("first plan proposed the donor" in report) == (answer == QUOTE)
    assert ("same exon on TX.2" in report) == (answer == QUOTE)
    assert QUOTE not in report
