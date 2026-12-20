"""A prohibited action must not silently create a remote, unmeasurable required search."""
from copy import deepcopy
import json

import pytest
import run_goal_intake as runtime
from aso_agents import pipeline_tools as pipeline
from aso_agents.preservation import protected_junctions
from aso_agents.preservation_window import plan_conflicts

from aso_agents.pipeline import clarifications as pipeline_clarifications
from aso_agents.pipeline import stage as pipeline_stage


def example(*, distance=7500, strand="+", second=False, all_shared=False):
    # All records have the same variant-independent catalog and a declared physical identity.
    def transcript(name, ends):
        exons = [(pos - 50, pos) if strand == "+" else (pos, pos + 50) for pos in ends]
        exons.append((50001, 50080) if strand == "+" else (20, 60))
        if strand == "-":
            exons.sort(reverse=True)
        return dict(
            transcript_id="TX_" + name,
            chrom="8",
            strand=strand,
            exons_tx=[dict(index=i + 1, start=a, end=b) for i, (a, b) in enumerate(exons)],
        )

    shared = [1000, 1000 + distance - 250]
    primaries = [] if all_shared else [1000 + distance]
    if second:
        primaries.append(1500)
    names = ["change", "keep"]
    catalog = {k: transcript(k, sorted(shared + (primaries if k == "change" else []))) for k in names}

    def entry(pos):
        present = names if pos in shared else ["change"]
        return dict(
            site="donor",
            position=pos,
            chrom="chr8",
            strand=strand,
            present_in=present,
            delta_direction="decrease",
            transcript_ids=[catalog[n]["transcript_id"] for n in present],
            exon_indices={
                n: next(e["index"] for e in catalog[n]["exons_tx"] if e["start"] <= pos <= e["end"])
                for n in present
            },
            delta_per_isoform={k: "decrease" if k == "change" else "context" for k in present},
            covers_all_isoforms=True,
        )

    base = dict(
        program_id="test",
        modality="steric",
        intent="splice_modulation",
        isoform_label="change",
        desired_delta="decrease",
        target_type="isoform",
        site_kind="donor",
        targeting_policy="default_exploratory",
        run_splice_router=True,
        run_splice_eval=True,
    )
    return dict(
        gene_symbol="EXAMPLE",
        species="human",
        isoform_transcripts=catalog,
        design_programs=[base],
        splice_isoform_objectives=[dict(isoform_label="change", desired_abundance="decrease")],
        splice_site_plan=[entry(n) for n in sorted(shared + primaries)],
        preservation_targets=[
            dict(
                isoform_label="keep",
                transcript_id="TX_keep",
                action="preserve",
                preservation_target_type="isoform",
            )
        ],
    )


def derive(g):
    original = deepcopy(g)
    jobs, meta = pipeline._derive_exploratory_steric_programs(
        structured_goal=g, base_program=g["design_programs"][0]
    )
    assert g == original
    (job,) = jobs
    return job, meta


def check_plan(g, job):
    local = pipeline._goal_for_routing_job(structured_goal=g, job=job)
    return runtime._routing_preservation_context(
        local, pipeline._effective_routing_splice_site_plan(local)
    )


@pytest.mark.parametrize("strand", ["+", "-"])
def test_default_search_keeps_every_eligible_action_and_every_possible_joint_protection(strand):
    g = example(strand=strand)
    before = deepcopy(g)
    protected = protected_junctions(g)
    job, meta = derive(g)
    assert set(job["anchor_sites"]) == {"donor@8250", "donor@8500"}
    assert meta["anchor_review"]["excluded_centers"] == ["donor@1000"]
    assert meta["anchor_review"]["eligible"] == ["donor@8500"]
    assert meta["anchor_review"]["kept_protected"] == ["donor@8250"]
    assert meta["anchor_review"]["radius_bp"] == 2000
    assert "donor@1000" in protected
    assert g == before
    updated = {**g, "design_programs": [job]}
    checked, required = check_plan(updated, job)
    assert checked == protected and "donor@8250" in required and "donor@1000" not in required
    conflicts = plan_conflicts(
        updated,
        [job],
        scope_job=pipeline._goal_for_routing_job,
        effective_plan=pipeline._effective_routing_splice_site_plan,
        runtime=runtime,
    )
    # The minus-strand example has a separate required boundary near the distant
    # center. It stays required and must still produce a coverage warning.
    assert required == (
        {"donor@8250", "acceptor@8200"} if strand == "+" else {"donor@8250", "acceptor@1050"}
    )
    assert len(conflicts) == int(strand == "-")
    if conflicts:
        assert set(conflicts[0]["witnesses"]) == required
    assert "donor@1000" in {
        s["canonical_label"] for s in runtime._build_splice_sites_for_eval(updated, None, 10)
    }


@pytest.mark.parametrize("distance,omitted", [(3999, False), (4000, False), (4001, True), (7400, True)])
def test_bound_is_strict_and_reuses_the_provider_limit(distance, omitted):
    job, meta = derive(example(distance=distance))
    assert ("donor@1000" not in job["anchor_sites"]) == omitted
    assert ("anchor_review" in meta) == omitted


@pytest.mark.parametrize("changes", [dict(second=True), dict(all_shared=True)])
def test_one_possible_joint_measurement_or_no_eligible_action_keeps_full_search(changes):
    g = example(**changes)
    job, meta = derive(g)
    assert "anchor_review" not in meta and len(job["anchor_sites"]) == len(g["splice_site_plan"])
    assert "donor@1000" in job["anchor_sites"]


@pytest.mark.parametrize(
    "variant",
    [
        "no_preservation",
        "mismatched_version",
        "unresolved",
        "mixed_chromosome",
        "mixed_strand",
        "request",
        "guard",
        "explicit",
        "stale",
        "incomplete",
        "other_backend",
        "multi",
        "specific",
        "direction",
        "unclear_identity",
    ],
)
def test_no_reinterpretation_of_specific_or_unresolved_instructions(variant):
    g = example()
    b = g["design_programs"][0]
    if variant == "no_preservation":
        g.pop("preservation_targets")
    if variant == "mismatched_version":
        g["preservation_targets"][0]["transcript_id"] = "TX_different"
    if variant == "unresolved":
        g["preservation_targets"].append(dict(action="preserve", isoform_label="unknown"))
    if variant == "mixed_chromosome":
        g["isoform_transcripts"]["keep"]["chrom"] = "4"
    if variant == "mixed_strand":
        g["isoform_transcripts"]["keep"]["strand"] = "-"
    if variant == "request":
        g["explicit_splice_targets"] = [dict(site_kind="donor", position=1000)]
    if variant == "guard":
        b["safeguards"] = [dict(label="donor@1000", required=True)]
    if variant == "explicit":
        b["targeting_policy"] = "explicit_user_region"
    if variant == "stale":
        g["splice_site_plan"][0]["required"] = True
    if variant == "incomplete":
        g["splice_site_plan"][0].pop("strand")
    if variant == "other_backend":
        g["species"] = "mouse"
    if variant == "multi":
        g["design_programs"].append({**b, "program_id": "other"})
    if variant == "specific":
        b["region_rows"] = [["8", 900, 1200, "+"]]
    if variant == "direction":
        b["desired_delta"] = None
    if variant == "unclear_identity":
        g["splice_site_plan"][0]["canonical_label"] = "acceptor@9"
    job, meta = derive(g)
    assert "anchor_review" not in meta and len(job["anchor_sites"]) == 3


@pytest.mark.parametrize(
    "what",
    [
        "alternate",
        "unbound",
        "user_limit",
        "zero",
        "zero_target",
        "zero_evaluation",
        "same_id",
        "guard",
        "context",
    ],
)
def test_an_aggregate_label_cannot_override_a_more_specific_record(what):
    g = example()
    first = g["splice_site_plan"][0]
    if what == "alternate":
        first["delta_per_isoform"]["change"] = "increase"
    if what == "unbound":
        g["design_programs"][0]["transcript_id"] = "DIFFERENT"
    if what == "user_limit":
        g["parameter_constraints"] = {"site_specific": {"label": "donor@1000"}}
    if what == "zero":
        first["max_decrease"] = 0
    if what == "zero_target":
        g["preservation_targets"][0]["max_abs_delta"] = 0
    if what == "zero_evaluation":
        g["evaluation_targets"] = [{"label": "protected", "max_increase": 0}]
    if what == "same_id":
        g["splice_site_plan"].append(dict(first))
    if what == "guard":
        g["safeguard_candidates"] = [dict(label="donor@1000", required=True)]
    if what == "context":
        first["monitoring_purpose"] = "preservation"
    job, meta = derive(g)
    # The upstream isoform direction check already omits a conflicting direction.
    assert "anchor_review" not in meta
    assert ("donor@1000" in job["anchor_sites"]) == (what != "alternate")


def test_backend_choice_and_radius_are_runtime_values(monkeypatch):
    from importlib import import_module

    splicing_agent = import_module("aso_agents.splicing_agent")
    g = example(distance=4001)
    monkeypatch.setattr(splicing_agent, "SPLICE_EVAL_NEARBY_SITE_RADIUS_BP", 2001)
    job, meta = derive(g)
    assert len(job["anchor_sites"]) == 3 and "anchor_review" not in meta
    monkeypatch.setattr(splicing_agent, "SPLICE_EVAL_NEARBY_SITE_RADIUS_BP", 1999)
    job, meta = derive(g)
    assert meta["anchor_review"]["radius_bp"] == 1999 and len(job["anchor_sites"]) == 2


def test_file_backed_review_and_both_reports_explain_unknown_coverage(tmp_path, monkeypatch):
    from aso_agents.exploratory_protection import coverage_note
    from aso_agents.report_explainer import render_report_markdown
    from aso_agents.runtime_warnings import warning_handler
    from aso_agents.readable_report import basic_document

    g = example()
    saved = dict(
        request="Choose the site. Keep the other transcript.",
        qa_history=[],
        final_payload=dict(status="ready", structured_goal=g),
    )
    run = tmp_path / "example"
    run.mkdir()
    (run / "goal_intake.json").write_text(json.dumps(saved))
    state = tmp_path / "run_state.json"
    state.write_text(
        json.dumps(
            dict(
                run_dir=str(run),
                request=saved["request"],
                pending_questions=[],
                status="region_constraints_ready",
                phase="region_constraints_ready",
            )
        )
    )
    monkeypatch.setattr(pipeline_clarifications, "_reject_disallowed_tool_call", lambda **kw: None)
    monkeypatch.setattr(pipeline_stage, "_resolve_intent_steric", lambda *_: True)
    monkeypatch.setattr(pipeline_stage, "_resolve_run_splice_eval", lambda *_: True)
    notes = []
    with warning_handler(notes.append):
        result = pipeline.tool_derive_exploratory_steric_regions(str(state))
    assert result["status"] == "ok"
    updated = pipeline._load_goal_context_from_run_dir(str(run))["structured_goal"]
    assert updated["preservation_targets"] == g["preservation_targets"]
    assert updated["splice_site_plan"] == g["splice_site_plan"]
    (note,) = coverage_note(updated)
    assert [v["message"] for v in notes if v["category"] == "Preservation checks"] == [note]
    assert "one protected site" in note and "unmeasured" in note and "remains unknown" in note
    for details in ({}, {"tiling": {"count": 2}}):
        payload = dict(structured_goal={"intent": "splice_modulation"}, **details)
        markdown = render_report_markdown({}, payload, updated)
        assert markdown.count(note) == 1
        assert "unmeasured" in basic_document("Example", markdown)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "extra",
        "radius",
        "label",
        "swapped",
        "duplicate",
        "backend",
        "detached",
        "removed",
        "species",
    ],
)
def test_no_specific_claim_from_a_stale_scope(change):
    from aso_agents.exploratory_protection import coverage_note

    g = example()
    job, detail = derive(g)
    updated = {
        **g,
        "design_programs": [job],
        "steric_exploration_plan": dict(status="derived", derivations=[detail]),
    }
    assert coverage_note(updated)
    audit = detail["anchor_review"]
    if change == "missing":
        del audit["eligible"]
    if change == "extra":
        audit["eligible"].append("donor@9999")
    if change == "radius":
        audit["radius_bp"] = 0
    if change == "label":
        audit["excluded_centers"] = ["malformed"]
    if change == "swapped":
        audit["excluded_centers"] = ["donor@8300"]
    if change == "duplicate":
        audit["excluded_centers"] *= 2
    if change == "backend":
        audit["backend"] = "other"
    if change == "detached":
        job.pop("anchor_sites")
    if change == "removed":
        updated.pop("preservation_targets")
    if change == "species":
        updated["species"] = "mouse"
    assert not coverage_note(updated)
