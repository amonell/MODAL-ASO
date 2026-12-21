"""Closed lists identify allowable transcripts. They do not assign their roles."""
import importlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

import run_goal_intake as intake
from aso_agents import pipeline_tools
from aso_agents.clarification_identity import declared_product_ids, declared_product_scope
from aso_agents.run_layout import resolve_run_path

from aso_agents.intake import services as intake_services
from aso_agents.intake import strategy_report as intake_strategy_report
from aso_agents.intake import transcript_choice as intake_transcript_choice

chooser = importlib.import_module("aso_agents.transcript_chooser_agent")
A, B, OTHER = "ENST00000123450.4", "ENST00000123451.2", "ENST00000123452.5"
CATALOG = [{"id": t.partition(".")[0], "version": int(t.partition(".")[2]), "is_canonical": t == OTHER}
           for t in (OTHER, B, A)]
OBJECTIVES = [{"isoform_label": name, "objective_scope": "specific_isoform",
               "desired_abundance": direction, "role": "context"}
              for name, direction in [("long form", "increase"), ("short form", "decrease")]]
REQUEST = f"Change the ratio. The products of interest are {A} and {B}. Keep total RNA stable."
QUOTE = "Please choose the transcript pairing and explain uncertainty."
ANSWER = QUOTE + " " + REQUEST


@pytest.mark.parametrize("sentence", [
    REQUEST, f"Use only {B}, {A}.", f"Target isoforms: {A} and {B}",
    f"Please compare only these transcripts: {B} and {A}.\nOther constraints apply.",
])
def test_affirmative_closed_sets_are_unordered(sentence):
    assert declared_product_scope(sentence, OBJECTIVES) == {"long form": (A, B), "short form": (A, B)}


@pytest.mark.parametrize("sentence", [
    f"Avoid {B} and {A}.", f"Do not use only {A} and {B}.", f"Transcripts are {A} or {B}.",
    f"Transcripts are {A} and {A}.", f"Transcripts are {A} and {A[:-1]}3.",
    f"Compare references like {A} and {B}.", f"Use only {A} and {B} if available.",
    f"{REQUEST} Use {OTHER} instead.", f"{REQUEST} Also include NM_000001.2.",
])
def test_mentions_do_not_limit_choices(sentence):
    assert not declared_product_ids(sentence)


def test_only_matching_distinct_specific_objectives_are_scoped():
    assert not declared_product_scope(REQUEST, OBJECTIVES[:1])
    assert not declared_product_scope(REQUEST, OBJECTIVES[:1]*2)
    for extra in [{"objective_scope": "aggregate_class"}, {"junction_changes": ["edited"]}]:
        assert not declared_product_scope(REQUEST, [OBJECTIVES[0], dict(OBJECTIVES[1], **extra)])
    ids = ("ENSMUST000011", "ENSMUST000012", "ENSMUST000013")
    assert declared_product_ids("Isoforms: " + ", ".join(ids[:2]) + ", and " + ids[2]) == ids


def test_delegation_needs_consistent_scope_permission_current_versions_and_membership():
    base = dict(raw_answer=ANSWER, delegation_quote=QUOTE, suggested_transcript_id=B, transcript_id=B)
    def check(candidates=CATALOG, **kwargs):
        return chooser.delegated_transcript_candidate(dict(base, **kwargs), candidates, declared_ids=(A, B))
    assert check() == CATALOG[1]
    assert not chooser.delegated_transcript_candidate(base, CATALOG)
    assert not check(CATALOG[:2])
    assert not check(CATALOG + [CATALOG[2]])
    assert not check([*CATALOG[:2], dict(CATALOG[2], version=10)])
    assert not check(suggested_transcript_id=OTHER, transcript_id=OTHER)
    assert not check(raw_answer=ANSWER + f" Use {OTHER} instead.")
    assert not check(raw_answer=ANSWER.replace(A, OTHER))
    for quote in ["Select a site.", "I am uncertain.", "Do not choose a transcript."]:
        assert not check(raw_answer=quote + " " + REQUEST, delegation_quote=quote)


def setup(monkeypatch):
    goal = {"gene_symbol": "SAMPLE", "species": "human", "intent": "splice_modulation",
            "splice_isoform_objectives": deepcopy(OBJECTIVES)}
    from aso_agents.pipeline import clarifications
    for module in [intake_services, clarifications]:
        monkeypatch.setattr(module, "list_transcripts", lambda **kw: {"transcripts": CATALOG})
    monkeypatch.setattr(intake_strategy_report, "_generate_splice_strategy_analysis", lambda *a, **kw: None)
    monkeypatch.setattr("aso_agents.exon_nomenclature_context.annotate_goal_exon_nomenclature", lambda _: None)
    def reference(tid):
        assert tid in {A, B}
        record = next(c for c in CATALOG if c["id"] == tid.partition(".")[0])
        return {**record, "seq_region_name": "1", "strand": -1,
                "exons_tx": [{"index": i, "start": 500-100*i, "end": 520-100*i} for i in [1, 2]]}
    monkeypatch.setattr(intake_transcript_choice, "_fetch_transcript_structure", reference)
    return goal


def resolve(goal):
    return intake._resolve_isoform_transcripts(goal, deepcopy(goal), allow_interactive=False, user_request=REQUEST)


def test_assignment_and_delegation_survive_a_resume_without_a_third_reference(tmp_path, monkeypatch):
    goal = setup(monkeypatch)
    seen = {}
    def propose(gene, label, options, **kwargs):
        seen[label] = {row["id"] for row in options}
        context = kwargs["objective"]["product_comparison"]
        assert {row["id"] for row in context["references"]} == {A[:-2], B[:-2]}
        assert context["labels"] == ["long form", "short form"]
        return dict(transcript_id=B if label == "long form" else A, confidence="high",
                    requires_confirmation=False, method="llm")
    monkeypatch.setattr(intake_services, "auto_match_isoform_transcript", propose)
    pending = resolve(goal)["pending_isoform_transcript_confirmations"]
    assert seen == {"long form": {A[:-2], B[:-2]}, "short form": {A[:-2]}}
    assert [row["suggested_transcript_id"] for row in pending] == [B, A]
    # The prior catalog can contain both accessions as keys, distinct from the requested role labels.
    goal["isoform_transcripts"] = {A: {"transcript_id": A}, B: {"transcript_id": B}}
    run = tmp_path / "run"
    run.mkdir()
    pipeline_tools._save_goal_payload(str(run), {"request": REQUEST}, deepcopy(goal), deepcopy(goal))
    answers = [{"question": f"For isoform '{p['isoform_label']}', should I use transcript {p['suggested_transcript_id']}?",
                "answer": ANSWER} for p in pending]
    state = {"status": "clarification_answers_ready", "phase": "clarification_answers_ready",
             "request": REQUEST, "run_dir": str(run),
             "clarification": {"kind": "isoform_transcript_confirmation", "pending_apply": True,
                               "restart_stage": "resolution", "last_answers": answers},
             "pending_questions": [], "clarification_qa_history": [], "force_rerun_stages": []}
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps(state))
    def reply(agent, *, input, **kwargs):
        assert agent is chooser._transcript_confirmation_interpreter_agent
        data = json.loads(input)
        assert data["declared_product_ids"] == [A, B]
        assert {c["id"] for c in data["candidate_transcripts"]} == {A[:-2], B[:-2]}
        return SimpleNamespace(final_output=json.dumps(dict(decision="delegate", delegation_quote=QUOTE,
            transcript_id=data["suggested_transcript_id"], rationale="Requested provisional mapping.")))
    monkeypatch.setattr(chooser.Runner, "_run_sync", reply)
    result = pipeline_tools.apply_clarification_to_goal(str(state_path))
    assert result["status"] == "ok" and result["applied_transcript_confirmations"] == 2
    saved = json.loads(resolve_run_path(run, "structured_goal.json").read_text())
    assert [p["decision"] for p in saved["isoform_transcript_confirmations"]] == ["delegate"]*2
    resolved = resolve(saved)["isoform_transcripts"]
    for label, tid in [("long form", B), ("short form", A)]:
        assert resolved[label]["transcript_id"].split(".")[0] == tid.split(".")[0]
        assert resolved[label]["match_info"]["method"] == "delegated"
        assert "provisional" in resolved[label]["match_info"]["note"].lower()
    saved["isoform_resolution_locked"] = True
    saved["isoform_transcripts"] = deepcopy(resolved)
    saved["isoform_transcript_confirmations"][0]["delegation_quote"] = "Replace this quote."
    result = resolve(saved)
    assert result["pending_isoform_transcript_confirmations"][0]["error"]
    assert "long form" not in result.get("isoform_transcripts", {})


@pytest.mark.parametrize("failure", ["duplicate", "outsider", "version", "missing"])
def test_unverifiable_sets_require_clarification_before_any_routing(monkeypatch, failure):
    goal = setup(monkeypatch)
    def choose(gene, label, options, **kwargs):
        tid = {"duplicate": B, "outsider": OTHER, "version": A[:-1] + "7", "missing": A}[failure]
        return {"transcript_id": tid, "confidence": "high", "requires_confirmation": False}
    monkeypatch.setattr(intake_services, "auto_match_isoform_transcript", choose)
    if failure == "missing":
        monkeypatch.setattr(intake_services, "list_transcripts", lambda **kw: {"transcripts": CATALOG[:2]})
    monkeypatch.setattr(intake_strategy_report, "_generate_splice_strategy_analysis", lambda *a, **k: pytest.fail("Routed"))
    with pytest.raises(RuntimeError, match="isoform_resolution_failed"):
        resolve(goal)


def test_unquoted_mapping_is_never_treated_as_a_user_assignment(monkeypatch):
    goal = setup(monkeypatch)
    for objective, tid in zip(goal["splice_isoform_objectives"], (A, B)):
        objective["transcript_id"] = tid
    result = resolve(goal)
    assert [p["method"] for p in result["pending_isoform_transcript_confirmations"]] == ["proposed_mapping"] * 2
    assert not result.get("isoform_transcripts")
