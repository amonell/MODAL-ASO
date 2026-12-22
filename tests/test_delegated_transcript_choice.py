"""Delegating a choice never asserts that the user verified an accession."""
import importlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

import run_goal_intake as intake
from aso_agents import pipeline_tools
from aso_agents.run_layout import resolve_run_path

from aso_agents.intake import services as intake_services
from aso_agents.intake import strategy_report as intake_strategy_report
from aso_agents.intake import transcript_choice as intake_transcript_choice
from aso_agents.pipeline import clarifications as pipeline_clarifications

chooser = importlib.import_module("aso_agents.transcript_chooser_agent")
REFERENCE = "ENST00000123456.7"
ALTERNATE = "ENST00000123457.8"
QUOTE = "I leave the transcript choice to you."
ANSWER = QUOTE + " Document the uncertainty."
CATALOG = [{"id": REFERENCE.split(".")[0], "version": 7}, {"id": ALTERNATE}]


def stub(monkeypatch, **overrides):
    def run(agent, *, input, **kwargs):
        assert agent is chooser._transcript_confirmation_interpreter_agent
        assert json.loads(input)["answer"]
        parsed = dict(decision="delegate", transcript_id=REFERENCE,
                      delegation_quote=QUOTE, rationale="The user authorized a tentative choice.")
        parsed.update(overrides)
        return SimpleNamespace(final_output=json.dumps(parsed))
    monkeypatch.setattr(chooser.Runner, "_run_sync", run)


def interpret(answer=ANSWER, candidates=CATALOG):
    return chooser.interpret_transcript_confirmation_answer(
        answer, suggested_transcript_id=REFERENCE, candidate_transcripts=candidates,
        gene_symbol="EXAMPLE", isoform_label="form", question="Use this reference?"
    )


def test_proposal_must_come_from_the_catalog_and_the_authority_from_the_user(monkeypatch):
    stub(monkeypatch)
    choice = interpret()
    assert choice["decision"] == "delegate"
    assert choice["delegation_quote"] == QUOTE
    assert choice["transcript_id"] == REFERENCE


@pytest.mark.parametrize("answer", [
    "I am unsure.",
    "Please choose a folder for the transcript files.",
    "I will pick a transcript after the meeting.",
    "Which transcript should I choose?",
    "Please explain which transcript you would choose.",
    "Please select the report format.",
    "Please select a site.",
    "Choose another transcript.",
    "Please choose a different reference.",
    "Choose the column containing the transcript.",
    "Please pick the transcript's label.",
    "You may choose a transcript after I approve the analysis.",
    "My colleague asked you to choose a transcript.",
    "I do not delegate the choice to you.",
    "Would you choose this transcript if it were available?",
    "Choose a transcript only if the other reviewer approves.",
    "Please don’t pick a transcript.",
    "Please wait for me to decide.",
    "I am not asking you to choose a transcript.",
])
def test_literal_but_unauthorized_quotes_leave_the_choice_open(monkeypatch, answer):
    stub(monkeypatch, delegation_quote=answer)
    assert interpret(answer)["decision"] == "clarify"


@pytest.mark.parametrize("quote", [
    "Pick a transcript for me.",
    "Please choose the most suitable isoform and explain why.",
    "Could you select a reference transcript?",
    "Please choose the best site and transcript pairing.",
    "I leave this choice to you.",
    "You can decide.",
    "Use your best judgement.",
    "I want you to choose the transcript.",
    "I'll let you decide which transcript to use.",
    "Choose for me.",
    "Please select the relevant transcript for the comparison.",
    "Please choose one of the proposed transcripts.",
    "You can decide on the best available transcript.",
    "I defer to you on the choice of transcript.",
])
def test_direct_permission_supports_a_provisional_choice(monkeypatch, quote):
    stub(monkeypatch, delegation_quote=quote)
    assert interpret("I have no preference. " + quote)["decision"] == "delegate"


@pytest.mark.parametrize("conflict", [
    "Actually, don't decide for me.",
    "Please don’t select anything yet.",
    "Wait for my approval.",
    "I will choose the transcript myself.",
    "I need to approve the selection first.",
    "Use a different transcript.",
])
def test_follow_up_withdrawal_overrides_a_grant(monkeypatch, conflict):
    stub(monkeypatch)
    assert interpret(QUOTE + " " + conflict)["decision"] == "clarify"


@pytest.mark.parametrize("response,answer,catalog", [
    ({"delegation_quote": None}, ANSWER, CATALOG),
    ({"delegation_quote": "Use this reference?"}, ANSWER, CATALOG),
    ({"delegation_quote": "you"}, ANSWER, CATALOG),
    ({"transcript_id": ALTERNATE}, ANSWER, CATALOG),
    ({}, "I am unsure.", CATALOG),
    ({}, "Do not choose a transcript. " + QUOTE, CATALOG),
    ({}, "Use " + ALTERNATE + ". " + QUOTE, CATALOG),
    ({}, ANSWER, []),
    ({}, ANSWER, [CATALOG[0], {"id": REFERENCE}]),
    ({}, ANSWER, [{"id": REFERENCE.split(".")[0], "version": 9}]),
])
def test_missing_permission_conflicts_stale_or_duplicate_proposals_remain_open(monkeypatch, response, answer, catalog):
    stub(monkeypatch, **response)
    result = interpret(answer, catalog)
    assert result["decision"] == "clarify"
    assert result["transcript_id"] is None


def setup(monkeypatch):
    proposed = {"isoform_label": "form", "suggested_transcript_id": REFERENCE,
                "method": "annotation", "confidence": "medium", "rationale": "Consistent with the label."}
    source = {"gene_symbol": "EXAMPLE", "species": "human", "intent": "splice_modulation",
              "splice_isoform_objectives": [{"objective_scope": "specific_isoform", "isoform_label": "form",
                                             "desired_abundance": "increase", "role": "beneficial"}]}
    monkeypatch.setattr(intake_services, "list_transcripts", lambda **_: {"transcripts": CATALOG})
    monkeypatch.setattr(intake_strategy_report, "_generate_splice_strategy_analysis", lambda *_, **__: None)
    def reference(tid):
        assert tid == REFERENCE
        return {**CATALOG[0], "seq_region_name": "1", "strand": 1,
                "exons_tx": [{"index": i, "start": 100*i, "end": 100*i+20} for i in [1, 2]]}
    monkeypatch.setattr(intake_transcript_choice, "_fetch_transcript_structure", reference)
    monkeypatch.setattr("aso_agents.exon_nomenclature_context.annotate_goal_exon_nomenclature", lambda _: None)
    return source, proposed


def test_applied_and_resumed_delegation_keeps_method_uncertainty_and_version(tmp_path, monkeypatch):
    source, proposed = setup(monkeypatch)
    source["pending_isoform_transcript_confirmations"] = [proposed]
    request = "Compare the annotated references."
    run = tmp_path / "run"
    run.mkdir()
    pipeline_tools._save_goal_payload(str(run), {"request": request}, deepcopy(source), deepcopy(source))
    question = f"For isoform 'form', should I use transcript {REFERENCE}?"
    state = {"status": "clarification_answers_ready", "phase": "clarification_answers_ready",
             "request": request, "run_dir": str(run),
             "clarification": {"kind": "isoform_transcript_confirmation", "pending_apply": True,
                 "restart_stage": "resolution", "last_answers": [{"question": question, "answer": ANSWER}]},
             "pending_questions": [], "clarification_qa_history": [], "force_rerun_stages": []}
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps(state))
    stub(monkeypatch)
    monkeypatch.setattr(pipeline_clarifications, "list_transcripts", lambda **_k: {"transcripts": CATALOG})
    result = pipeline_tools.apply_clarification_to_goal(str(state_path))
    assert result["status"] == "ok" and result["applied_transcript_confirmations"] == 1
    saved = json.loads(resolve_run_path(run, "structured_goal.json").read_text())
    assert "transcript_id" not in saved["splice_isoform_objectives"][0]
    confirmation = saved["isoform_transcript_confirmations"][0]
    assert (confirmation["decision"], confirmation["delegation_quote"]) == ("delegate", QUOTE)
    result = intake._resolve_isoform_transcripts(saved, deepcopy(saved), allow_interactive=False)
    details = result["isoform_transcripts"]["form"]["match_info"]
    assert details["method"] == "delegated"
    assert details["confidence"] == "medium"
    assert "provisional" in details["note"].lower()
    assert not result.get("pending_isoform_transcript_confirmations")


@pytest.mark.parametrize("failure", ["changed", "explicit", "lost_quote"])
def test_resume_revalidates_delegation_against_current_sources(monkeypatch, failure):
    source, proposed = setup(monkeypatch)
    record = dict(proposed, decision="delegate", raw_answer=ANSWER, delegation_quote=QUOTE, transcript_id=REFERENCE)
    if failure == "changed":
        monkeypatch.setattr(intake_services, "list_transcripts", lambda **_: {"transcripts": [CATALOG[1]]})
    if failure == "explicit":
        source["splice_isoform_objectives"][0]["transcript_id"] = ALTERNATE
    if failure == "lost_quote":
        record.pop("delegation_quote")
    source["isoform_transcript_confirmations"] = [record]
    monkeypatch.setattr(intake_services, "auto_match_isoform_transcript", lambda *a, **kw: pytest.fail("Unexpected remap"))
    result = intake._resolve_isoform_transcripts(source, deepcopy(source), allow_interactive=False)
    assert result["pending_isoform_transcript_confirmations"][0]["error"]
    assert "form" not in result.get("isoform_transcripts", {})
