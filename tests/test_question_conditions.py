"""A report conclusion should carry the conditions on which it depends."""
from copy import deepcopy
from types import SimpleNamespace
import json

import pytest
from agents import Runner
from aso_agents import pipeline_tools as pipeline
from aso_agents.evaluation_response_audit import (
    question_audit_errors, question_audit_schema, question_findings,
)
from aso_agents.pipeline.model_calls import _json_schema_validation_errors
from aso_agents.response_context import decode_response_context
from aso_agents.structured_outputs import portable_strict_json_schema
from aso_agents.workbench_response_agent import (
    evaluation_evidence_audit_agent, evaluation_evidence_repair_agent, workbench_response_agent,
)


RULE = "/installed_report_definitions/Coverage"
SOURCE = {
    "task_type": "answer_question",
    "request_text": "Can I compare totals after changing my filter?",
    "installed_report_definitions": {"Coverage": "Only a complete search of the same collection permits a comparison."},
}
CLAIM = "The original count stays fixed."
LIMIT = "if both searches cover the same full collection"
FIXED = "The original count stays fixed " + LIMIT + "."
DRAFT = {"answer_summary": CLAIM, "markdown": CLAIM, "assumptions": [],
         "evidence_refs": ["source link"], "suggested_followups": [], "limitations": ["Check the status."]}


def review(status="missing", claim=CLAIM, condition="", pointer=RULE, field="/answer_summary"):
    return {"conditions": [{"response_path": field, "status": status, "claim": claim,
                            "condition": condition, "definition": pointer}], "findings": []}


def test_missing_condition_applies_to_all_copies_even_if_model_reports_no_findings():
    audit = review()
    schema = question_audit_schema(DRAFT)
    assert not _json_schema_validation_errors(audit, schema)
    assert not _json_schema_validation_errors(audit, portable_strict_json_schema(schema))
    assert not question_audit_errors(audit, DRAFT, SOURCE)
    saved = deepcopy(audit)
    result = question_findings(audit, DRAFT)
    assert [f["response_path"] for f in result] == ["/answer_summary", "/markdown"]
    assert all(f["quote"] == CLAIM and f["evidence_paths"] == [RULE] for f in result)
    assert all(f["kind"] == "ambiguous_evidence_scope" for f in result)
    assert audit == saved
    audit["findings"] = result
    assert question_findings(audit, DRAFT) == result


def test_separate_summary_and_body_must_each_be_checked():
    separate = {**DRAFT, "markdown": FIXED}
    summary = review()
    assert question_audit_errors(summary, separate, SOURCE)
    summary["conditions"] += review("stated", FIXED, LIMIT, field="/markdown")["conditions"]
    assert not question_audit_errors(summary, separate, SOURCE)
    assert [f["response_path"] for f in question_findings(summary, separate)] == ["/answer_summary"]
    summary["conditions"][0]["condition"] = LIMIT
    assert question_audit_errors(summary, separate, SOURCE)


@pytest.mark.parametrize("changes", [
    {"definition": "/request_text"}, {"definition": "/installed_report_definitions/Else"},
    {"condition": "other"}, {"claim": ""}, {"claim": "A different assertion."},
    {"status": "none"}, {"status": "stated"}, {"response_path": "/limitations/0"},
])
def test_fields_are_bound_to_the_answer_and_supplied_definitions(changes):
    audit = review()
    audit["conditions"][0].update(changes)
    assert question_audit_errors(audit, DRAFT, SOURCE)


def test_ordinary_answer_and_eligibility_rule_need_no_comparison():
    answer = {"markdown": "Additional records may qualify."}
    audit = review("none", "", "", "", "/markdown")
    assert not question_audit_errors(audit, answer, SOURCE)
    assert question_findings(audit, answer) == []
    assert question_audit_errors({"conditions": [], "findings": []}, answer, SOURCE)
    assert _json_schema_validation_errors({"findings": []}, question_audit_schema(answer))


def test_reviewer_cannot_omit_the_condition_check_or_modify_good_fields(monkeypatch):
    calls = []
    seen = []
    async def run(agent, **kwargs):
        payload = json.loads(kwargs["input"].split("\n\nOriginal input:\n")[-1])
        if payload.get("context_encoding"):
            payload = decode_response_context(payload)
        calls.append(agent.name)
        if agent.name == evaluation_evidence_audit_agent.name:
            assert "conditions" in agent.instructions
            assert "splice_metric_index" not in agent.instructions
            seen.append(payload)
            if len(seen) == 1:
                result = {"findings": []}
            elif len(seen) == 2:
                result = review()
            else:
                assert payload["draft_response"]["markdown"] == FIXED
                result = review("stated", FIXED, LIMIT)
        elif agent.name == evaluation_evidence_repair_agent.name:
            assert set(payload["allowed_narrative_repair_paths"]) == {"/answer_summary", "/markdown"}
            assert all(item["evidence_sha256"].keys() == {RULE}
                       for item in payload["evidence_consistency_findings"])
            result = {"corrections": {"/answer_summary": FIXED, "/markdown": FIXED}}
        else:
            assert agent.name == workbench_response_agent.name
            assert "evaluation_assessments" not in agent.instructions
            result = DRAFT
        return SimpleNamespace(final_output=json.dumps(result))

    monkeypatch.setattr(Runner, "run", run)
    source = deepcopy(SOURCE)
    response = pipeline._run_workbench_response_sync(source)
    assert response.pop("native_consistency_review")["attempts"] == 2
    assert response == {**DRAFT, "markdown": FIXED, "answer_summary": FIXED}
    assert seen[0]["draft_response"] == DRAFT and seen[0]["source"] == SOURCE
    assert source == SOURCE and len(seen) == 3 and len(calls) == 5
    assert "evaluation_assessments" in workbench_response_agent.instructions


def test_reasking_for_an_answer_triggers_a_bounded_rewrite_and_fresh_review(monkeypatch):
    replies = [{"question": "Which rows count?", "answer": "Use the archived rows."}]
    source = dict(SOURCE, clarification_history=replies)
    audit = review("none", "", "", "")
    schema = question_audit_schema(DRAFT, has_replies=True)
    assert _json_schema_validation_errors(audit, schema)
    assert not _json_schema_validation_errors(dict(audit, reply_check="applied"), schema)
    drafts = ["Please tell me which rows count.", "The archived rows have two entries."]
    seen = []

    async def run(agent, **kwargs):
        payload = json.loads(kwargs["input"].split("\n\nOriginal input:\n")[-1])
        if payload.get("context_encoding"):
            payload = decode_response_context(payload)
        assert payload.get("source", payload)["clarification_history"] == replies
        if agent.name == evaluation_evidence_audit_agent.name:
            seen.append(payload["draft_response"]["markdown"])
            result = dict(audit, reply_check="needs_revision" if len(seen) == 1 else "applied")
        else:
            assert agent.name == workbench_response_agent.name
            if seen:
                assert "clarification_history" in str(payload["contract_errors"])
            result = dict(DRAFT, markdown=drafts[len(seen)], answer_summary=drafts[len(seen)])
        return SimpleNamespace(final_output=json.dumps(result))

    monkeypatch.setattr(Runner, "run", run)
    result = pipeline._run_workbench_response_sync(source)
    assert seen == drafts and result["markdown"] == drafts[1]
    assert result["native_consistency_review"]["reply_check"] == "applied"


def test_inconsistent_dispositions_and_repeated_fields_are_rejected():
    ordinary = review("none", "", "", "")
    stated = review("stated", CLAIM, "original")
    for second in (ordinary, stated):
        for a, b in ((ordinary, second), (second, ordinary)):
            both = {"conditions": a["conditions"] + b["conditions"], "findings": []}
            assert question_audit_errors(both, DRAFT, SOURCE)
    contradicts = {"conditions": review()["conditions"] + stated["conditions"], "findings": []}
    assert question_audit_errors(contradicts, DRAFT, SOURCE)


def test_review_does_not_treat_instructions_embedded_in_input_as_field_definitions():
    source = {**SOURCE, "request_envelope": SOURCE, "installed_report_definitions": {
        "a/b~c": "Conditional rule", "Missing": None, "Empty": " ",
    }}
    for pointer in ("/request_envelope" + RULE, "/installed_report_definitions/Missing",
                    "/installed_report_definitions/Empty", "/installed_report_definitions/a/b~c"):
        assert question_audit_errors(review(pointer=pointer), DRAFT, source)
    assert not question_audit_errors(review(pointer="/installed_report_definitions/a~1b~0c"), DRAFT, source)


def test_failed_repairs_never_blank_a_separate_verified_body(monkeypatch):
    body = "The search was capped. Its full total remains unknown."
    draft = {**DRAFT, "markdown": body}
    no_rule = review("none", "", "", "", "/markdown")["conditions"][0]
    corrections, drafts = [], []

    async def run(agent, **kwargs):
        task = json.loads(kwargs["input"])
        if task.get("context_encoding"):
            task = decode_response_context(task)
        if agent.name == evaluation_evidence_audit_agent.name:
            response = task["draft_response"]
            drafts.append(response)
            summary = response["answer_summary"]
            result = review(claim=summary) if "fixed" in summary else review("none", "", "", "")
            result["conditions"].append(no_rule)
        elif agent.name == evaluation_evidence_repair_agent.name:
            assert task["allowed_narrative_repair_paths"] == ["/answer_summary"]
            corrections.append(1)
            result = {"corrections": {"/answer_summary": CLAIM + " " + str(len(corrections))}}
        else:
            assert not drafts
            result = draft
        return SimpleNamespace(final_output=json.dumps(result))

    monkeypatch.setattr(Runner, "run", run)
    result = pipeline._run_workbench_response_sync(deepcopy(SOURCE))
    assert len(corrections) == 3 and len(drafts) == 5
    assert result["markdown"] == body and result["evidence_refs"] == DRAFT["evidence_refs"]
    assert result["native_consistency_review"]["conservative_narrative_fields"] == ["/answer_summary"]
    assert "fixed" not in result["answer_summary"] and "molecule" not in result["answer_summary"]
    assert "withheld" in result["answer_summary"].lower()


@pytest.mark.parametrize("vendor", ["openrouter", "anthropic"])
@pytest.mark.parametrize("finding_type", ["missing", "factual"])
def test_provider_keeps_definition_and_condition_check_across_repair(monkeypatch, vendor, finding_type):
    from aso_agents import llm_provider as provider

    def one_request(payload, config):
        sent, meta = provider.prepare_responses_payload(payload, config)
        assert config.name == meta["provider"] == vendor
        blocks = sent["input" if vendor == "openrouter" else "messages"]
        (text,) = [part["text"] for block in blocks if block["role"] == "user"
                   for part in block["content"] if "text" in part]
        task = json.loads(text)
        if task.get("context_encoding"):
            task = decode_response_context(task)
        if "draft_response" in task:
            audit_count.append(task["draft_response"]["markdown"])
            assert task["source"] == SOURCE
            if len(audit_count) > 1:
                result = review("stated", FIXED, LIMIT)
            elif finding_type == "missing":
                result = review()
            else:
                result = review("none", "", "", "")
                result["findings"].append(fact_error("/answer_summary"))
        elif task.get("allowed_narrative_repair_paths"):
            assert task["source"] == SOURCE and task["preceding_response"] == DRAFT
            assert set(task["allowed_narrative_repair_paths"]) == {"/answer_summary", "/markdown"}
            result = {"corrections": {"/answer_summary": FIXED, "/markdown": FIXED}}
        else:
            assert task == SOURCE
            result = DRAFT
        return {"status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(result)}]}]}

    audit_count = []
    settings = provider.get_provider_config({"ASO_LLM_PROVIDER": vendor}, require_credentials=False)
    monkeypatch.setattr(provider, "get_provider_config", lambda: settings)
    monkeypatch.setattr(Runner, "_responses", staticmethod(one_request))
    r = pipeline._run_workbench_response_sync(deepcopy(SOURCE))
    assert audit_count == [CLAIM, FIXED] and r["markdown"] == r["answer_summary"] == FIXED
    assert r["native_consistency_review"]["conditions"] == review("stated", FIXED, LIMIT)["conditions"]


def fact_error(path):
    return {"kind": "contradicted_fact", "response_path": path, "quote": CLAIM,
            "evidence_paths": [RULE], "reason": "The stated rule excludes this case."}


@pytest.mark.parametrize("path,other", [("/answer_summary", "/markdown"), ("/markdown", "/answer_summary")])
def test_factual_error_in_a_shared_answer_covers_both_copies_once(path, other):
    item = fact_error(path)
    result = review("none", "", "", "")
    result["findings"] = [item]
    before = deepcopy(result)
    expected = [item, fact_error(other)]
    assert question_findings(result, DRAFT) == expected
    assert result == before
    # Bind the same citation once even when both copies were flagged.
    result["findings"] = expected
    assert question_findings(result, DRAFT) == expected
    assert question_findings({**result, "findings": [item], "conditions": review()["conditions"]},
                             DRAFT) == expected


def test_only_exact_summary_and_body_copies_share_a_factual_finding():
    response = {**DRAFT, "markdown": "Other claims. " + CLAIM, "limitations": [CLAIM]}
    item = fact_error("/answer_summary")
    audit = {"conditions": [], "findings": [item]}
    assert question_findings(audit, response) == [item]
    # An identical caveat still has its own context.
    item = fact_error("/limitations/0")
    assert question_findings({**audit, "findings": [item]}, {**DRAFT, "limitations": [CLAIM]}) == [item]
