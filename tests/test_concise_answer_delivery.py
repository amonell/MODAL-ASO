"""A short answer can keep clickable evidence and the full source record on both clients."""
from copy import deepcopy
import json

from agents import Runner
from aso_agents import llm_provider as provider, pipeline_tools as pipeline
from aso_agents.reporting_contracts import report_field_definitions


def unconditional(*paths):
    return [{"response_path": path, "status": "none", "claim": "", "condition": "", "definition": ""}
            for path in paths]


def test_short_question_preserves_length_request_sources_and_links_on_each_client(monkeypatch):
    url = "https://example.org/guide/median"
    source = {
        "url": url,
        "summary": "The median is the middle value of an odd number of sorted observations.",
    }
    text = f"The [median]({url}) is the middle observation. Here it is 7."
    original = {
        "answer_summary": text,
        "markdown": text,
        "evidence_refs": [url],
        "assumptions": [],
        "limitations": [],
        "suggested_followups": [],
    }
    task = {
        "task_type": "answer_question",
        "request_text": "What is the median and what is it for 3, 7 and 18? Use two short sentences.",
        "installed_report_definitions": report_field_definitions(),
        "retrieval_context": {"used": True, "evidence": [source], "success": True},
    }
    prompts, audits, audit_guidance = [], [], []

    def reply(payload, config):
        sent, meta = provider.prepare_responses_payload(payload, config)
        assert config.name == meta["provider"]
        contents = sent["input" if config.name == "openrouter" else "messages"]
        (prompt,) = [
            r["text"] for m in contents if m.get("role") == "user" for r in m["content"] if "text" in r
        ]
        guidance = json.dumps(sent)
        from aso_agents.response_context import decode_response_context
        data = json.loads(prompt)
        if data.get('context_encoding'):
            data = decode_response_context(data)
        if "draft_response" in data:
            audits.append((config.name, data))
            audit_guidance.append(guidance)
            answer = {"findings": [], "conditions": unconditional("/answer_summary")}
        else:
            prompts.append((data, guidance))
            answer = original
        return {
            "status": "completed",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}
            ],
        }

    monkeypatch.setattr(Runner, "_responses", staticmethod(reply))
    configure = provider.get_provider_config
    for vendor in ("openrouter", "anthropic"):
        config = configure({"ASO_LLM_PROVIDER": vendor}, require_credentials=False)
        monkeypatch.setattr(provider, "get_provider_config", lambda: config)
        actual = pipeline._run_workbench_response_sync(deepcopy(task))
        assert actual["markdown"] == actual["answer_summary"] == text
        assert actual["evidence_refs"] == [url]
    assert [name for name, _ in audits] == ["openrouter", "anthropic"]
    for _, audit in audits:
        assert audit["source"] == task
        assert audit["draft_response"] == original
    assert len(prompts) == len(audit_guidance) == 2
    for guidance in audit_guidance:
        assert "Flag an unconditional count comparison" in guidance
        assert "changing eligibility alone" in guidance
    for request, instructions in prompts:
        assert request == task
        assert "one short sentence" in instructions and "estimation method" in instructions
        assert "link the relevant words" in instructions and "evidence_refs" in instructions
        assert "what stays the same" in instructions
        assert "population it is divided by" in instructions
        assert "Return only the requested items" in instructions
        assert "reader's requested language" in instructions and "one useful point" in instructions
        assert "in the final language" in instructions
        assert "Leave unlabeled quantities without a unit" in instructions
        assert "no new observations qualify" in instructions
        assert "both searches must be complete" in instructions
        assert "same reference, counting unit and other settings" in instructions
        assert "partial or capped" in instructions
        assert "A zero can occur in a partial search" in instructions
        definitions = request["installed_report_definitions"]
        assert "fraction of transcripts" in definitions["Exon inclusion"]
        assert "starting value as its denominator" in definitions["Exon inclusion"]
        assert "total can stay the same" in definitions["Search scope"]


def test_computed_and_direct_reports_share_format_constraints():
    from aso_agents.sandbox_analysis_agent import ANALYSIS_REQUEST_SCOPE_RULES
    from aso_agents.reporting_contracts import RESTRICTED_ANSWER_FORMAT
    assert RESTRICTED_ANSWER_FORMAT in ANALYSIS_REQUEST_SCOPE_RULES


def test_short_answer_checks_the_summary_even_when_the_body_is_correct(monkeypatch):
    from types import SimpleNamespace
    from aso_agents.response_context import decode_response_context
    from aso_agents.workbench_response_agent import (
        evaluation_evidence_audit_agent, evaluation_evidence_repair_agent,
    )

    definitions = report_field_definitions()
    task = {"task_type": "answer_question", "request_text": "How do I read an empty count?",
            "installed_report_definitions": definitions}
    wrong = "A zero proves the search finished."
    right = "Zero means no hits were counted in that category within the part searched."
    body = "A partial search can report zero. Read the search status separately."
    draft = {"answer_summary": wrong, "markdown": body, "evidence_refs": [],
             "limitations": [], "assumptions": [], "suggested_followups": []}
    finding = {"response_path": "/answer_summary", "quote": wrong, "kind": "contradicted_fact",
               "evidence_paths": ["/installed_report_definitions/Off-target counts"],
               "reason": "The count alone leaves completion unknown."}
    checks = []

    async def run(agent, **kwargs):
        payload = json.loads(kwargs["input"])
        if payload.get("context_encoding"):
            payload = decode_response_context(payload)
        if agent.name == evaluation_evidence_audit_agent.name:
            assert payload["source"] == task
            checks.append(payload["draft_response"])
            result = {"findings": [finding] if len(checks) == 1 else [],
                      "conditions": unconditional("/answer_summary", "/markdown")}
        elif agent.name == evaluation_evidence_repair_agent.name:
            assert payload["allowed_narrative_repair_paths"] == ["/answer_summary"]
            result = {"corrections": {"/answer_summary": right}}
        else:
            assert not checks
            result = draft
        return SimpleNamespace(final_output=json.dumps(result))

    monkeypatch.setattr(Runner, "run", run)
    result = pipeline._run_workbench_response_sync(task)
    assert checks == [draft, {**draft, "answer_summary": right}]
    assert result["answer_summary"] == right and result["markdown"] == body
    assert result["native_consistency_review"]
