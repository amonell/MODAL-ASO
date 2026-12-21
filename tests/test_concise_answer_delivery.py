"""A short answer can keep clickable evidence and the full source record on both clients."""
from copy import deepcopy
import json

from agents import Runner
from aso_agents import llm_provider as provider, pipeline_tools as pipeline
from aso_agents.reporting_contracts import report_field_definitions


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
    prompts = []

    def reply(payload, config):
        sent, meta = provider.prepare_responses_payload(payload, config)
        assert config.name == meta["provider"]
        contents = sent["input" if config.name == "openrouter" else "messages"]
        (prompt,) = [
            r["text"] for m in contents if m.get("role") == "user" for r in m["content"] if "text" in r
        ]
        guidance = json.dumps(sent)
        prompts.append((json.loads(prompt), guidance))
        return {
            "status": "completed",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(original)}]}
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
    assert len(prompts) == 2
    for request, instructions in prompts:
        assert request == task
        assert "one short sentence" in instructions and "estimation method" in instructions
        assert "link the relevant words" in instructions and "evidence_refs" in instructions
        assert "what stays the same" in instructions
        assert "population it is divided by" in instructions
        assert "no new observations qualify" in instructions
        definitions = request["installed_report_definitions"]
        assert "fraction of transcripts" in definitions["Exon inclusion"]
        assert "starting value as its denominator" in definitions["Exon inclusion"]
        assert "total can stay the same" in definitions["Search scope"]
