"""A program's request for a missing record can contradict the manifest it just read."""
import json
from copy import deepcopy
from textwrap import dedent

import pytest

from aso_agents.analysis_execution import execute_analysis_program

TEXT = (
    "Summarize the readings in Cabin_41. Use only the following records.\n\n"
    "Cabin_41 | notebook:test/v8 | 5 and 11\nCabin_4 | notes | closed"
)
PAUSE = {
    "status": "needs_input",
    "question": "I could not find Cabin_41. Can you upload the record?",
    "reason": 'No input contained the text "Cabin_41 | notebook:test/v8".',
}


def paused(outcome, export=None):
    code = dedent(
        f"""
        from pathlib import Path
        Path('sandbox_result.json').write_text({json.dumps({'request_outcome':outcome})!r})
        Path('sandbox_summary.md').write_text('Awaiting clarification')
    """
    )
    if export:
        code += f"Path({str(export)!r}).write_text('unfinished')\n"
    return {"python_code": code}


def run(
    tmp_path, generate, text=TEXT, sources=None, attempts=3, outputs=(), in_memory=None, review=None, replies=None
):
    manifest = {"request_text": text, "artifact_refs": sources or []}
    if replies:
        manifest["clarification_history"] = replies
    (tmp_path / "declared_inputs.json").write_text(json.dumps(manifest))
    return execute_analysis_program(
        directory=tmp_path,
        payload={
            "request_text": text if in_memory is None else in_memory,
            "declared_inputs": deepcopy(manifest),
        },
        generate=generate,
        max_attempts=attempts,
        required_outputs=list(outputs),
        review_program=review,
        allow_input_clarification=True,
    )


@pytest.mark.parametrize("sources,attempts", [([], 2), (["separate.csv"], 1)])
def test_inline_reply_rechecked_at_most_once_and_new_question_preserved(tmp_path, sources, attempts):
    replies = [dict(question="Which label?", answer="Green means done.")]
    outcome = dict(PAUSE, question="Which day should I count?", reason="The day is missing.")
    result = run(tmp_path, lambda _: paused(outcome), sources=sources, replies=replies, text="Count green.")
    assert result["clarification"] == outcome
    assert len(result["attempts"]) == attempts
    if not sources:
        assert result["attempts"][0]["input_recheck"] == outcome


def test_retry_uses_the_same_source_and_still_reviews_the_completed_work(tmp_path):
    requests = []
    reviews = []

    def generate(payload):
        requests.append(deepcopy(payload))
        if len(requests) == 1:
            return paused(PAUSE)
        return {
            "python_code": dedent(
                """
            import json
            from pathlib import Path
            text = json.loads(Path('declared_inputs.json').read_text())['request_text']
            line = next(row for row in text.splitlines() if row.startswith('Cabin_41 |'))
            values = list(map(int, line.split('|')[-1].split('and')))
            mean = sum(values) / len(values)
            Path('sandbox_result.json').write_text(json.dumps({'mean': mean}))
            Path('sandbox_summary.md').write_text('Mean ' + str(mean))
        """
            )
        }

    def review(payload):
        reviews.append(payload)
        return {
            "program_sha256": payload["program_sha256"],
            "checks": [
                {
                    "requirement_quote": "Summarize the readings in Cabin_41.",
                    "obligation": "Summarize both observations.",
                    "status": "satisfied",
                    "implementation_evidence": "Both readings are used in the reported mean.",
                    "problem": None,
                    "suggested_fix": None,
                }
            ],
        }

    result = run(tmp_path, generate, review=review)
    assert len(requests) == 2
    assert requests[0]["declared_inputs"] == requests[1]["declared_inputs"]
    assert requests[0]["request_text"] == requests[1]["request_text"] == TEXT
    assert "declared_inputs.json" in requests[1]["execution_repair"]["error"]
    assert "request_text" in requests[1]["execution_repair"]["error"]
    assert result["attempts"][0]["input_recheck"] == PAUSE
    assert len(reviews) == 1 and reviews[0]["request_text"] == TEXT
    assert result["ok"] and result["result"]["mean"] == 8
    assert result["result"]["analysis_contract_review"]["status"] == "no_concrete_violation_identified"


def test_repeated_question_is_retained_after_one_recheck(tmp_path):
    prior = tmp_path / "prior.csv"
    prior.write_text("Original")
    result = run(tmp_path, lambda _: paused(PAUSE, prior), outputs=[prior])
    assert not result["ok"] and result["clarification"] == PAUSE
    assert len(result["attempts"]) == 2 and result["attempts"][-1]["status"] == "needs_input"
    assert prior.read_text() == "Original"
    for number in ("01", "02"):
        folder = tmp_path / "execution_attempts" / number
        assert (folder / "unfinished_exports" / "0").read_text() == "unfinished"


@pytest.mark.parametrize(
    "changes,options",
    [
        ({}, {"attempts": 1}),
        ({}, {"text": TEXT.replace("notebook:test/v8", "notebook:test/v9")}),
        ({}, {"text": TEXT.replace("Cabin_41 |", "New |")}),
        ({}, {"text": TEXT + "\nCabin_41 | other | 66"}),
        ({}, {"text": TEXT.replace(" | 5 and 11", "")}),
        ({}, {"text": TEXT.replace("Use only", "Use")}),
        ({}, {"sources": [{"path": "other.csv"}]}),
        ({}, {"in_memory": "A different request."}),
        ({"reason": "No data for this record."}, {}),
        ({"reason": 'The row "Cabin_41 | notebook:test/v8" is ambiguous. Which reading?'}, {}),
        ({"reason": 'The CSV lacks "Cabin_41 | notebook:test/v8".'}, {}),
        ({"reason": 'No input contained the text "Cabin_41 | notebook:test/v".'}, {}),
        ({"reason": 'No input contained the text "Cabin_41".'}, {}),
        ({"reason": 'No input contained the text "5 and 11".'}, {}),
    ],
)
def test_do_not_suppress_unresolved_questions_or_extend_attempt_limit(tmp_path, changes, options):
    outcome = {**PAUSE, **changes}
    result = run(tmp_path, lambda _: paused(outcome), **options)
    assert not result["ok"] and result["clarification"] == outcome
    assert len(result["attempts"]) == 1
    assert "input_recheck" not in result["attempts"][0]


@pytest.mark.parametrize("reported", ["The larger value is 11.", "There is no measured value."])
def test_short_answer_instructions_preserve_missing_evidence_without_requiring_an_export(
    tmp_path, reported
):
    from aso_agents.sandbox_analysis_agent import (
        sandbox_analysis_agent,
        analysis_program_repair_agent,
        analysis_contract_review_agent,
    )

    text = "Report the largest measured reading. Say if absent. No file export."
    source = [5, None, 11] if "11" in reported else [None, None, None]

    def generate(payload):
        views = payload["execution_contract"]["report_table_views"]
        assert "A short answer needs no computed table" in views["computed_table_policy"]
        assert payload["require_tabular_report_views"]
        assert not payload["requested_output_paths"]
        return {
            "python_code": dedent(
                f"""
            from pathlib import Path
            import json
            observed = [v for v in {source!r} if v is not None]
            message = ('The larger value is ' + str(max(observed)) + '.') if observed else 'There is no measured value.'
            Path('sandbox_summary.md').write_text(message)
            Path('sandbox_result.json').write_text(json.dumps({{'observed':observed}}))
        """
            )
        }

    for agent in (sandbox_analysis_agent, analysis_program_repair_agent, analysis_contract_review_agent):
        assert "short answer" in agent.instructions
        assert "absent evidence" in agent.instructions
    result = execute_analysis_program(
        directory=tmp_path,
        payload={"request_text": text, "require_tabular_report_views": True},
        required_outputs=[],
        generate=generate,
        max_attempts=1,
    )
    assert result["ok"] and result["summary"] == reported
    assert not list(tmp_path.rglob("*.csv"))
