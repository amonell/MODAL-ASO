"""Exercise the Space with synthetic bytes, a test ticket and offline CLI events."""
import asyncio
import base64
import json
from pathlib import Path
import re
import struct
import sys

import httpx
import pytest

pytest.importorskip("starlette")
from starlette.exceptions import HTTPException

from deployment.space import protocol, server
from deployment.worker import activity, clarify, journal, worker


KEY = {"key": "c" * 64}
TOKEN = "d" * 64
HEAD = struct.pack(">BI8sHHH", 9, 14, b"SnapGene", 1, 14, 14)


def packet(kind, content):
    return struct.pack(">BI", kind, len(content)) + content


NOTES = packet(6, b"<Notes><Description>Test file</Description></Notes>")
FEATURE = packet(10, b'<Features><Feature type="exon" name="Exon 1">'
                 b'<Segment range="1-4" color="#888888"/></Feature></Features>')
DNA = HEAD + packet(0, b"\x00NNNN") + NOTES + FEATURE


def upload(content=DNA):
    return dict(KEY, request="Use the test fixture.", filename="test.dna",
                attachment=base64.b64encode(content).decode())


def start():
    desk = server.Desk()
    desk.worker({"ready": True})
    pending = desk.browser("upload", upload())
    assert "attachment" not in pending
    return desk


def claim(desk):
    data = desk.worker({"ready": True})
    assert not desk.jobs[KEY["key"]].attachment and "filename" not in data
    assert data["attachment"] == upload()["attachment"]
    return {"ticket": data["ticket"]}


@pytest.mark.parametrize("bad,problem", [
    (b"plain", "header"), (HEAD, "sequence"), (DNA[:-1], "truncated"),
    (DNA + b"\0", "truncated"), (DNA + packet(0, b"\0nn"), "invalid"),
    (DNA.replace(b"NNNN", b"####"), "invalid"), (DNA.replace(b"Exon", b"name"), "Exon"),
    (HEAD + packet(0, b"\0NNNN") + FEATURE, "metadata"),
    (DNA + packet(6, b'<!DOCTYPE a><Notes/>'), "annotations"),
    (DNA + packet(10, b"<Features/>"), "annotations"),
])
def test_dna_validation(bad, problem):
    with pytest.raises(protocol.UploadError, match=problem):
        protocol.decode_dna(upload(bad)["attachment"])


def test_upload_http_limits_type_and_role_boundaries():
    async def check():
        headers = {"X-Modal-ASO": "1"}
        auth = {"X-Worker-Token": TOKEN}
        transport = httpx.ASGITransport(app=server.create_app(TOKEN))
        async with httpx.AsyncClient(transport=transport, base_url="http://space") as client:
            await client.post("/api/worker", headers=auth, json={"ready": True})
            assert (await client.post("/api/upload", json=upload())).status_code == 403
            assert (await client.post("/api/submit", headers=headers, json=upload())).status_code == 400
            for name in ("a.gb", "../a.dna", "x\\a.DNA"):
                response = await client.post("/api/upload", headers=headers, json=dict(upload(), filename=name))
                assert response.status_code == 422 and ".dna" in response.json()["problem"]
            for value in ("?", "", "Tg=="):
                response = await client.post("/api/upload", headers=headers, json=dict(upload(), attachment=value))
                assert response.status_code == 422
            for size in (120001, protocol.MAX_DNA + 200_000):
                body = dict(upload(), extra="x" * size)
                assert (await client.post("/api/upload", headers=headers, json=body)).status_code == 413
            exact = DNA + packet(2, b"x" * (protocol.MAX_DNA - len(DNA) - 5))
            too_big = await client.post("/api/upload", headers=headers, json=upload(exact + b"\0"))
            assert too_big.status_code == 422 and "5 MiB" in too_big.json()["problem"]
            assert (await client.post("/api/submit", headers=headers, json=upload(exact))).status_code == 413
            response = await client.post("/api/upload", headers=headers, json=upload(exact))
            assert response.status_code == 200 and "attachment" not in response.json()
            claimed = (await client.post("/api/worker", headers=auth, json={"ready": True})).json()
            assert protocol.decode_dna(claimed["attachment"]) == exact
            assert (await client.post("/api/status", headers=headers,
                                      json={"key": claimed["ticket"]})).status_code == 404
    asyncio.run(check())


@pytest.mark.parametrize("terminal", ["complete", "cancelled", "paused", "timeout", "out_of_scope", "failed"])
def test_cleanup_and_history_after_terminal(terminal):
    desk = start()
    ticket = claim(desk)
    desk.worker(dict(ticket, status="progress", id=1, line="Writing the report."))
    desk.worker(dict(ticket, status=terminal, report="Report"))
    view = desk.browser("status", KEY)
    assert view["status"] == terminal and view["activity"][0]["id"] == 1
    assert view["report"] == ("Report" if terminal == "complete" else "")
    assert not any(key in view for key in ("request", "attachment", "background", "explanations", "ticket"))
    desk.worker({"ready": True})
    assert "activity" not in desk.browser("submit", {"key": "e"*64, "request": "Another"})


@pytest.mark.parametrize("cancel", [True, False])
def test_unclaimed_attachment_is_discarded(monkeypatch, cancel):
    desk = start()
    if cancel:
        desk.browser("cancel", KEY)
    else:
        monkeypatch.setattr(server, "monotonic", lambda: desk.last_seen + 91)
        desk.expire()
    assert not desk.jobs[KEY["key"]].attachment
    assert desk.active is None


def test_bounded_event_stream_and_retries():
    desk = start()
    ticket = claim(desk)
    event = dict(ticket, status="progress", line="Writing the report.", id=1)
    for change in ({"ticket": KEY["key"]}, {"id": 2}, {"id": True}, {"line": "sk-private"},
                   {"line": "see /work/path"}, {"line": "{}"}, {"line": "hidden\ntext"}):
        with pytest.raises(HTTPException):
            desk.worker({**event, **change})
    for i in range(1, protocol.MAX_HISTORY + 5):
        desk.worker(dict(event, id=i))
        desk.worker(dict(event, id=i))
    view = desk.browser("status", KEY)
    assert view["first_id"] == 5 and len(view["activity"]) == protocol.MAX_HISTORY
    last = view["activity"][-1]
    assert desk.browser("status", dict(KEY, after=last["id"] - 1))["activity"] == [last]
    assert not desk.browser("status", dict(KEY, after=last["id"]))["activity"]
    assert desk.browser("status", KEY) == view
    desk.browser("cancel", KEY)
    assert desk.worker(dict(event, id=last["id"] + 1)) == {"cancel": True}


def test_only_real_cli_messages_are_relayed():
    out = []
    handle = activity.relay(journal.OFF, out.append)
    for kind in ("model_installation", "model_result", "warning", "progress", "tool_result", "model_call"):
        assert handle(dict(type=kind, message="Private thoughts", result="raw")) is False
    for name in ("tool_resolve_isoforms_and_sites", "tool_resolve_isoforms_and_sites", "unknown"):
        handle(dict(type="tool_call", tool=name, raw="secret"))
    handle(dict(type="progress", message="Comparing 9 shortlist finalists."))
    handle(dict(type="tool_call", tool="tool_write_markdown_report"))
    assert [x["line"] for x in out] == ["Mapping transcripts and target sites.",
                                        "Comparing 9 shortlist finalists.", "Writing the report."]


def test_calculation_progress_repeats_only_after_a_new_step():
    out = []
    handle = activity.relay(journal.OFF, out.append)
    for stage in ("analysis_program", "analysis_program", None, "analysis_execute", "analysis_contract_review",
                  "analysis_program_repair", "analysis_execute", "private"):
        handle({"type": "request_check", "stage": stage, "message": "Private input"})
    assert [x["line"] for x in out] == [
        "Preparing the calculation", "Running the calculation", "Checking the results against your request",
        "Correcting the calculation", "Running the calculation"]


def test_standalone_report_does_not_direct_readers_to_internal_files():
    from deployment.worker.run import standalone_text
    link = "https://example.org/sandbox_result.json"
    text = standalone_text("Count 5. Data in \x60sandbox/sandbox_result.json\x60. " + link)
    assert text.startswith("Count 5. Data in an internal record") and text.endswith(link)
    assert "sandbox/" not in text


@pytest.mark.parametrize("questions,words", [
    (["What do the status letters mean?", "Which entries form the denominator?"], ["code", "divide"]),
    (["Should duplicate rows count twice?", "Group by team?"], ["repetition", "group"]),
    (["Please supply the row labels.", "Please provide the summary count."], ["label", "summary"]),
    (["Please paste the list of row labels that the summary count is supposed to cover.",
      "Please paste the summary count value shown in the report."], ["label", "summary"]),
    (["Give the summary count to compare with the row labels.",
      "To verify the summary count, please share your row IDs."], ["summary", "label"]),
    (["Which mean change, per-row or 'before' versus 'after'?", "Paste the status list."], ["pairs", "status"]),
])
def test_followups_distinguish_input_from_counting_rules(questions, words):
    msg, _ = clarify.present(questions, dict(context="Question 0 is blocking the request."), "Read 'before'.")
    assert "background" not in msg
    for why, word in zip(msg["explanations"], words, strict=True):
        assert word in why and "blocking" not in why and "before" not in why
        assert 2 <= len(why.split(". ")) <= 3


def test_choice_explains_the_observations_used_by_each_method():
    question = "Use the mean of matched-row differences or the difference in column means?"
    vague = {"reason": "The choice is ambiguous.", "why_this_matters": "The result changes."}
    text = clarify.explain(question, vague, "NA means missing.")
    assert "both values" in text and "every available value" in text and "result changes" not in text
    assert len(text.split(". ")) == 3
    assert clarify.comparison_explanation("Which column means?", "Missing values.") is None
    assert clarify.comparison_explanation(question, "Compare totals.") is None


def test_web_questions_keep_the_original_reply_key_and_avoid_local_file_paths():
    original = ["Please provide the entries of the status column, including blank cells "
                "(a readable file path or the pasted values are both fine).",
                "Please define what each symbol in this column means."]
    messages = []
    answers = clarify.resolve(original, {}, "Count the statuses.", messages.append,
                              lambda: {"answers": ["A B", "A is ready, B is waiting"]})
    message, = messages
    assert message["questions"][0].startswith("Please paste the entries")
    assert "file path" not in str(message) and "zeros" not in str(message)
    assert "blank" in message["explanations"][0] and "definitions" in message["explanations"][1]
    assert [row["question"] for row in answers] == original
    message, _ = clarify.present(["Can you upload the file or give a local path?"],
                                 {"context": "Upload your file."}, "Check this column.")
    assert "paste" in message["questions"][0] and "cannot open" in message["explanations"][0]
    assert "local path" not in str(message)


def test_question_with_an_explicit_blank_marker_remains_actionable():
    q = "Please paste the entries, writing [blank] for each empty row."
    message, _ = clarify.present([q], {"reason": "The report contains empty rows."}, "Count rows.")
    assert message["questions"] == ["Please paste the entries, writing “blank” for each empty row."]
    assert not clarify.clean("Please paste [transcript] here.")
    assert not clarify.clean("Enter [blank] or /work/private.txt")
    assert not clarify.clean("Enter [missing] and password")
    assert not clarify.clean("Use [blank] plus {{value}}")


def test_space_prompts_collect_related_definitions_without_changing_cli(monkeypatch):
    from aso_agents.pipeline import model_calls
    agent = model_calls.request_workbench_agent
    original = agent.instructions
    seen = []
    async def ask(**kwargs):
        seen.append(kwargs["agent"].instructions)
        assert kwargs["prompt"] == "My text"
        return {}
    monkeypatch.setattr(model_calls, "_run_schema_validated_agent_once", ask)
    monkeypatch.setenv("MODAL_ASO_SPACE_QUESTIONS", "1")
    asyncio.run(model_calls._run_request_workbench_agent_once("My text"))
    monkeypatch.delenv("MODAL_ASO_SPACE_QUESTIONS")
    asyncio.run(model_calls._run_request_workbench_agent_once("My text"))
    assert "symbol key belongs in one field" in seen[0] and "independent inputs separate" in seen[0]
    assert "explicit marker" in seen[0] and "Never ask for blank lines" in seen[0]
    assert "original observations" in seen[0] and "independent total to check" in seen[0]
    assert "common formatting instructions" in seen[0] and "each list's name from the entries" in seen[0]
    assert seen[1] == agent.instructions == original


def test_live_question_details_are_bound_by_reviewed_index_and_cleared_each_round(monkeypatch):
    from aso_agents.pipeline import clarifications, model_calls, planning_agents
    monkeypatch.setenv("MODAL_ASO_SPACE_QUESTIONS", "1")
    questions = ["Please provide the marks.", "Which format?", "What do the marks mean?"]
    plan = dict(status="need_clarification", questions=questions, request_envelope=None)

    async def review(**kwargs):
        schema = kwargs["schema"]
        assert "question_details" in schema["required"]
        assert "local file path" in kwargs["agent"].instructions
        assert "original entries" in kwargs["agent"].instructions
        assert "what establishes the reference" in kwargs["agent"].instructions
        details = [
            dict(question_index=2, reason="The marks are team codes.", why_this_matters="Their meaning sets the categories."),
            dict(question_index=1, reason="Unused.", why_this_matters="Unused."),
            dict(question_index=0, reason="", why_this_matters="Each mark supplies one observation."),
        ]
        result = dict(blocking_question_indexes=[2, 0], additional_blocking_questions=[],
                      question_details=details, reason="I need your marks and their definitions.")
        validate = kwargs["contract_validator"]
        assert not validate(result)
        assert validate(dict(result, question_details=[{}]))
        repeated = dict(result, question_details=[
            dict(d, why_this_matters=f"I will count the entries unique to version {i}.")
            for i, d in enumerate((details[0], details[2]))])
        assert "distinct purpose" in validate(repeated)[0]
        assert not validate(repeated) and validate({})
        return result

    monkeypatch.setattr(model_calls, "_run_schema_validated_agent_once", review)
    first = asyncio.run(planning_agents._review_request_clarifications_if_needed("Count the marks.", plan))
    assert first["questions"] == questions[::2]
    def validation(payload):
        return model_calls._request_parse_contract_errors(payload, reused_envelope_preseed=False)
    assert not validation(first)
    assert model_calls._request_workbench_contract_errors(first)
    detail = first["question_details"][0]
    assert validation(dict(first, question_details=[detail, detail]))
    assert validation(dict(first, question_details=[dict(detail, question="Old question?")]))
    assert validation(dict(first, question_details=[dict(detail, extra=True)]))
    assert validation(dict(first, unexpected=True))
    state = {}
    def show(payload):
        pending = payload["questions"]
        clarifications._update_goal_intake_clarification_from_payload(state, payload, pending)
        context = clarifications._pending_clarification_request_from_state({"clarification": state}, pending)
        return clarify.present(pending, context, "Count the marks.")[0]
    message = show(first)
    assert message["background"] == "I need your marks and their definitions."
    assert message["explanations"] == ["Each mark supplies one observation.",
                                       "The marks are team codes. Their meaning sets the categories."]
    assert "Unused" not in str(message)
    later = show(dict(questions=questions[::2], reason="The marks have changed."))
    assert "question_details" not in state and "team codes" not in str(later)
    monkeypatch.delenv("MODAL_ASO_SPACE_QUESTIONS")
    schema = model_calls._request_clarification_review_schema(3)
    assert not planning_agents._space_question_instructions(schema, questions)
    assert "question_details" not in schema["properties"]


def test_worker_reads_bursts_and_stages_a_random_private_file(tmp_path, monkeypatch):
    def controller(directory, data, plan, log_path):
        files = list(directory.iterdir())
        assert len(files) == 1 and files[0].read_bytes() == DNA
        assert files[0].name.startswith("upload-") and files[0].suffix == ".dna"
        assert files[0].name != upload()["filename"]
        return [sys.executable, "-B", "-c", """
import json, sys
p = json.loads(sys.stdin.readline())
assert 'attachment' not in p and p['upload_path'].startswith('/work/upload-')
for line in ('Mapping transcripts and target sites.', 'Writing the report.'):
    print(json.dumps(dict(status="progress",line=line)))
print(json.dumps(dict(status="question",questions=['Which?'])), flush=True)
assert json.loads(sys.stdin.readline())["answers"] == ["A"]
print(json.dumps(dict(status="complete",report="OK")), flush=True)
"""]
    monkeypatch.setattr(worker, "controller", controller)
    seen = []

    def exchange(row):
        seen.append(row)
        return {"answers": ["A"]} if row["status"] == "question" else {}

    for cancel in (False, True):
        with worker.launch(tmp_path, tmp_path, upload()) as proc:
            if cancel:
                assert worker.serve(proc, lambda _: {"cancel": True}, [], timeout=3)["status"] == "cancelled"
            else:
                assert worker.serve(proc, exchange, [], timeout=3)["status"] == "complete"
                assert [row.get("id") for row in seen] == [1, 2, None, None]
        assert not list(tmp_path.iterdir())


def test_why_is_bound_to_question_and_round():
    desk = start()
    ticket = claim(desk)
    questions = ["Which species?", "Which cell type?"]
    fields = dict(reason="The sample label is ambiguous.", question_details=[
        dict(question=questions[1], reason="Two cell types were named.", why_this_matters="This sets the tissue filter."),
        dict(question=questions[0], reason="No organism was named.", recommendation="Name the source organism.")])
    message, _ = clarify.present(questions, fields, "Example")
    assert message["background"] == fields["reason"]
    first, second = message["explanations"]
    assert "organism" in first and "cell types" in second and "filter" in second
    assert "organism" not in second
    with pytest.raises(HTTPException):
        desk.worker(dict(ticket, **{**message, "explanations": [first]}))
    assert desk.worker(dict(ticket, **message)) == {}
    view = desk.browser("status", KEY)
    assert view["round"] == 1 and view["explanations"] == [first, second]
    assert view == desk.browser("status", KEY)
    answers = dict(KEY, round=1, answers=["first", "second"])
    assert "background" not in desk.browser("answer", answers)
    with pytest.raises(HTTPException):
        desk.worker(dict(ticket, status="question", questions=["Different?"]))
    assert desk.worker(dict(ticket, **message)) == {"answers": answers["answers"]}
    desk.worker(dict(ticket, status="running"))
    next_message, _ = clarify.present(["Which file annotation?"], {}, "Example")
    desk.worker(dict(ticket, **next_message))
    with pytest.raises(HTTPException):
        desk.browser("answer", dict(KEY, round=1, answers=["earlier"]))
    next_view = desk.browser("status", KEY)
    assert next_view["round"] == 2 and not next_view["background"]
    assert "organism" not in json.dumps(next_view) and "annotation" in next_view["explanations"][0]


def test_transcript_suggestion_requires_evidence_and_preserves_the_cli_question():
    question = "For isoform 'full length SMN2', should I use transcript ENST00000000001?"
    request = "What does full length SMN2 mean for exon 7?"
    choice = dict(isoform_label="full length SMN2", transcript_id="ENST00000000001",
                  versioned_id="ENST00000000001.3", display_name="Example-201", lookup_source="Test release 42",
                  feature="retaining exon 7", equal_matches=True, is_default=True)
    fields = dict(kind="isoform_transcript_confirmation", transcript_choices=[choice],
                  context="method=placeholder; confidence=internal; rationale=/work/x")
    message, opened = clarify.present([question], fields, request)
    assert not opened and "Example-201 (ENST00000000001.3)" in message["questions"][0]
    why = message["explanations"][0]
    assert all(word in why for word in ("full length SMN2", "exon 7", "several", "Test release 42", "default", "limits"))
    for change in ({"is_default": False}, {"lookup_source": ""}, {"feature": ""}, {"confidence": "unverified"},
                   {"versioned_id": "ENST99999999999.5"}):
        fields["transcript_choices"] = [{**choice, **change}]
        message, opened = clarify.present([question], fields, request)
        assert opened == {0} and message["questions"] == ["What do you mean by “full length SMN2”?"]
        assert "exon 7" in message["explanations"][0]
        assert not any(word in json.dumps(message) for word in ("ENST", "Example-201", "default", "method=", "internal"))
    sent = []
    replies = iter([{"answers": ["yes"]}, {"answers": ["All forms"]}])
    assert clarify.resolve([question], fields, request, sent.append, replies.__next__) == [
        {"question": question, "answer": "All forms"}]
    assert len(sent) == 2


def test_real_confirmation_round_carries_its_lookup_fields(monkeypatch, tmp_path):
    from aso_agents import pipeline_tools
    from aso_agents.pipeline import stage
    pending = dict(isoform_label="TEST-201", display_name="TEST-201",
                   suggested_transcript_id="ENST00000000002", versioned_id="ENST00000000002.6",
                   lookup_source="GENCODE v42", method="auto", confidence="medium")
    monkeypatch.setattr(stage, "_goal_payload_context", lambda _: {
        "final_payload": {}, "structured_goal": {"pending_isoform_transcript_confirmations": [pending]}})
    result = pipeline_tools._clarification_request_from_state({"run_dir": str(tmp_path)})
    message, opened = clarify.present(result["questions"], result, "Check TEST-201")
    assert not opened and "GENCODE v42" in message["explanations"][0]
    assert "ENST00000000002.6" in message["questions"][0]
    assert "confidence=" not in json.dumps(message)


def test_original_artwork_is_not_recreated():
    root = Path(__file__).parents[1]
    html = (root / "deployment/space/site/index.html").read_text()
    for name in ["mechanisms.png", "mechanisms-mobile.png"]:
        assert name in html and (root / "docs/assets" / name).read_bytes().startswith(b"\x89PNG")
    assert 'maxlength="4000"' in html and "img-src 'self'" in html
    assert not any(label in html for label in ("Research question", "Private workspace", "Interpret a report",
                                               "Compare measurements", "Research use only"))


def test_upgraded_pilot_revalidates_the_page_and_avoids_previous_asset_urls():
    async def check():
        transport = httpx.ASGITransport(app=server.create_app(TOKEN))
        async with httpx.AsyncClient(transport=transport, base_url="http://space") as client:
            page = await client.get("/?ui=2")
            assert "no-cache" in page.headers["cache-control"]
            # Older releases served the bare asset URLs without a cache policy.
            for name in ("style.css", "app.js"):
                url = re.search(r'(?:src|href)="(' + re.escape(name) + r'\?v=[^"]+)"', page.text)[1]
                asset = await client.get("/" + url)
                assert asset.status_code == 200 and "no-cache" in asset.headers["cache-control"]
                cached = await client.get("/" + url, headers={"If-None-Match": asset.headers["etag"]})
                assert cached.status_code == 304 and "no-cache" in cached.headers["cache-control"]
            # Even a failed stylesheet must not expose 2180px artwork or 300px icons.
            for tag, limit in (("source", 288), ("img", 600), ("svg", 20)):
                tags = re.findall("<" + tag + r"\b[^>]*>", page.text)
                assert tags and all(int(re.search(r'width="(\d+)"', item)[1]) <= limit for item in tags)
    asyncio.run(check())


def test_numbered_scope_choices_stay_with_the_question(monkeypatch, tmp_path):
    from aso_agents import pipeline_tools
    from aso_agents.pipeline import stage
    goal = dict(gene_symbol="TEST", intent="splice_modulation", isoform_scope_source="resolver_inferred",
                isoform_transcripts={"Product A": {}, "Product B": {}},
                splice_isoform_objectives=[{"label": "Product A"}, {"label": "Product B"}])
    monkeypatch.setattr(stage, "_goal_payload_context", lambda _: {"final_payload": {}, "structured_goal": goal})
    context = pipeline_tools._clarification_request_from_state({"run_dir": str(tmp_path)})
    message, _ = clarify.present(context["questions"], context, "Compare both products.")
    assert "1) Product A" in message["background"] and "2) Product B" in message["background"]
    assert len(set(message["explanations"])) == len(message["questions"]) == 2
    assert "number" in message["questions"][1]


def test_explanation_keeps_both_choices_without_adding_a_fourth_sentence():
    question = "Should I limit the comparison?"
    context = dict(reason="You said about four.",
                   why_this_matters="A cap excludes extra entries. A preference permits alternatives.")
    assert clarify.explain(question, context, "") == "You said about four. " + context["why_this_matters"]
    context["recommendation"] = "You can choose a cap."
    assert clarify.explain(question, context, "") == "You said about four. " + context["why_this_matters"]
    context.pop("recommendation")
    context["why_this_matters"] = "A cap excludes extra entries. Use ENST00000000001.3."
    assert "ENST" not in clarify.explain(question, context, "")


def test_missing_table_inputs_get_instructions_instead_of_internal_review_notes():
    first = "Please paste the numeric column you want summarized (one value per row)."
    second = "Which column should I use for the total?"
    internal = "The proposed question is blocking because the sandbox analysis needs the user to supply data."
    detail = dict(question=first, reason=internal, why_this_matters=internal, recommendation=internal)
    message, _ = clarify.present([first, second], dict(context=internal, question_details=[detail]), "Check the table.")
    assert "background" not in message and internal not in str(message)
    entry, choice = message["explanations"]
    assert "values" in entry and "missing" in entry and "zeros" in entry and "option" not in entry
    assert "which entries" in choice and "zeros" not in choice
    single, _ = clarify.present([first], dict(reason=internal, context=internal), "Check the table.")
    assert single["explanations"] == [entry] and "background" not in single
    useful = "The copy you pasted only has headers."
    assert clarify.explain(first, {"reason": useful}, "").startswith(useful)
    assert "sandbox" not in clarify.explain("Which species?", {"reason": internal}, "")
    audit = "The status-letter mapping depends on user-local facts absent from a configured public source."
    why = clarify.explain("What does each status letter mean?", {"reason": audit}, "")
    assert "code" in why and "user-local" not in why


def test_transcript_context_rejects_mixed_versions_and_internal_suggestions():
    question = "For isoform 'TEST-201', should I use transcript ENST00000000002.4?"
    choice = dict(isoform_label="TEST-201", transcript_id="ENST00000000002.4", versioned_id="ENST00000000002.5",
                  display_name="TEST-201", lookup_source="Test catalog")
    message, opened = clarify.present([question], dict(transcript_choices=[choice]), "TEST-201")
    assert opened == {0} and "ENST" not in str(message)
    question = "Which transcript should I use?"
    fields = dict(recommendation="Use ENST00000000002.4.", why_this_matters="method=llm; raw=/work/private")
    message, _ = clarify.present([question], fields, "Compare RNA forms.")
    assert not any(s in str(message) for s in ("ENST", "method=", "/work"))


def test_attachment_reader_accepts_validated_fixture_and_does_not_log_it(tmp_path):
    pytest.importorskip("snapgene_reader")
    from aso_agents.intake.snapgene import _detect_snapgene_paths
    from aso_agents.snapgene_ingestion import load_snapgene_exons
    path = tmp_path / ("upload-" + "a"*24 + ".dna")
    path.write_bytes(protocol.decode_dna(upload()["attachment"]))
    assert _detect_snapgene_paths(f'Attached SnapGene file: "{path}"') == [str(path)]
    assert len(load_snapgene_exons(path)) == 1
    message, _ = clarify.present(["Which file annotation?"], {"context": str(path)}, "Read the attachment.")
    assert str(path) not in str(message)
