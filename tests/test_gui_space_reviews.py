"""Offline review protocol, real candidate handoffs and browser controls."""
import base64
import json
from pathlib import Path
import shutil

import pytest

from aso_agents import design_review
from deployment.space import protocol

pytest.importorskip("starlette")
from starlette.exceptions import HTTPException
from deployment.space.server import Desk
from deployment.worker import journal, worker


KEY = {"key": "c"*64}
READY = {"ready": True, "reviews": True}
PLAN = {"kind": "plan", "fields": [["Target", "Example"]]}
ROWS = dict(kind="candidates", title="Example", profile="Example", axis="TX · cDNA", first=0,
            total=3, retained=0, exons=[[1, 80, "1"]],
            rows=[[str(i), i+1, i+20, "N"*20, 0] for i in range(3)])


def start(**kwargs):
    desk = Desk()
    desk.worker(READY)
    desk.browser("submit", dict(KEY, request="Demonstration", **kwargs))
    claim = desk.worker(READY)
    assert claim.get("reviews", False) is kwargs.get("reviews", True)
    return desk, lambda status, **fields: desk.worker(dict(fields, status=status, ticket=claim["ticket"]))


def test_decisions_bound_to_one_job_and_one_round():
    desk, event = start()
    with pytest.raises(HTTPException):
        event("review", review=ROWS)
    assert event("review", review=PLAN) == {"round": 1}
    assert desk.browser("status", KEY)["review"] == PLAN
    with pytest.raises(HTTPException):
        desk.browser("decide", dict(KEY, action="revise", round=1, note=" "))
    with pytest.raises(HTTPException):
        desk.browser("answer", dict(KEY, round=1, answers=["yes"]))
    with pytest.raises(HTTPException):
        event("complete", report="Premature")
    assert event("running") == {}
    assert event("review_wait", round=1) == {}
    desk.browser("decide", dict(KEY, round=1, action="approve"))
    assert event("review_wait", round=1)["decision"]["action"] == "approve"
    event("running")
    assert event("review", review=ROWS) == {"round": 2}
    assert "review" not in desk.browser("status", dict(KEY, seen_review=2))
    assert desk.browser("status", KEY)["review"] == ROWS
    for fields in [dict(round=1), dict(key="e"*64), dict(selection="AA=="), dict(selection="/w=="),
                   dict(selection="AQI="), dict(selection="x"), dict(action="bogus")]:
        bad = {**KEY, "round": 2, "action": "approve", "selection": "AQ==", **fields}
        with pytest.raises(HTTPException):
            desk.browser("decide", bad)
    choice = dict(KEY, round=2, action="approve", selection="BQ==")
    desk.browser("decide", choice)
    with pytest.raises(HTTPException):
        desk.browser("decide", choice)
    assert event("review_wait", round=2)["decision"]["selection"] == "BQ=="
    event("running")
    assert not desk.jobs[KEY["key"]].review and not desk.jobs[KEY["key"]].decision
    event("complete", report="Example")
    assert "review" not in desk.browser("status", KEY)


def test_automatic_and_legacy_workers_never_claim_a_required_review():
    desk, event = start(reviews=False)
    with pytest.raises(HTTPException):
        event("review", review=PLAN)
    event("complete", report="No review")
    desk = Desk()
    desk.worker(READY)
    desk.browser("submit", dict(KEY, request="Example"))
    assert desk.worker(dict(ready=True)) == {}
    assert desk.browser("status", KEY)["status"] == "paused"


@pytest.mark.parametrize("action", ["revise", "deny", "cancel"])
def test_review_cannot_resume_after_denial_or_reuse_a_previous_acceptance(action):
    desk, event = start()
    event("review", review=PLAN)
    desk.browser("decide", dict(KEY, action="approve", round=1))
    event("running")
    event("review", review=ROWS)
    if action == "cancel":
        desk.browser("cancel", KEY)
        assert event("review_wait", round=2) == {"cancel": True}
    else:
        desk.browser("decide", dict(KEY, action=action, round=2, note="A different reference"))
        assert event("review_wait", round=2)["decision"]["action"] == action
        if action == "revise":
            event("running")
            with pytest.raises(HTTPException):
                event("review", review=ROWS)
            assert event("review", review=PLAN) == {"round": 3}
        else:
            with pytest.raises(HTTPException):
                event("running")
    event("cancelled")
    assert not desk.jobs[KEY["key"]].review


def test_handling_review_without_a_key_in_demo_mode(monkeypatch):
    desk, event = start()
    monkeypatch.setattr(worker, "sleep", lambda _: None)
    rounds = []

    def exchange(message):
        result = event(**message)
        if message["status"] == "review":
            review = message["review"]
            rounds.append(review["kind"])
            selection = {} if review["kind"] == "plan" else {"selection": "AQAAAAAA"}
            desk.browser("decide", dict(KEY, action="approve", round=result["round"], **selection))
        elif message["status"] == "question" and not result:
            desk.browser("answer", dict(KEY, answers=["reply"], round=3))
        return result

    answer = worker.run_request(None, None, "test", exchange, (), journal.OFF, reviews=True)
    assert answer["status"] == "complete" and rounds == ["plan", "candidates"]
    exchange(answer)


def test_candidate_preview_has_no_tool_payload_and_preserves_input_order():
    seen = []
    def respond(item):
        assert protocol.valid_review(item)
        seen.append(item)
        if item["kind"] == "plan":
            return dict(action="approve")
        return dict(action="approve", selection="BA==")

    goal = dict(gene_symbol="Example", intent="binding", transcript_id="TX.1",
                notes="/work/request.txt", chemistry={"recommendation": {"CHEMISTRY":"example", "length":22}})
    rows = [dict(name=str(i), sequence="N"*20, debug="/work/job") for i in range(3)]
    with design_review.isolated_review(respond) as reviewer:
        reviewer.plan("a", goal, supplied=True)
        reviewer.plan("a", goal, supplied=True)
        assert reviewer.choose(rows, title="Provided") == [rows[2]]
        reviewer.plan("a", dict(goal, transcript_id="TX.2"), supplied=True)
    assert [item["kind"] for item in seen] == ["plan","candidates","plan"]
    assert "/work" not in json.dumps(seen) and "TX.2" in json.dumps(seen[2])
    assert not seen[1]["axis"] and seen[1]["rows"][0][1:3] == [None,None]
    assert design_review.current() is None


def test_no_truncation_across_large_review_batches():
    def respond(item):
        assert protocol.valid_review(item)
        if item["kind"] == "plan":
            return dict(action="approve")
        bits = bytes(1250) if item["first"] == 0 else b"\1"
        return dict(action="approve", selection=base64.b64encode(bits).decode())

    rows = [dict(id=i) for i in range(10001)]
    with design_review.isolated_review(respond) as reviewer:
        reviewer.plan("job", {"species": "test"})
        assert reviewer.choose(rows, title="Example") == [rows[-1]]


def test_gapmer_job_is_subset_before_folding_and_scoring(tmp_path, monkeypatch):
    from aso_agents.intake import catalog, tile_files
    from aso_agents.pipeline import gapmer, stage, tiling
    entry = dict(transcript_id="TX", metadata={"versioned_id":"TX.2"}, chrom="chr1", strand="-",
                 exons_tx=[dict(start=500, end=512, index=1), dict(start=24, end=37, index=2)])
    goal = dict(gene_symbol="Example", intent="knockdown", species="human", chemistry="5-10-5",
                isoform_transcripts={"TX":entry}, all_transcripts_full={"TX":entry}, transcript_id="TX")
    region = ["TX", 1, 25, "test", 0, "+"]
    job = dict(job_id="example", isoform_label="TX", region_rows=[region], tile_overlap_requirement="full_containment")
    goal.update(gapmer_design_jobs=[job], gapmer_region_bed={"rows":[region]})
    (tmp_path/"structured_goal.json").write_text(json.dumps(goal))
    state = tmp_path/"run_state.json"
    state.write_text(json.dumps(dict(run_dir=str(tmp_path), phase="gapmer_regions_ready", status="gapmer_regions_ready")))
    monkeypatch.setattr(stage.clarification_rules, "_reject_disallowed_tool_call", lambda **k: None)
    monkeypatch.setattr(stage, "_resolve_intent_knockdown", lambda *_: True)
    monkeypatch.setattr(stage, "_promote_atomic_status", lambda **kw: kw["extra"])
    monkeypatch.setattr(catalog, "_build_isoform_cdna_sequences", lambda *a,**kw: {"TX":"N"*27})
    folded = []
    def fold(rows):
        folded.extend(row["Start"] for row in rows)
        return len(rows)
    monkeypatch.setattr(tile_files, "_annotate_tile_rows_with_rnafold", fold)
    def approve(review):
        assert protocol.valid_review(review)
        assert not folded
        if review["kind"] == "plan":
            return dict(action="approve")
        assert review["axis"] == "TX.2 · cDNA"
        assert review["exons"] == [[1,13,"1"],[14,27,"2"]]
        assert [r[1] for r in review["rows"]] == [2,3,4,5,6]
        return dict(action="approve", selection="EQ==")
    with design_review.isolated_review(approve):
        result = gapmer.tool_run_gapmer_tiling(state_path=str(state))
    assert result.get("row_count") == 2, result
    assert folded == [2,6]
    saved = tiling._load_goal_context_from_run_dir(str(tmp_path))["final_payload"]
    job_result = saved["gapmer_tiling_results_by_job"]["example"]
    assert "json_path_unfiltered" not in job_result
    for table in (result,job_result):
        assert [row["Start"] for row in json.loads(Path(table["json_path"]).read_text())["rows"]] == [2,6]


def test_mature_rna_junctions_are_screened_only_after_review(tmp_path, monkeypatch):
    from aso_agents.intake import runtime
    from aso_agents.mature_steric import build_tiles
    from test_mature_steric_geometry import fixture

    goal, program, _ = fixture()
    selection = dict(transcript_label="primary", transcript_id="TXA.3",
                     search_rows_cdna=[["TXA.3", 10, 33, "target", 0, "+"]], constraint_filters_cdna=[])
    job = dict(program, job_id="example", selection_meta=dict(region_constraints={"mature_rna":selection}))
    monkeypatch.setattr(runtime, "_build_isoform_cdna_sequences", lambda *a, **k: {"primary":"N"*60})
    seen = []
    monkeypatch.setattr(runtime, "_format_idt_and_synthesis", lambda *a: ("fixture", "N"*20, ""))
    monkeypatch.setattr(runtime, "_annotate_tile_rows_with_rnafold", lambda rows: seen.append(len(rows)))
    def screen(path, *args):
        seen.extend(row["Start"] for row in json.loads(Path(path).read_text())["rows"])
        return {"status":"complete"}
    monkeypatch.setattr(runtime, "_annotate_gapmer_off_targets", screen)
    def decide(item):
        assert protocol.valid_review(item)
        if item["kind"] == "plan":
            return {"action":"approve"}
        assert not seen
        assert item["axis"] == "TXA.3 · cDNA"
        assert item["exons"] == [[1,20,"1"], [21,60,"2"]]
        return {"action":"approve", "selection":"Ag=="}
    with design_review.isolated_review(decide) as reviewer:
        reviewer.plan(tmp_path, goal)
        result = build_tiles(runtime, goal, job, {"length":20}, str(tmp_path))
    assert result["row_count"] == 1 and seen == [1,12]


def test_controller_honors_revisions_and_does_not_log_private_feedback(monkeypatch, tmp_path):
    from aso_agents import cli
    from deployment.worker import run
    monkeypatch.chdir(tmp_path)
    # Restore the process environment changed by the normally isolated controller.
    import os
    monkeypatch.setattr(run, "os", type("Env", (), {"environ":dict(os.environ)})())
    history = []
    private = "change the reference to TX2"
    def attempt(argv, *, result_callback, **kwargs):
        history.append(argv)
        gate = design_review.current()
        assert gate
        gate.plan(tmp_path, dict(transcript_id=f"TX{len(history)}"))
        rows = gate.choose([{"name":"A"},{"name":"B"}], title="Example")
        assert rows == [{"name":"B"}]
        path = tmp_path/"runs"/"sample"
        path.mkdir(parents=True)
        (path/"report.md").write_text("Finished")
        result_callback({"status":"completed","run_dir":str(path)})
    monkeypatch.setattr(cli, "_run", attempt)
    decisions = iter([{"action":"approve"}, {"action":"revise","note":private},
                      {"action":"approve"}, {"action":"approve","selection":"Ag=="}])
    log = journal.Journal.start(tmp_path, "demo")
    sent = []
    run.execute(dict(model="example", endpoint="test", request="example", key="offline", no_budget=True, reviews=True),
                sent.append, lambda:{"decision":next(decisions)}, log)
    assert private not in log.path.read_text() and private not in json.dumps(sent)
    assert len(history) == 2 and history[0][1] != history[1][1] and private in history[1][-1]
    assert [m["review"]["kind"] for m in sent if "review" in m] == ["plan","candidates"]*2
    assert sent[-1]["status"] == "complete" and "1 of 2 approved" in sent[-1]["report"]
    assert not design_review.current()


def test_review_controls_offline_browser():
    playwright = pytest.importorskip("playwright.sync_api")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        pytest.skip("Needs a local Chromium browser")
    site = Path(__file__).parents[1]/"deployment"/"space"/"site"
    with playwright.sync_playwright() as browser:
        chromium = browser.chromium.launch(executable_path=chrome, chromium_sandbox=True)
        page = chromium.new_page(viewport={"width": 390, "height": 844})
        def local(route):
            file = route.request.url.removeprefix("http://space/").split("?")[0]
            if file == "api/availability":
                route.fulfill(json={"status":"ready","reviews":True})
            elif file in ("index.html","app.js","review.js","report.js","style.css"):
                route.fulfill(path=site/file)
            else:
                route.abort()
        page.route("**/*", local)
        page.goto("http://space/index.html")
        assert page.is_checked("#manual")
        job = dict(status="review", round=2, review=ROWS)
        page.evaluate("job => show(job)", job)
        assert page.is_hidden("#activity") and page.is_hidden("#dots")
        assert page.evaluate("document.body.scrollWidth === innerWidth")
        page.fill("#from", "22")
        assert page.inner_text("#counts") == "3 of 3 selected"
        page.click("#keep")
        assert page.inner_text("#counts") == "1 of 3 selected"
        page.evaluate("() => show({status:'review',round:2})")
        assert page.input_value("#from") == "22"
        assert page.locator("#plot svg").count() == 1
        page.click("#revise")
        assert not page.is_enabled("#approve")
        page.fill("#change","New plan")
        assert page.is_enabled("#approve")
        page.click("#revise")
        page.evaluate("() => show({status:'cancelled'})")
        assert page.is_hidden("#review") and not page.locator("#items input").count()
        chromium.close()


def test_gapmer_approve_all_and_automatic_have_identical_rows(tmp_path, monkeypatch):
    from aso_agents.intake import catalog, tile_files, annotation
    transcript = dict(transcript_id="TX", exons_tx=[dict(start=1,end=25,index=1)])
    goal = {"gene_symbol":"Example","species":"human","chemistry":"5-10-5"}
    monkeypatch.setattr(catalog, "_build_isoform_cdna_sequences", lambda *a, **k: {"TX":"N"*25})
    monkeypatch.setattr(tile_files, "_compute_rnafold_metrics", lambda *a: (True, 0.0, "."*20))
    calls = []
    index = annotation._build_gapmer_kmer_index_by_len
    def indexed(*args):
        calls.append("index")
        return index(*args)
    monkeypatch.setattr(annotation, "_build_gapmer_kmer_index_by_len", indexed)
    def generate(directory):
        return tile_files._build_cdna_gapmer_tiles(goal, {"TX":transcript}, "TX", None, str(directory))["json_path"]
    auto = generate(tmp_path/"auto")
    assert calls == ["index"]
    calls.clear()
    def respond(review):
        assert not calls
        return dict(action="approve", selection="Pw==")
    with design_review.isolated_review(respond) as reviewer:
        reviewer.plan(tmp_path, goal)
        path = generate(tmp_path/"review")
        assert not calls
        assert reviewer.gapmers(path, transcript, "example", path) == 6
    assert calls == ["index"] and Path(path).read_bytes() == Path(auto).read_bytes()


def test_steric_review_uses_a_separate_ordered_input(tmp_path):
    import gzip
    from shlex import split
    from Bio import SeqIO
    from aso_agents.pipeline.review_steric import preview_path, reviewed_command
    root = tmp_path/"test files"
    config = {"output_dir":str(root), "bed_path":str(root/"sample.bed")}
    source = preview_path(config)
    source.parent.mkdir(parents=True)
    with gzip.open(source, "wt") as handle:
        for i in range(3):
            handle.write(f">id=sample|pos=chr1:{i+11}-{i+30}:-|gc=0.00|pc=0\n" + "N"*20 + "\n")
    before = source.read_bytes()
    def decide(item):
        if item["kind"] == "plan":
            return {"action":"approve"}
        assert protocol.valid_review(item) and "genomic" in item["axis"] and "- strand" in item["axis"]
        assert item["exons"] == [[10,50,"1"]]
        return {"action":"approve", "selection":"BQ=="}
    goal = {"isoform_transcripts":{"sample":{"id":"TX","chrom":"chr1","exons_tx":[dict(index=1,start=10,end=50)]}}}
    with design_review.isolated_review(decide) as reviewer:
        reviewer.plan(root, goal)
        command = reviewed_command("workflow", config, {}, goal, reviewer)
    target = Path(split(command)[-1].split("=",1)[1])
    assert target != source and before == source.read_bytes()
    with gzip.open(target, "rt") as handle:
        assert [row.id.split("|")[1] for row in SeqIO.parse(handle,"fasta")] == ["pos=chr1:11-30:-","pos=chr1:13-32:-"]


def test_supplied_set_review_precedes_mapping(monkeypatch, tmp_path):
    from aso_agents.pipeline import evaluation as ev
    from aso_agents.intake import runtime
    monkeypatch.setattr(ev.screening_inputs, "_complete_task_evaluation_scope",
                        lambda *a: {"context":{"species":"human","gene_symbol":"TEST"}})
    monkeypatch.setattr(ev.task_results, "_candidate_run_dirs_for_task", lambda *_: [])
    monkeypatch.setattr(ev.runtime_services, "_goal_runtime_module", lambda:runtime)
    entry = dict(transcript_id="TX", metadata={"versioned_id":"TX.1", "species":"human"}, strand="+", chrom="chr1",
                 exons_tx=[dict(start=1,end=40,index=1)])
    catalog = {"TX":entry}
    monkeypatch.setattr(ev.screening_inputs, "_ensure_eval_transcript_catalog", lambda *_: (catalog,catalog,[]))
    monkeypatch.setattr(ev.screening_inputs, "_choose_eval_transcript", lambda *_: ("TX","TX",entry))
    monkeypatch.setattr(runtime, "_load_genome_fasta", lambda *_: None)
    monkeypatch.setattr(runtime, "_load_all_transcripts_for_gene", lambda *_: catalog)
    monkeypatch.setattr(runtime, "_build_isoform_cdna_sequences", lambda *a, **k: {})
    monkeypatch.setattr(ev.screening_inputs, "_build_sequence_mapping_hits", lambda **kw: pytest.fail("mapping started"))
    seen = []
    def decide(item):
        seen.append(item["kind"])
        assert protocol.valid_review(item)
        return {"action":"approve" if item["kind"]=="plan" else "deny"}
    with design_review.isolated_review(decide), pytest.raises(design_review.ReviewStop) as failure:
        ev._evaluate_existing_asos_payload(state={}, request_envelope={}, run_dir=str(tmp_path), task_id="test",
                                           provided_asos_override=[dict(name="example",sequence="N"*20)])
    assert failure.value.action == "deny" and seen == ["plan","candidates"]


def test_completed_transcript_only_job_does_not_request_a_second_review(tmp_path):
    from aso_agents.pipeline.tiling import _steric_tiling_physical_results_present
    group = dict(group_id="test",output_dir=str(tmp_path))
    artifact = tmp_path/"approved.json"
    result = dict(group_id="test", candidate_substrates=["mature_rna"], json_path=str(artifact))
    assert not _steric_tiling_physical_results_present([group],[result])
    artifact.write_text('{"rows":[]}')
    assert _steric_tiling_physical_results_present([group],[result])
    assert not _steric_tiling_physical_results_present([group],[dict(result,group_id="other")])
