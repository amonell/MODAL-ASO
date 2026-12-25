"""The private Space and worker must run offline without credentials or model traffic."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

pytest.importorskip("starlette")
from starlette.exceptions import HTTPException

from deployment.space import server
from deployment.worker import budget, run, worker
from aso_agents import evaluation_cost


KEY = "a" * 64
TOKEN = "b" * 64


def queued():
    desk = server.Desk()
    desk.worker({"ready": True})
    desk.browser("submit", {"key": KEY, "request": "Example"})
    return desk


def test_worker_and_browser_do_not_share_tokens():
    async def check():
        transport = httpx.ASGITransport(app=server.create_app(TOKEN))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for file in ["", "style.css", "app.js", "review.js", "report.js", "mechanisms.png", "mechanisms-mobile.png"]:
                assert (await client.get("/" + file)).status_code == 200
            assert (await client.get("/server.py")).status_code == 404
            assert (await client.post("/api/submit", json={})).status_code == 403
            assert (await client.post("/api/worker", json={})).status_code == 403
            auth = {"X-Worker-Token": TOKEN}
            body = {"ready": True}
            assert (await client.post("/api/worker", headers=auth, json=body)).json() == {}
            headers = {"X-Modal-ASO": "1"}
            response = await client.post("/api/submit", headers=headers, json={"key": KEY, "request": "Test"})
            assert response.headers["cache-control"] == "no-store"
            run_id = response.json()["run"]
            assert len(run_id) == 12
            assert response.json() == {"status": "waiting", "questions": [], "report": "", "run": run_id,
                                       "request": "Test"}
            claim = (await client.post("/api/worker", headers=auth, json=body)).json()
            assert claim["ticket"] != KEY and claim["request"] == "Test"
            assert claim["run"] == run_id
            assert (await client.post("/api/status", headers=headers, json={"key": claim["ticket"]})).status_code == 404
            assert (await client.post("/api/cancel", headers=headers, content="x")).status_code == 415
            for data in [[], {"key": 42}, {"key": "a" * 63}]:
                assert (await client.post("/api/status", headers=headers, json=data)).status_code == 400
            assert (await client.post("/api/submit", headers=headers, json={"text": "A"*120001})).status_code == 413
    asyncio.run(check())


def test_uncapped_or_inactive_worker_cannot_accept_requests():
    desk = server.Desk()
    for status in ("offline", "paused"):
        assert desk.browser("availability", {})["status"] == status
        with pytest.raises(HTTPException) as error:
            desk.browser("submit", {"key": KEY, "request": "Text"})
        assert error.value.status_code == 503
        desk.worker({"ready": False})


@pytest.mark.parametrize("request_text", ["", "   ", None, "x"*4001, "x\0y", [], "\ud800"])
def test_bad_input_never_reaches_worker(request_text):
    desk = server.Desk()
    desk.worker({"ready": True})
    with pytest.raises(HTTPException):
        desk.browser("submit", {"key": KEY, "request": request_text})
    assert desk.worker({"ready": True}) == {}


def test_single_claim_clarification_and_no_automatic_replay():
    desk = queued()
    data = {"key": KEY}
    assert desk.browser("submit", dict(data, request="Example"))["status"] == "waiting"
    with pytest.raises(HTTPException):
        desk.browser("submit", {"key": "0"*64, "request": "Other"})
    claim = desk.worker({"ready": True})
    assert desk.worker({"ready": True}) == {}
    q = {"ticket": claim["ticket"], "status": "question", "questions": ["Choose an input"]}
    assert desk.worker(q) == {}
    assert desk.browser("status", data)["questions"] == q["questions"]
    with pytest.raises(HTTPException):
        desk.browser("answer", dict(data, answers=[]))
    desk.browser("answer", dict(data, answers=["B"]))
    assert desk.worker(q) == {"answers": ["B"]}
    assert desk.worker({"ticket": claim["ticket"], "status": "running"}) == {}
    desk.worker({"ticket": claim["ticket"], "status": "complete", "report": "Example result"})
    assert desk.browser("status", data)["report"] == "Example result"
    assert desk.worker({"ready": True}) == {}
    assert desk.browser("submit", data)["status"] == "complete"
    with pytest.raises(HTTPException):
        server.Desk().browser("status", data)


def test_cancel_wins_race_with_completion():
    desk = queued()
    claim = desk.worker({"ready": True})
    desk.browser("cancel", {"key": KEY})
    assert desk.worker({"ticket": claim["ticket"], "status": "running"}) == {"cancel": True}
    desk.worker({"ticket": claim["ticket"], "status": "complete", "report": "late"})
    assert desk.browser("status", {"key": KEY}) == {
        "status": "cancelled", "report": "", "questions": [], "run": claim["run"]}


def test_worker_disconnect_expires_job_and_refuses_late_reply(monkeypatch):
    desk = queued()
    claim = desk.worker({"ready": True})
    start = desk.last_seen
    monkeypatch.setattr(server, "monotonic", lambda: start + 91)
    assert desk.browser("status", {"key": KEY})["status"] == "disconnected"
    assert desk.worker({"ready": True}) == {}
    with pytest.raises(HTTPException):
        desk.worker({"ticket": claim["ticket"], "status": "complete", "report": "too late"})
    monkeypatch.setattr(server, "monotonic", lambda: start + 3700)
    with pytest.raises(HTTPException):
        desk.browser("status", {"key": KEY})


META = dict(limit=50, limit_reset=None, limit_remaining=50, usage=0, is_management_key=False)


@pytest.mark.parametrize("change", [dict(limit=None), dict(limit=51), dict(limit=0), dict(limit_reset="monthly"),
                                     dict(is_management_key=True), dict(byok_usage=5), dict(limit_remaining=None),
                                     dict(limit_remaining=float("inf")), dict(usage=True)])
def test_wrong_or_renewing_key_fails_closed(change):
    with pytest.raises(ValueError):
        budget.validate_key({**META, **change})


def test_nonrenewing_project_cap_survives_restart_and_unknown_charges(monkeypatch, tmp_path):
    from aso_agents.provider_recovery import ProviderInterruption

    assert budget.validate_key(META)
    assert not budget.validate_key(dict(META, usage=49.99))
    assert not budget.validate_key(dict(META, limit_remaining=0))
    file = budget.initialize(tmp_path)
    assert json.loads(file.read_bytes())["maximum_usd"] == 50
    monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(file))
    with evaluation_cost.generation_budget("openrouter", budget.MODEL) as hold:
        hold.settle({"usage": {"input_tokens": 1, "output_tokens": 1, "cost": 0.05}})
    assert budget.available(file)
    for _ in range(int((budget.CEILING - budget.RESERVE / 5) / budget.RESERVE)):
        evaluation_cost.reserve("openrouter", budget.MODEL)
    assert not budget.available(budget.initialize(tmp_path))
    with pytest.raises(ProviderInterruption):
        evaluation_cost.reserve("openrouter", budget.MODEL)
    file.write_text('{"maximum_usd": 500}')
    with pytest.raises(ValueError):
        budget.available(file)
    with pytest.raises(ValueError):
        budget.initialize(tmp_path)


def test_changed_endpoint_or_price_blocks_new_work():
    row = dict(model_id=budget.MODEL, context_length=1048576, max_completion_tokens=943718,
               pricing={"prompt": "0.00000005", "completion": "0.0000003"}, tag=budget.ENDPOINT)
    budget.validate_catalog(dict(endpoints=[row]))
    for change in ({"tag": "different"}, {"context_length": 1048577},
                   {"pricing": {**row["pricing"], "completion": "1"}}):
        with pytest.raises(ValueError):
            budget.validate_catalog(dict(endpoints=[{**row, **change}]))


@pytest.mark.parametrize("change", [dict(private=False), dict(sdk="static"), dict(id="elsewhere"),
                                     dict(host="http://abc.hf.space"), dict(host="https://a.hf.space.example.com")])
def test_worker_rejects_wrong_space(change):
    info = dict(private=True, id="owner/demo", sdk="docker", host="https://abc.hf.space")
    assert worker.checked_host(info, "owner/demo") == info["host"]
    with pytest.raises(ValueError):
        worker.checked_host({**info, **change}, "owner/demo")


def test_standalone_report_marks_files_left_inside_the_worker():
    text = ("## Results\n\nA count of 3.\n\n## Requested output files\n\n"
            f"- [Summary](<artifacts/deliverables/{'1'*64}/summary.md>)\n"
            "- [Read more](https://example.org/guide)\n")
    result = run.standalone_text(text)
    assert "Summary (separate file unavailable" in result and "artifacts/" not in result
    assert "A count of 3." in result and "[Read more](https://example.org/guide)" in result
    assert run.standalone_text(result) == result


@pytest.mark.parametrize("no_budget", [True, False])
def test_bridge_preserves_request_and_review_notice(monkeypatch, tmp_path, no_budget):
    from aso_agents import cli

    root = tmp_path / "runs" / "example"
    root.mkdir(parents=True)
    report = root / "report.md"
    report.write_text("## Example\n" + str(root) + "/a.csv")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run.os, "environ", {})
    prompt = "--provider openai"
    inbox = iter([dict(key="fake", request=prompt, endpoint=budget.ENDPOINT, model=budget.MODEL,
                       no_budget=no_budget),
                  {"answers": ["first"]}])

    def controller(argv, *, clarification_resolver, result_callback, event_callback):
        assert argv[-2:] == ["--", prompt]
        assert run.os.environ.get("ASO_EVAL_BUDGET_FILE") == (None if no_budget else "/budget/plan.json")
        if no_budget:
            with evaluation_cost.generation_budget("openrouter", budget.MODEL) as hold:
                assert hold is None
        assert event_callback({"type": "model_installation"}) is False
        assert clarification_resolver(questions=["Which?"], context={}) == [{"question": "Which?", "answer": "first"}]
        result_callback(dict(status="run_complete", run_dir=str(root),
                             recommendation_review={"completion_notice": "Provisional only."}))

    monkeypatch.setattr(cli, "_run", controller)
    sent = []
    run.main(sent.append, inbox.__next__)
    assert sent[0]["explanations"][0]
    assert sent == [dict(status="question", questions=["Which?"], explanations=sent[0]["explanations"]),
                    dict(status="complete", report="Provisional only.\n\n## Example\na.csv")]
    assert run.deliver({"status": "interrupted"}) == {"status": "paused"}
    report.unlink()
    report.symlink_to(Path(__file__))
    assert run.deliver(dict(status="run_complete", run_dir=str(root))) == {"status": "failed"}


def test_worker_exchange_and_secret_filter():
    for answer, expected in [("result", "complete"), ("token-example", "failed")]:
        command = ("import json;print(json.dumps(dict(status='question',questions=['which?'])),flush=True);"
                   "assert json.loads(input())['answers']==['2'];"
                   f"print(json.dumps(dict(status='complete', report={answer!r})))")
        with subprocess.Popen([sys.executable, "-c", command], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            def respond(message):
                return {"answers": ["2"]} if message["status"] == "question" else {}
            result = worker.serve(proc, respond, ("token-example",), timeout=8)
            assert result["status"] == expected


@pytest.mark.parametrize("withdraw", [False, True])
def test_private_worker_rechecks_budget_and_separates_credentials(monkeypatch, tmp_path, withdraw):
    from contextlib import contextmanager

    class StopPolling(Exception):
        pass

    (tmp_path / "budget").mkdir()
    config = dict(MODAL_SPACE_ID="team/demo", MODAL_SPACE_HF_TOKEN="hf-test-read",
                  MODAL_WORKER_TOKEN=TOKEN, MODAL_PROJECT_OPENROUTER_KEY="pilot-key")
    info = dict(private=True, id="team/demo", sdk="docker", host="https://example.hf.space")
    row = dict(model_id=budget.MODEL, context_length=1048576, max_completion_tokens=943718,
               pricing={"prompt": "0.00000005", "completion": "0.0000003"}, tag=budget.ENDPOINT)
    key_checks = []
    claims = []
    launches = []

    def transport(req):
        host = req.url.host
        if host == "openrouter.ai":
            assert "X-Worker-Token" not in req.headers
            if req.url.path == "/api/v1/key":
                assert req.headers["Authorization"] == "Bearer pilot-key"
                key_checks.append(True)
                remaining = 0 if withdraw and len(key_checks) > 1 else 50
                return httpx.Response(200, json={"data": dict(META, limit_remaining=remaining)})
            assert req.url.path == "/api/v1/models/" + budget.MODEL + "/endpoints"
            assert "Authorization" not in req.headers
            return httpx.Response(200, json={"data": {"endpoints": [row]}})
        assert req.headers["Authorization"] == "Bearer hf-test-read"
        if host == "huggingface.co":
            assert "X-Worker-Token" not in req.headers
            return httpx.Response(200, json=info)
        assert host == "example.hf.space" and req.headers["X-Worker-Token"] == TOKEN
        assert b"pilot-key" not in req.content
        data = json.loads(req.content)
        claims.append(data)
        if data == {"ready": True, "reviews": True}:
            return httpx.Response(200, json={"ticket": "worker-only", "request": "Read this"})
        assert data["ticket"] == "worker-only"
        if data["status"] in ("paused", "complete"):
            raise StopPolling
        return httpx.Response(200, json={})

    @contextmanager
    def offline_job(state, data, private, *, log):
        assert len(key_checks) == 2
        launches.append(private)
        with subprocess.Popen([sys.executable, "-c",
                               "print('{\"status\":\"complete\",\"report\":\"Sample\"}')"],
                              text=True, stdout=subprocess.PIPE) as proc:
            yield proc

    monkeypatch.setattr(worker, "launch", offline_job)
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ValueError):
            worker.connect(client, tmp_path, None, dict(config, OPENROUTER_API_KEY="pilot-key"))
        with pytest.raises(StopPolling):
            worker.connect(client, tmp_path, None, config)
    assert len(key_checks) == 2
    assert launches == ([] if withdraw else [{"key": "pilot-key", "request": "Read this"}])
    assert claims[-1]["status"] == ("paused" if withdraw else "complete")


def test_export_uses_only_named_committed_files_and_a_private_destination(tmp_path):
    from types import SimpleNamespace
    from deployment import prepare_space

    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    root = tmp_path / "deployment/space"
    (root / "site").mkdir(parents=True)
    (tmp_path / "docs/assets").mkdir(parents=True)
    for name in prepare_space.FILES:
        if name in prepare_space.ARTWORK:
            (tmp_path / "docs/assets" / Path(name).name).write_text(name)
        else:
            ((tmp_path if name == "LICENSE" else root) / name).write_text(name)
    (root / "operator.log").write_text("local only")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.org",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "test"], cwd=tmp_path, check=True)
    (root / "server.py").write_text("draft")
    revision, content = prepare_space.snapshot(tmp_path)
    assert content["server.py"] == b"server.py"
    assert "operator.log" not in content
    info = SimpleNamespace(id="test/demo", sha="abc", private=False, sdk="docker",
                           siblings=[SimpleNamespace(rfilename="README.md")])
    api = SimpleNamespace(space_info=lambda repo: info, create_commit=lambda **kw: kw)
    args = (api, dict, info.id, revision, content)
    with pytest.raises(ValueError):
        prepare_space.publish(*args)
    info.private = True
    result = prepare_space.publish(*args)
    assert result["parent_commit"] == info.sha
    assert result["repo_type"] == "space"
    assert [op["path_in_repo"] for op in result["operations"]] == list(prepare_space.FILES)
    info.siblings.append(SimpleNamespace(rfilename="another-app.py"))
    with pytest.raises(ValueError):
        prepare_space.publish(*args)
