"""A missing expression measurement and an interrupted model turn require different handling."""
import importlib
import json
from contextlib import nullcontext
from queue import Queue
import sys
from types import SimpleNamespace

import pytest
import requests

from aso_agents import pipeline_tools as pipeline
from aso_agents.provider_recovery import ProviderInterruption, interrupt, interruptible_turn

from aso_agents.pipeline import runtime as pipeline_runtime

expression = importlib.import_module("aso_agents.off_target_expression_agent")
PRIVATE = "https://service.invalid/?token=PRIVATE"


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "rows.json"
    path.write_text(json.dumps({"rows": [{"Off_target_gene_ids": ["G1"]}]}))
    return path


def query(table):
    return expression.annotate_off_target_expression(
        str(table), json.dumps({"species": "human", "target_context": "general baseline"}),
        cache_dir=str(table.parent / "cache"),
    )


def fail_with(exc):
    def fail(*args, **kwargs):
        raise exc
    return fail


@pytest.mark.parametrize("error", [
    requests.ConnectionError(PRIVATE), requests.Timeout(PRIVATE), ValueError(PRIVATE),
])
def test_unavailable_census_is_one_safe_notice_without_changing_the_input(table, monkeypatch, capsys, error):
    before = table.read_bytes()
    monkeypatch.setitem(sys.modules, "cellxgene_census", SimpleNamespace(open_soma=fail_with(error)))
    result = query(table)
    seen = capsys.readouterr()
    assert table.read_bytes() == before
    assert result["error"].partition(":")[0] == "census_query_failed"
    notice = seen.out + seen.err
    assert not any(s in notice + json.dumps(result) for s in ("PRIVATE", "Traceback", "service.invalid"))
    assert len(notice.strip().splitlines()) == 1
    assert "CELLxGENE" in notice and "not measured" in notice


def test_client_import_does_not_leak_paths_or_credentials(table, monkeypatch, capsys):
    import builtins
    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "cellxgene_census":
            raise ImportError(PRIVATE)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    result = query(table)
    assert result["error"].partition(":")[0] == "cellxgene_census_not_available"
    seen = capsys.readouterr()
    assert "PRIVATE" not in seen.out + seen.err + json.dumps(result)


@pytest.mark.parametrize("task", ["context", "dataset"])
def test_interrupted_choice_cannot_be_taken_as_an_empty_decision(monkeypatch, task):
    monkeypatch.setattr(expression.Runner, "_run_sync", fail_with(ProviderInterruption("rate_limit", PRIVATE)))
    with pytest.raises(ProviderInterruption, match="PRIVATE"):
        if task == "context":
            expression._select_census_context_with_llm(
                target_context="test", species_hint="human", available_species=[])
        else:
            expression._select_dataset_with_llm("test", "gene", "human", [{"dataset_id": "fixture"}])


def test_interrupted_annotation_does_not_become_a_missing_measurement(table, monkeypatch, capsys):
    pause = ProviderInterruption("upstream_unavailable", PRIVATE, pause_batch=True)
    monkeypatch.setitem(sys.modules, "cellxgene_census", SimpleNamespace(open_soma=fail_with(pause)))
    with pytest.raises(ProviderInterruption) as caught:
        query(table)
    assert caught.value is pause
    seen = capsys.readouterr()
    assert not seen.err and not seen.out


def pause_within_worker(**kwargs):
    interrupt("upstream_unavailable", PRIVATE, pause_batch=True)


def test_expression_worker_relays_only_pause_metadata(monkeypatch):
    monkeypatch.setattr(pipeline_runtime, "annotate_off_target_expression", pause_within_worker)
    messages = Queue()
    with interruptible_turn():
        pipeline._offtarget_expression_worker("unused", "{}", messages)
    reply = messages.get_nowait()
    assert reply == {"interruption": {"reason": "upstream_unavailable", "pause_batch": True}}


@pytest.mark.skipif("fork" not in pipeline.mp.get_all_start_methods(), reason="Worker inherits the mock with fork")
@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize(("reason", "halt"), [("rate_limit", False), ("upstream_unavailable", True),
                                               ("spending_limit", True)])
def test_parent_pauses_the_turn_without_saving_a_false_failure(monkeypatch, scoped, reason, halt):
    def pause(**kwargs):
        interrupt(reason, PRIVATE, pause_batch=reason == "upstream_unavailable")

    monkeypatch.setattr(pipeline_runtime, "annotate_off_target_expression", pause)
    with pytest.raises(ProviderInterruption) as caught:
        with interruptible_turn() if scoped else nullcontext():
            pipeline._run_offtarget_expression_with_timeout(
                initial_filter_json_path="unused", structured_goal={})
    assert caught.value.reason == reason
    assert caught.value.pause_batch is halt
    assert "PRIVATE" not in str(caught.value)


def test_ordinary_worker_failure_does_not_publish_a_request_url(monkeypatch):
    monkeypatch.setattr(pipeline_runtime, "annotate_off_target_expression", fail_with(RuntimeError(PRIVATE)))
    messages = Queue()
    pipeline._offtarget_expression_worker("unused", "{}", messages)
    payload = messages.get_nowait()
    assert payload["error"].startswith("off_target_expression_failed")
    assert "PRIVATE" not in json.dumps(payload)
