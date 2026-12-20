"""Check source-page costs across the full set before spending the first call."""
import json

import pytest

from aso_agents import review_limits as limits, shortlist_paging as pages, shortlist_review as review
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.shortlist_evidence import digest
from test_shortlist_page_workers import entry


def examples():
    return {key: entry(key, 60_000) for key in ("first", "second", "third")}


def answers(monkeypatch):
    calls = []

    def respond(kind, payload, schema):
        assert kind == "evidence"
        limits.before_model_request()
        calls.append((payload["molecule"]["id"], payload["review_scope"]["page"]))
        return {"reviewed_count": len(payload["records"]), "selected_ids": []}, []

    monkeypatch.setattr(review, "_model_call", respond)
    monkeypatch.setattr(pages, "needs_paging", lambda *a: True)
    return calls


def pages_in(entry):
    return len(pages._source_pages(pages.review_fragments(entry["facts"]), entry["facts"])[0])


@pytest.mark.parametrize("parent", [True, False])
def test_sum_pages_across_molecules_before_any_dispatch(monkeypatch, tmp_path, parent):
    calls = answers(monkeypatch)
    rows = examples()
    total = sum(map(pages_in, rows.values()))
    assert total > len(rows) and max(map(pages_in, rows.values())) <= total - 1
    allowance = limits.ReviewWindow("Parent", calls=(total - 1 if parent else 100), pipeline=True)
    with limits.pipeline_window(allowance), limits.review_window("Review", calls=(100 if parent else total - 1)):
        with pytest.raises(ProviderInterruption) as pause:
            review._page_large_evidence(rows, {}, tmp_path, {})
        assert not calls
        assert allowance.calls == limits.review_usage()["model_requests"] == 0
        assert pause.value.reason == ("run_call_limit" if parent else "review_call_limit")
        assert f"at least {total} more" in str(pause.value)


@pytest.mark.parametrize("damage", ["none", "wrong_goal", "wrong_config", "unrelated", "tamper",
                                     "bad_count", "pending", "bad_json"])
def test_only_reusable_pages_count_toward_a_resume(monkeypatch, tmp_path, damage):
    calls = answers(monkeypatch)
    rows = examples()
    first = rows["first"]
    context, config = {"request": "previous"}, {"model": "previous"}
    with limits.review_window("Prepare"):
        review._page_large_evidence({"first": first}, context, tmp_path, config)
    assert len(calls) == pages_in(first)
    calls.clear()
    directory = tmp_path / "recommendation_review" / "components"
    p = next(directory.glob("*.json"))
    previous = json.loads(p.read_bytes())
    if damage == "wrong_goal":
        context = {"request": "current"}
    if damage == "wrong_config":
        config = {"model": "new"}
    if damage == "unrelated":
        p.rename(directory / "another.json")
    if damage == "tamper":
        previous["response"]["selected_ids"] = [previous["input"]["records"][0]["id"]]
    if damage == "bad_count":
        previous["response"]["reviewed_count"] = 0
        previous["response_sha256"] = digest(previous["response"])
    if damage == "pending":
        previous["status"] = "incomplete"
    if damage in {"bad_count", "pending", "tamper", "bad_json"}:
        p.write_text("{" if damage == "bad_json" else json.dumps(previous))
    # More historical receipts than the *total* page count cannot buy a dispatch.
    for i in range(20):
        (directory / f"old-{i}.json").write_text(json.dumps({"kind": "rank", "status": "accepted"}))
    budget = sum(map(pages_in, rows.values())) - pages_in(first)
    with limits.review_window("Second", calls=budget):
        if damage == "none":
            result = review._page_large_evidence(rows, context, tmp_path, config)
            assert len(calls) == budget and all(k != "first" for k, _ in calls)
            assert all(r["evidence_review"]["source_pages_reviewed"] == pages_in(r) for r in result.values())
        else:
            with pytest.raises(ProviderInterruption):
                review._page_large_evidence(rows, context, tmp_path, config)
            assert calls == []
