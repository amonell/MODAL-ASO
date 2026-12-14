"""Count finished batches on the caller thread. Never confuse them with calls or accepted rules."""
from threading import get_ident

import pytest

from aso_agents import safeguard_review as review
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.runtime_warnings import warning_handler
from test_safeguard_coverage import proposals, reply


def record_progress(rows):
    def save(event):
        assert event["type"] == "progress"
        rows.append((get_ident(), event["message"]))
    return warning_handler(save)


def test_report_only_processed_batches_and_validated_decisions(monkeypatch):
    cases, _ = proposals(5)
    monkeypatch.setattr(review, "MAX_CASES_PER_BATCH", 1)
    times = iter([10, 19, 130, 165, 249, 251])
    monkeypatch.setattr(review, "monotonic", lambda: next(times))
    steps, calls = [], []

    def check(payload, traces=None):
        case, = payload["cases"]
        calls.append(case["case_id"])
        if case is cases[0] and "corrections_needed" not in payload:
            return {"decisions": []}
        if case is cases[-1]:
            raise ValueError("unavailable")
        return {"decisions": [reply(case)]}

    monkeypatch.setattr(review, "_review_batch", check)
    with record_progress(steps):
        result = review.review_plan({}, cases)
    assert all(thread == get_ident() for thread, _ in steps)
    assert len(calls) == 6 and len(result["decisions"]) == 4
    assert len(steps) == 3
    assert "individual" in steps[0][1] and "5 batches" in steps[0][1]
    assert "2 of 5 batches" in steps[1][1]
    assert "5 of 5 batches" in steps[2][1] and "4 of 5 checks" in steps[2][1]
    assert not any(case["case_id"] in str(steps) for case in cases)


def test_grouped_and_individual_work_have_separate_totals(monkeypatch, tmp_path):
    cases, coverage = proposals(5, candidates=(200, 201))
    monkeypatch.setattr(review, "MAX_CASES_PER_BATCH", 1)
    calls, steps = [], []

    def decline_group(payload, traces=None):
        calls.append(payload)
        return {"decisions": [reply(case, confirm=False) for case in payload["cases"]]}

    monkeypatch.setattr(review, "_review_batch", decline_group)
    with record_progress(steps):
        for _ in range(2):
            result = review.review_plan({}, cases, checkpoint_directory=tmp_path,
                                        measurement_coverage=coverage)
            assert result["status"] == "completed"
    assert len(calls) == 12
    assert steps[:4] == steps[4:] and len(steps) == 8
    assert "shared" in steps[0][1] and "2 of 2 batches" in steps[1][1]
    assert "individual" in steps[2][1] and "10 of 10 batches" in steps[3][1]
    assert "10 of 10 checks" in steps[3][1]


def test_serial_pause_never_announces_completion(monkeypatch):
    cases, _ = proposals(1)
    monkeypatch.setattr(review, "MAX_CASES_PER_BATCH", 1)
    steps = []

    def pause(payload, traces=None):
        raise ProviderInterruption("spending_limit", "unavailable")

    monkeypatch.setattr(review, "_review_batch", pause)
    with record_progress(steps), pytest.raises(ProviderInterruption):
        review.review_plan({}, cases * 3)
    assert len(steps) == 1 and "in 3 batches" in steps[0][1]


def test_small_review_needs_no_batch_messages(monkeypatch):
    cases, _ = proposals(2)
    steps = []
    monkeypatch.setattr(review, "_review_batch",
                        lambda payload, traces=None: {"decisions": [reply(c) for c in cases]})
    with record_progress(steps):
        result = review.review_plan({}, cases)
    assert result["status"] == "completed"
    assert steps == []


def test_an_uneven_final_batch_counts_checks_separately(monkeypatch):
    cases, _ = proposals(7)
    monkeypatch.setattr(review, "MAX_CASES_PER_BATCH", 3)
    steps = []

    def incomplete(payload, traces=None):
        return {"decisions": [reply(c) for c in payload["cases"] if c is not cases[2]]}

    monkeypatch.setattr(review, "_review_batch", incomplete)
    with record_progress(steps):
        result = review.review_plan({}, cases)
    assert result["unreviewed_case_ids"] == [cases[2]["case_id"]]
    assert len(steps) == 2
    assert "3 of 3 batches" in steps[-1][1] and "6 of 7 checks" in steps[-1][1]
