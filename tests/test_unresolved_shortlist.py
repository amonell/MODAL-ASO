"""An empty comparison cannot certify an entire library or repair its references."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import pytest

from aso_agents import shortlist_exploration, shortlist_paging, shortlist_review as review
from aso_agents.candidate_assessment import assess_candidates, write_assessment_artifacts
from aso_agents.readable_report import readable_markdown_html
from aso_agents.recommendation_status import completion_review
from aso_agents.report_assessment import render_shortlist_markdown
from aso_agents.report_explorer_data import project_run
from aso_agents.report_presentation import append_shortlist_section
from aso_agents.report_recommendations import recommendations_html
from test_product_reference_reporting import shared
from test_report_explorer import run_fixture
from test_shortlist_exploration import querying_model
from test_shortlist_review import run, selector
from test_shortlist_scaling import large_pool, nomination_model


class FullReview(BaseException):
    pass


@pytest.fixture
def comparison(monkeypatch):
    goal = shared()
    goal.update(candidate_minimum=1)
    rows = assess_candidates(large_pool(150), goal)
    calls = []

    def no_choice(kind, payload, schema):
        assert kind == "select"
        calls.append(payload["review_scope"])
        return {
            "reviewed_count": len(payload["evidence"]["ids"]),
            "nominated_ids": [],
            "suggested_size": 0,
            "summary": "No supported panel in this comparison.",
        }, []

    def expand(*args, **kwargs):
        raise FullReview

    monkeypatch.setattr(shortlist_exploration, "_run_model", querying_model)
    monkeypatch.setattr(shortlist_paging, "needs_paging", lambda *a, **k: True)
    monkeypatch.setattr(review, "_model_call", no_choice)
    monkeypatch.setattr(review, "_page_large_evidence", expand)
    return rows, goal, calls


@pytest.mark.parametrize("exception", [False, True])
def test_detailed_decline_requires_independent_proof_across_pool(tmp_path, comparison, monkeypatch, exception):
    rows, goal, calls = comparison
    if exception:
        rows[-1]["candidate_assessment"]["unavailable_evidence"].remove("distinct_product_references")
    decline = review._model_call
    compared, detailed = [], []

    def choose_then_decline(kind, payload, schema):
        if not detailed:
            compared.extend(payload["evidence"]["ids"])
            return nomination_model(kind, payload, schema)
        return decline(kind, payload, schema)

    def finalists_only(catalog, *a, **kw):
        if len(catalog) == len(rows):
            raise FullReview
        detailed.extend(catalog)
        return catalog

    monkeypatch.setattr(review, "_model_call", choose_then_decline)
    monkeypatch.setattr(review, "_page_large_evidence", finalists_only)
    if exception:
        with pytest.raises(FullReview):
            run(rows, tmp_path, goal, review_strategy="auto")
        assert detailed and len(calls) == 1
        return
    selected, selection, receipt = run(rows, tmp_path, goal, review_strategy="auto")
    assert not selected and selection["shortfall_count"] == 1
    assert receipt["status"] == "reference_conflict"
    assert 0 < len(detailed) <= len(compared) < len(rows)
    assert len(calls) == 1 and calls[0]["finalist_molecule_count"] == len(detailed)
    assert receipt["compared_molecule_count"] >= len(compared)
    assert receipt["fully_reviewed_ids"] == detailed
    assert receipt["reviewed_molecule_count"] == len(detailed)
    assert "before detailed review" not in receipt["summary"]
    assert not (tmp_path / "recommendation_review/exploration_fallback.json").exists()
    assert review.recommend_panel(rows, goal, tmp_path, select_panel=selector(tmp_path)) == (
        selected, selection, receipt)


def test_no_expansion_for_verified_pool_wide_conflict(tmp_path, comparison):
    rows, goal, calls = comparison
    before = deepcopy((rows, goal))
    selected, selection, receipt = run(rows, tmp_path, goal, review_strategy="auto")
    assert selected == [] and selection["status"] == "unfulfilled"
    assert selection["selected_count"] == 0 and selection["unselected_count"] == 150
    assert selection["shortfall_count"] == selection["candidate_minimum"] == 1
    assert selection["reason"] == "indistinguishable_product_references"
    assert len(calls) == 1
    compared = calls[0]["finalist_molecule_count"]
    assert 0 < compared < 150
    assert receipt["status"] == "reference_conflict"
    assert receipt["eligible_molecule_count"] == 150
    assert receipt["reviewed_molecule_count"] == 0
    assert receipt["compared_molecule_count"] == compared == len(receipt["compared_ids"])
    assert "ranked_ids" not in receipt and not receipt.get("recommendations")
    assert (rows, goal) == before
    assert not (tmp_path / "recommendation_review/exploration_fallback.json").exists()
    assert json.loads(Path(receipt["receipt_path"]).read_text())["status"] == "reference_conflict"
    views = write_assessment_artifacts(rows, [], goal, tmp_path, review=receipt)
    short = json.loads(Path(views["recommended_shortlist_json"]).read_text())
    assert short["status"] == "reference_conflict" and short["records"] == []
    assert short["minimum_count_shortfall"] == 1
    assert short["product_reference_limit"]["error"] == selection["reason"]
    exported = json.loads(Path(views["candidate_assessments_json"]).read_text())["rows"]
    assert len(exported) == len(rows)
    for saved, original in zip(exported, rows):
        assert {key: saved[key] for key in original} == original
        assert set(saved) - original.keys() <= {
            "native_rank",
            "native_rank_basis",
            "recommendation_rank_components",
        }
    with open(views["recommended_shortlist_csv"]) as f:
        reader = csv.DictReader(f)
        assert "product_reference_limit" in reader.fieldnames and list(reader) == []
    md = Path(views["recommended_shortlist_md"])
    status = completion_review(tmp_path, views)
    assert status["panel_count"] == 0 and status["compared_molecule_count"] == compared
    assert "transcript" in status["completion_notice"]
    static = append_shortlist_section("# Run Output Summary\n\nStatus.\n", md, tmp_path)
    page = readable_markdown_html(static, tmp_path, explorer="<section>Library</section>")
    assert page.index("Check the transcript assignments") < page.index("Library</section>")
    widget = recommendations_html({"id": "x", "records": [], "recommendation_review": receipt})
    for text in [
        md.read_text(),
        page,
        widget,
        render_shortlist_markdown(short, 150, include_rationale=False),
    ]:
        assert "same transcript" in text and "selective reduction" in text
        assert "no eligible" not in text.lower() and "provisional panel" not in text.lower()
    cached = review.recommend_panel(rows, goal, tmp_path, select_panel=selector(tmp_path))
    assert cached == (selected, selection, receipt)
    goal["isoform_transcripts"]["changed"]["exons_tx"][1]["end"] += 1
    assert (
        review.recommend_panel(rows, goal, tmp_path, select_panel=selector(tmp_path))[2]["status"]
        == "pending"
    )


@pytest.mark.parametrize(
    "exception",
    [
        "one_clear",
        "missing_flag",
        "annotation_changed",
        "separate_event",
        "explicit_all",
        "exhaustive",
        "unknown_program",
    ],
)
def test_ordinary_reviews_keep_their_full_library_fallback(tmp_path, comparison, exception):
    rows, goal, calls = comparison
    if exception == "one_clear":
        rows[-1]["candidate_assessment"]["recommendation_status"] = "provisional"
    elif exception == "missing_flag":
        rows[-1]["candidate_assessment"]["unavailable_evidence"].remove("distinct_product_references")
    elif exception == "annotation_changed":
        goal["isoform_transcripts"]["changed"]["exons_tx"][1]["end"] += 1
    elif exception == "separate_event":
        goal["splice_event"] = {"event_id": "other"}
    elif exception == "explicit_all":
        goal["shortlist_size_preference"] = "all_eligible"
    elif exception == "unknown_program":
        rows[-1]["program_id"] = "elsewhere"
    with pytest.raises(FullReview):
        run(rows, tmp_path, goal, review_strategy="exhaustive" if exception == "exhaustive" else "auto")
    assert bool(calls) == (exception not in {"exhaustive", "explicit_all"})
    assert not (tmp_path / "recommendation_review.json").exists()


@pytest.mark.parametrize(
    "status",
    [
        "reference_conflict",
        "no_eligible_candidates",
        "no_recommended_candidates",
        "awaiting_size_preference",
    ],
)
def test_current_empty_shortlist_prevents_redisplay_of_older_panel(tmp_path, status):
    _, _, pool = run_fixture(tmp_path)
    directory = tmp_path / "artifacts/candidates"
    prior = {"rows": pool, "recommendation_review": {"status": "completed", "summary": "Older choice."}}
    (directory / "generated_aso_set.json").write_text(json.dumps(prior))
    source = directory / "recommended_shortlist.json"
    source.unlink()
    legacy = project_run(tmp_path)
    assert sum(r["panel_rank"] is not None for r in legacy["records"]) == 1
    assert legacy["recommendation_review"]["summary"] == "Older choice."
    current = {"records": [], "status": status}
    if status == "reference_conflict":
        current["review"] = {
            "status": status,
            "summary": "Check the transcript assignments.",
            "compared_molecule_count": 2,
            "eligible_molecule_count": 3,
        }
    source.write_text(json.dumps(current))
    report = project_run(tmp_path)
    assert len(report["records"]) == len(legacy["records"])
    assert all(row["panel_rank"] is None for row in report["records"])
    assert report["recommendation_review"] == current.get("review", {})
    assert "Older choice" not in recommendations_html(report)


def test_nonempty_candidate_comparison_still_reaches_detailed_review(tmp_path, comparison, monkeypatch):
    rows, goal, _ = comparison
    monkeypatch.setattr(review, "_model_call", nomination_model)
    with pytest.raises(FullReview):
        run(rows, tmp_path, goal, review_strategy="auto")
    assert not (tmp_path / "recommendation_review/exploration_fallback.json").exists()
    assert not (tmp_path / "recommendation_review.json").exists()


def test_damaged_or_stale_empty_receipt_is_not_reused(tmp_path, comparison):
    rows, goal, _ = comparison
    _, _, receipt = run(rows, tmp_path, goal, review_strategy="auto")
    path = Path(receipt["receipt_path"])
    saved = json.loads(path.read_text())
    saved["result"]["summary"] = "This summary was never reviewed."
    path.write_text(json.dumps(saved))
    assert (
        review.recommend_panel(rows, goal, tmp_path, select_panel=selector(tmp_path))[2]["status"]
        == "pending"
    )
    saved["result_sha256"] = review.digest(saved["result"])
    path.write_text(json.dumps(saved))
    rows[-1]["candidate_assessment"]["unavailable_evidence"].remove("distinct_product_references")
    assert (
        review.recommend_panel(rows, goal, tmp_path, select_panel=selector(tmp_path))[2]["status"]
        == "pending"
    )
