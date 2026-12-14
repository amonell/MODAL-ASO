"""An independent source page needs to distinguish measurements at different sites."""

from copy import deepcopy

import pytest

from aso_agents import shortlist_paging as paging, shortlist_review as review
from aso_agents.shortlist_evidence import evidence_catalog
from aso_agents.splice_recommendations import prediction_evidence
from test_shortlist_coordinate_labels import placement


def source(label="acceptor@12", pair=(0.01345, -0.0245)):
    return {"label": label, "prediction": prediction_evidence(list(pair), "decrease")}


def entry(*effects):
    row = placement()
    row.update(selected_effect_evidence=list(effects), route_label=effects[0]["label"] if effects else "",
               safeguard_report=[{"label": "acceptor@44", "delta_deletion": -0.4, "delta_replacement": 0.45}],
               other="x" * (paging.FRAGMENT_CHARACTERS + 1))
    (item,) = evidence_catalog([row]).values()
    return item


def pages(item, monkeypatch, *, split=True):
    before = deepcopy(item)
    draft = {"recommendations": [{"candidate_id": item["id"], "why_chosen": "An observation."}],
             "summary": "Results.", "size_reason": "Count."}
    if split:
        monkeypatch.setattr(paging, "_source_pages", lambda records, *_: ([[r] for r in records], None))
    out = list(paging.source_audit_requests(item, {}, draft))
    if split:
        assert len(out) > 1
    else:
        assert len(out) == 1
    assert [r for p in out for r in p["records"]] == paging.review_fragments(before["facts"])
    assert before == item
    return out


def test_site_context_cites_only_original_selected_prediction_on_each_page(monkeypatch):
    first = source()
    second = source("donor@26", (None, 0.0))
    item = entry(first, second)
    for p in pages(item, monkeypatch):
        assert p["record_count"] == 1
        expected = []
        for i, effect in enumerate([first, second]):
            pred = effect["prediction"]
            expected.append({
                "path": f"/contexts/0/selected_effect_evidence/{i}", "label": effect["label"],
                **{k: pred[k] for k in ("values", "direction", "state", "expected_count", "observed_count")},
            })
        assert p["selected_site_context"] == expected
        instructions = review._request_instructions("evidence_audit", p)
        assert "selected_site_context" in instructions and "safeguard" in instructions
        assert "selected_site_context" not in review._request_instructions("evidence", p)
        assert "selected_site_context" not in str(paging.page_schema("evidence_audit", p["records"]))


def test_two_placements_and_unmeasured_values_stay_separate(monkeypatch):
    one, two = source(pair=(None, None)), source(pair=(0, None))
    row = {**placement(), "selected_effect_evidence": [one], "other": "x" * 6000}
    (item,) = evidence_catalog([row, {**row, "selected_effect_evidence": [two]}]).values()
    for page in pages(item, monkeypatch):
        a, b = page["selected_site_context"]
        assert a["path"] == "/contexts/0/selected_effect_evidence/0"
        assert b["path"] == "/contexts/1/selected_effect_evidence/0"
        assert a["observed_count"] == 0 and a["values"] == [None, None]
        assert b["observed_count"] == 1 and b["values"] == [0.0, None]


@pytest.mark.parametrize("field,bad", [
    ("label", ""), ("label", "unknown"), ("label", "donor@42/other"),
    ("prediction/values", [None]), ("prediction/values", [True, 0.0]),
    ("prediction/values", [float("nan"), 0.0]), ("prediction/values", ["n/a", 0.0]),
    ("prediction/observed_count", 1), ("prediction/expected_count", 3),
    ("prediction/direction", {}), ("prediction/state", None),
])
def test_no_partial_directory_for_ambiguous_or_incomplete_records(field, bad):
    item = entry(source(), source("donor@9"))
    item["facts"][f"/contexts/0/selected_effect_evidence/1/{field}"] = bad
    assert not paging.selected_site_context(item["facts"])


def test_do_not_drop_unlabeled_records_or_oversize_evidence():
    item = entry(source(), source("donor@42"))
    item["facts"]["/contexts/1/selected_effect_evidence/0"] = None
    assert not paging.selected_site_context(item["facts"])
    item["facts"].pop("/contexts/1/selected_effect_evidence/0")
    del item["facts"]["/contexts/0/selected_effect_evidence/1/label"]
    assert not paging.selected_site_context(item["facts"])
    big = entry(*(source(f"donor@{i + 2}") for i in range(100)))
    assert not paging.selected_site_context(big["facts"])


def test_skip_unneeded_context_and_keep_sources_intact(monkeypatch):
    for p in pages(entry(source()), monkeypatch, split=False) + pages(entry(), monkeypatch):
        assert "selected_site_context" not in p


def test_cross_page_guide_never_authorizes_a_citation_on_a_different_page(monkeypatch):
    item = entry(source())
    first, *_, last = pages(item, monkeypatch)
    def inspect(kind, payload, schema, check, directory, configuration):
        assert kind == "evidence_audit"
        assert check({"reviewed_count": 1, "issues": [{"record_ids": [first["records"][0]["id"]]}]})
        return {"reviewed_count": 1, "issues": []}
    paging.audit_source_page(item, last, None, None, inspect)
