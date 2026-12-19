"""A page nomination must leave enough context to interpret the recorded checks."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_evidence as ev
from aso_agents.shortlist_paging import COMPARISON_CHARACTERS


def paged(key="member", *, status="pass", conflict=True):
    root = "/contexts/0/"
    facts = {root + "site_label": "donor@25",
             root + "conflict_between_objectives": False,
             root + "recommended": None,
             root + "safeguard_report/0/label": "acceptor@54",
             root + "safeguard_report/0/status": status,
             root + "safeguard_report/0/shared_with_beneficial": True,
             root + "safeguard_report/0/conflict_between_objectives": conflict,
             root + "safeguard_report/0/required": False,
             root + "safeguard_report/0/measurement_count": 0,
             root + "safeguard_report/0/unbounded_directions": ["increase"],
             root + "candidate_assessment/splice_safeguards/reports/1/label": "donor@80",
             root + "candidate_assessment/splice_safeguards/reports/1/conflict_between_objectives": None,
             root + "source_annotations/primary_targets/1/label": "donor@90",
             root + "source_annotations/primary_targets/1/shared_with_beneficial": False,
             root + "source_annotations/advertisement/conflict_between_objectives": True,
             root + "candidate_assessment/off_target/status": "complete_within_declared_scope",
             root + "candidate_assessment/off_target/search_status": "complete",
             root + "candidate_assessment/off_target/unit": "loci",
             root + "candidate_assessment/off_target/counts_by_mismatch": [1, 4, 11],
             root + "source_annotations/Off_target_0mm_genes": "A,B",
             root + "source_annotations/Off_target_1mm_genes": "C",
             root + "source_annotations/Off_target_weighted_risk_score": 173,
             root + "source_annotations/Off_target_expression_weighted_risk": None}
    selected = {root + "recommended": None, root + "safeguard_report/0/status": status}
    review = dict(method="paged_source_evidence_selection", source_sha256=ev.digest(facts),
                  source_fact_count=len(facts), source_fragment_count=13,
                  source_pages_reviewed=4, selected_fragment_count=1)
    return dict(id=key, identity=[key], overview=[], row_indices=[1],
                facts=facts, review_facts=selected, evidence_review=review)


def test_monitored_site_and_primary_site_retain_separate_flags_without_the_entire_pool():
    entry = paged()
    original = deepcopy(entry)
    view, = ev._comparison_entries([entry])
    expected = {k: v for k, v in entry["facts"].items() if
                not ("advertisement" in k or "1mm_genes" in k)}
    assert view["facts"] == expected
    assert entry == original
    for key, value in view["facts"].items():
        assert ev.digest(ev.fact_value(entry, key)) == ev.digest(value)


def test_false_zero_missing_and_explicitly_unavailable_values_never_move_between_contexts():
    left = paged("first")
    right = paged("second", status="not_measured", conflict=False)
    prefix = "/contexts/1/safeguard_report/0/"
    left["facts"].update({prefix+"status": None, prefix+"label": "donor@11",
                          prefix+"conflict_between_objectives": True})
    left["row_indices"].append(2)
    a, b = ev._comparison_entries([left, right])
    assert a["facts"][prefix+"conflict_between_objectives"] is True
    assert a["facts"][prefix+"status"] is None
    assert prefix+"measurement_count" not in a["facts"] and prefix+"status" not in b["facts"]
    packet = ev.screening_packet([right, left])
    assert packet["ids"] == [0, 1]
    assert packet["fields"]["safeguard_report/0/conflict_between_objectives"]
    assert [r["values"]["safeguard_report/0/conflict_between_objectives"] for r in packet["rows"]] == [False, True]
    assert all(p["selected_fragment_count"] == 1 for p in packet["source_page_reviews"])


@pytest.mark.parametrize("method", [ev.compact_packet, ev.screening_packet, ev.nested_packet, ev.indexed_packet])
def test_each_representation_tells_the_reader_what_the_status_covers(method):
    item = paged()
    packet = method([item])
    text = json.dumps(packet)
    assert "acceptor@54" in text and "conflict_between_objectives" in text and "unbounded_directions" in text
    assert "A,B" in text and "Off_target_weighted_risk_score" in text
    assert "configured" in packet["source_page_interpretation"]
    assert "expression" in packet["source_page_interpretation"]
    assert packet["source_page_reviews"][0]["candidate_id"] == packet["ids"][0]


def test_oversize_context_is_disclosed_without_showing_only_one_acceptable_site():
    entry = paged()
    prefix = "/contexts/0/safeguard_report/2/"
    entry["facts"].update({prefix+"label": "A"*COMPARISON_CHARACTERS,
                           prefix+"conflict_between_objectives": True})
    view, = ev._comparison_entries([entry])
    assert "/contexts/0/safeguard_report/0/conflict_between_objectives" not in view["facts"]
    assert prefix+"label" not in view["facts"]
    assert all(view["facts"][k] == v for k, v in entry["review_facts"].items())
    assert view["facts"]["/contexts/0/source_annotations/Off_target_0mm_genes"] == "A,B"
    receipt, = ev.compact_packet([entry])["source_page_reviews"]
    assert receipt["comparison_context"]["site_checks"] == "see_source_pages"


def test_a_long_label_list_cannot_replace_a_nominated_excerpt_or_hide_site_checks():
    entry = paged()
    path = "/contexts/0/source_annotations/Off_target_0mm_genes"
    entry["facts"][path] = "X"*COMPARISON_CHARACTERS
    entry["review_facts"][path] = {"representation": "selected_source_excerpts", "source_length": len(entry["facts"][path])}
    view, = ev._comparison_entries([entry])
    assert view["facts"][path] == entry["review_facts"][path]
    assert view["facts"]["/contexts/0/safeguard_report/0/label"] == "acceptor@54"
    info, = ev.compact_packet([entry])["source_page_reviews"]
    assert info["comparison_context"]["match_checks"] == "see_source_pages"


def test_ordinary_packets_and_unrelated_receipts_are_unchanged():
    original = paged()
    del original["review_facts"], original["evidence_review"]
    packet = ev.screening_packet([original])
    assert "source_page_reviews" not in packet
    spare = paged()
    spare["facts"] = spare["review_facts"] = {"/contexts/0/name": "fixture"}
    previous = deepcopy(spare)
    receipt, = ev.compact_packet([spare])["source_page_reviews"]
    assert "comparison_context" not in receipt and spare == previous


def test_both_export_and_grouped_list_survive_a_disagreement_even_in_a_short_packet():
    item = paged()
    key = "/contexts/0/source_annotations/Off_target_genes_by_mismatch/0mm"
    item["facts"][key] = ["OTHER"]
    for detailed in (False, True):
        packet = ev.screening_packet([item], include_provenance=detailed)
        sources = {k: row["value"] for row in packet["shared_facts"] for k in row["paths"]}
        row, = packet["rows"]
        sources.update({path: value for name, value in row["values"].items() for path in packet["fields"][name]})
        assert sources[key] == ["OTHER"]
        assert sources["/contexts/0/source_annotations/Off_target_0mm_genes"] == "A,B"


@pytest.mark.parametrize("earlier", [1, 1.0, "true"])
def test_comparison_does_not_relabel_a_value_of_another_type_as_a_saved_boolean(earlier):
    item = paged()
    path = "/contexts/0/safeguard_report/0/conflict_between_objectives"
    item["review_facts"][path] = earlier
    current, = ev._comparison_entries([item])
    assert type(current["facts"][path]) is type(earlier)
    assert current["comparison_context"]["site_checks"] == "see_source_pages"


def test_search_limits_and_perturbations_stay_with_their_original_context():
    item = paged()
    root = "/contexts/0/"
    scan = root + "source_annotations/cryptic_splice_evidence/"
    inventory = root + "source_annotations/repeat_inventory_evidence/"
    added = {
        root + "off_target_position_preview_limit": 100,
        root + "off_target_positions_truncated": True,
        root + "repeat_risk_class": "not_evaluated",
        root + "repeat_risk_reason": "Incomplete inventory",
        inventory + "complete": False,
        inventory + "basis": "missing",
        scan + "model": "example",
        scan + "deletion/scope/start_1based": 35,
        scan + "deletion/sites/donor/largest_gain/delta": 0.01,
        scan + "replacement/sites/donor/largest_gain": None,
        "/contexts/1/off_target_positions_truncated": False,
        "/contexts/1/candidate_assessment/cryptic_splice_evidence/status": "not_evaluated",
    }
    item["facts"].update(added)
    item["facts"][root + "other/repeat_risk_reason"] = "not the source"
    before = deepcopy(item)
    view, = ev._comparison_entries([item])
    assert view["comparison_context"]["search_limits"] == "included"
    assert view["comparison_context"]["splice_scans"] == "included"
    assert {path: view["facts"][path] for path in added} == added
    assert root + "other/repeat_risk_reason" not in view["facts"]
    assert item == before
    item["facts"][scan + "deletion/scope/other"] = "x" * COMPARISON_CHARACTERS
    view, = ev._comparison_entries([item])
    assert view["comparison_context"]["search_limits"] == "included"
    assert view["comparison_context"]["splice_scans"] == "see_source_pages"
    assert not any("cryptic_splice_evidence/" in key for key in view["facts"])


def test_selected_site_and_monitored_site_retain_both_signs_and_scopes_after_paging():
    item = paged()
    root = "/contexts/0/"
    chosen, monitored = root + "selected_effect_evidence/0/", root + "safeguard_report/0/"
    measured = {
        chosen + "label": "donor@25",
        chosen + "prediction/values": [0.0, None],
        chosen + "prediction/state": "partial",
        monitored + "delta_deletion": -0.013,
        monitored + "delta_replacement": 0.01,
        monitored + "max_decrease": None,
        monitored + "max_increase": 0.02,
        "/contexts/1/source_annotations/primary_targets/1/label": "donor@26",
        "/contexts/1/source_annotations/primary_targets/1/delta_replacement": 0.04,
    }
    item["facts"].update(measured)
    item["facts"][root + "other/delta_deletion"] = 0.30
    before = deepcopy(item)
    view, = ev._comparison_entries([item])
    assert view["comparison_context"]["site_changes"] == "included"
    assert {p: view["site_changes"][p] for p in measured} == measured
    assert root + "other/delta_deletion" not in view["site_changes"]
    assert view["site_changes"][monitored + "label"] == "acceptor@54"
    packet = ev.compact_packet([item])
    assert "opposing signs" in packet["source_page_interpretation"]
    assert packet["source_page_reviews"][0]["site_changes"] == view["site_changes"]
    assert chosen + "prediction/values" not in view["facts"]
    assert monitored + "delta_deletion" not in view["facts"]
    assert item == before
    item["facts"][chosen + "prediction/values"] = [0] * COMPARISON_CHARACTERS
    view, = ev._comparison_entries([item])
    assert view["comparison_context"]["site_changes"] == "see_source_pages"
    assert "site_changes" not in view
    assert monitored + "delta_deletion" not in view["facts"]
    assert chosen + "prediction/values" not in view["facts"]
    assert view["facts"][monitored + "status"] == "pass"


def test_comparison_context_is_part_of_the_review_receipt():
    from pathlib import Path
    from aso_agents import shortlist_review

    module = "shortlist_comparison_context.py"
    source = Path(shortlist_review.__file__).parent / module
    assert shortlist_review._IMPLEMENTATION_FINGERPRINT[module] == ev.digest(source.read_text())
