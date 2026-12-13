"""Use synthetic observations for source verification and legacy snapshot checks."""
from copy import deepcopy

import pytest

from aso_agents.artifact_io import file_sha256, json_sha256, write_json
from aso_agents.shortlist_evidence import citation, evidence_catalog
from evals import panel_evidence, review, suite


@pytest.fixture
def evidence(tmp_path):
    path = tmp_path / "assessed.json"
    rows = [
        {"Synthesis": "A", "chemistry": "untested", "observed": 0, "annotations": {"a/b~c": "Example"}},
        {"Synthesis": "A", "chemistry": "untested", "observed": 1},
        {"Synthesis": "C", "chemistry": "untested", "observed": None},
    ]
    write_json(path, {"rows": rows})
    a, b = evidence_catalog(rows).values()
    refs = ["/contexts/0/annotations/a~1b~0c", "/contexts/0/observed", "/contexts/1/observed"]
    r = {"candidate_id": a["id"], "why_chosen": "First", "tradeoff": "Open", "evidence_paths": refs,
         "evidence": [citation(a, p) for p in refs],
         "comparison_evidence": [citation(b, "/contexts/0/observed")]}
    row = {"recommendation_order": 1, "molecule_identity": a["identity"],
           "reason": "First", "tradeoff": "Open", "recommendation_review": r}
    return path, {"pool_sha256": file_sha256(path), "records": [row]}


def test_citations_keep_context_and_peer_separate(evidence):
    row, = panel_evidence.verified_sources(*evidence)
    assert row["own"] == {"/rows/0/annotations/a~1b~0c":"Example", "/rows/0/observed":0, "/rows/1/observed":1}
    peer, = row["compared_by_member_sha256"]
    assert peer != row["member_sha256"]
    assert row["compared_by_member_sha256"][peer] == {"/rows/2/observed": None}


@pytest.mark.parametrize("what", ["pool", "reason", "identity", "owner", "row", "location", "wrong_value",
                                 "absent", "pointer", "comparison", "type"])
def test_malformed_or_cross_bound_evidence_is_rejected(evidence, what):
    path, panel = evidence
    row = panel["records"][0]
    r = row["recommendation_review"]
    item = r["evidence"][1]
    if what == "pool":
        path.write_bytes(path.read_bytes()+b" ")
    elif what == "reason":
        row["reason"] = "Another observation"
    elif what == "identity":
        row["molecule_identity"][0] = "C"
    elif what == "owner":
        r["evidence"][1] = r["comparison_evidence"][0]
    elif what == "row":
        item["pool_row_index"] = 1
    elif what == "location":
        item["source_pointer"] = "/rows/1/observed"
    elif what == "wrong_value":
        item["value"] = 1
    elif what == "absent":
        r["evidence"].pop()
    elif what == "pointer":
        item["path"] = r["evidence_paths"][1] = "/contexts/42/observed"
    elif what == "comparison":
        r["comparison_evidence"][0]["value"] = "unknown"
    elif what == "type":
        item["value"] = False
    with pytest.raises(ValueError):
        panel_evidence.verified_sources(path, panel)


def test_archived_sources_are_bound_to_the_old_digest_and_order(tmp_path, evidence):
    sources = panel_evidence.verified_sources(*evidence)
    row = sources[0]
    output = {"text": "Report", "reviewed_panel": [{"order": 1, "member_sha256": row["member_sha256"]}]}
    original = deepcopy(output)
    digest = json_sha256(output)
    path = tmp_path / "panel_sources" / (digest + ".json")
    with pytest.raises(ValueError, match="older panel"):
        panel_evidence.with_reference_sources(tmp_path, output)
    record = {"output_sha256": digest, "cited_evidence": sources, "evidence_sha256": json_sha256(sources)}
    write_json(path, record)
    verified = panel_evidence.with_reference_sources(tmp_path, output)
    assert verified["cited_evidence"] == sources
    assert output == original
    assert review.pair_key({"id": "example"}, "suite", original, output) != review.pair_key(
        {"id": "example"}, "suite", original, verified)
    for key, value in (("output_sha256","other"), ("evidence_sha256","old")):
        write_json(path, {**record,key:value})
        with pytest.raises(ValueError, match="inconsistent"):
            panel_evidence.with_reference_sources(tmp_path, output)
    row["order"] = 2
    write_json(path, {**record, "evidence_sha256": json_sha256(sources)})
    with pytest.raises(ValueError, match="inconsistent"):
        panel_evidence.with_reference_sources(tmp_path, output)


def test_existing_contract_remains_separate_from_an_archived_panel():
    for case in suite.load_suite()[0].values():
        if case["gold"]["type"] == "native":
            snapshot = review.incumbent(case)
            if "reviewed_panel" in snapshot:
                assert len(snapshot["cited_evidence"]) == len(snapshot["reviewed_panel"])
            else:
                assert snapshot == {"output_contract": case["gold"]}


@pytest.mark.parametrize("location", ["summary", "size_reason", "why_chosen", "tradeoff", "panel_role", "row", "copy"])
def test_even_valid_citations_cannot_substitute_for_an_unrendered_explanation(evidence, location):
    path, panel = evidence
    panel["review"] = {}
    row, = panel["records"]
    item = row["recommendation_review"]
    text = "Unresolved [F13]."
    if location in {"summary", "size_reason"}:
        panel["review"][location] = text
    elif location == "row":
        row["panel_role"] = text
    elif location == "copy":
        panel["review"]["recommendations"] = {item["candidate_id"]: {**item, "tradeoff": text}}
    else:
        row[{"why_chosen": "reason"}.get(location, location)] = item[location] = text
    with pytest.raises(ValueError, match="Unresolved"):
        panel_evidence.verified_sources(path, panel)
