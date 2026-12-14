"""A cross-reference from another version cannot verify this request."""
from importlib import import_module
import pytest

chooser = import_module("aso_agents.transcript_chooser_agent")
A = "ENST00000000112"
B = "ENST00000000113"
X = "NM_000001.3"
Y = "NM_000001.4"


@pytest.fixture
def lookup(monkeypatch):
    index = {}
    calls = []

    def no_rest(path):
        calls.append(path)
        return 200, []

    monkeypatch.setattr(chooser, "_load_local_gtf_stable_id_index", lambda *a: {A: {}, B: {}})
    monkeypatch.setattr(chooser, "_load_local_refseq_transcript_index", lambda *a: index)
    monkeypatch.setattr(chooser, "_local_refseq_cache_identity", lambda *a: ("/test", 0))
    monkeypatch.setattr(chooser, "_get_ensembl_json", no_rest)
    monkeypatch.setattr(chooser, "_frozen_dependency_mode", lambda: False)
    return index, calls


@pytest.mark.parametrize("kind", ["direct", "list"])
def test_correct_record_takes_priority_over_similar_id(lookup, kind):
    _, calls = lookup
    candidates = [{"id": A, "refseq": Y}, {"id": B, "refseq": X if kind == "direct" else [X]}]
    for records in (candidates, candidates[::-1]):
        result = chooser.resolve_external_transcript_accession(X, candidate_transcripts=records)
        assert result["transcript_id"] == B and result["matched_accession"] == X
    assert calls == []


def test_matching_multiple_records_preserves_ambiguity(lookup):
    _, calls = lookup
    result = chooser.resolve_external_transcript_accession(
        X, candidate_transcripts=[{"id": A, "refseq": X}, {"id": B, "refseq": [X]}]
    )
    assert result["ambiguous"] and set(result["transcript_ids"]) == {A, B}
    assert not result.get("transcript_id") and not calls


def test_missing_explicit_version_does_not_match_a_frozen_base_accession(lookup, monkeypatch):
    index, calls = lookup
    index.update({Y: [A], X.split(".")[0]: [A]})
    monkeypatch.setattr(chooser, "_frozen_dependency_mode", lambda: True)
    with pytest.raises(chooser.FrozenDependencyUnavailableError):
        chooser.resolve_external_transcript_accession(X)
    assert chooser.resolve_external_transcript_accession(X.split(".")[0])["transcript_id"] == A
    assert calls == []


def test_explicit_version_not_overridden_by_local_metadata_from_other_release(lookup):
    index, calls = lookup
    index[X] = [B]
    result = chooser.resolve_external_transcript_accession(
        X, candidate_transcripts=[{"id": A, "refseq": Y}, {"id": B}]
    )
    assert result["transcript_id"] == B and result["requested_accession"] == X
    assert calls == []


@pytest.mark.parametrize("display,accepted", [(X, True), (Y, False), (None, False)])
def test_external_search_result_must_attest_the_requested_version(
    lookup, monkeypatch, display, accepted
):
    _, calls = lookup

    def rest(path):
        calls.append(path)
        if "/xrefs/name/" in path:
            return 200, [{"id": A}]
        return 200, [{"display_id": display}] if display else []

    monkeypatch.setattr(chooser, "_get_ensembl_json", rest)
    result = chooser.resolve_external_transcript_accession(X, candidate_transcripts=[{"id": A}])
    assert bool(result) == accepted
    if accepted:
        assert result["matched_accession"] == X
    assert len(calls) == 2 and A in calls[-1]


def test_unversioned_alias_does_not_choose_arbitrarily_between_transcripts(lookup):
    _, calls = lookup
    records = [{"id": A, "refseq": X}, {"id": B, "refseq": Y}]
    found = chooser.resolve_external_transcript_accession(X.split(".")[0], candidate_transcripts=records)
    assert found["ambiguous"] and set(found["transcript_ids"]) == {A, B} and not calls
