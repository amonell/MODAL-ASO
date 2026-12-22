"""Check the accession and exact coordinate expression sent to the reference service."""
from copy import deepcopy
from urllib.parse import unquote

import pytest
import run_goal_intake as intake

from aso_agents.intake import constraints as intake_constraints


def checked(goal):
    saved = deepcopy(goal)
    result = intake._source_backed_hgvs_query(goal, goal["patient_variant"], species_name="homo_sapiens")
    assert goal == saved
    return result


@pytest.mark.parametrize(
    "reference", ["NM_999888.7", "ENST00000000001.2", "NR_123456.6", "XM_100000.1", "ENSMUST00000000001"]
)
@pytest.mark.parametrize(
    "coordinate", ["c.12+35A>G", "n.9C>T", "r.123a>g", "c.*10C>T", "c.-10_1del", "c.12_13insAA"]
)
def test_matching_gene_label_is_separate_from_the_accession(reference, coordinate):
    goal = {
        "gene_symbol": "DEMO2",
        "patient_variant": {
            "notation": f"demo2  {reference}: {coordinate}",
            "reference_accession": reference,
            "transcript_id": reference,
            "gene_symbol": "Demo2",
        },
    }
    q, details = checked(goal)
    assert q == f"{reference}:{coordinate}"
    assert details == {"status": "resolved", "method": "separate_gene_label", "reference": reference}


@pytest.mark.parametrize(
    "conflict", ["gene", "other_gene", "version", "accession", "two_transcripts", "no_gene"]
)
def test_conflicting_identifiers_do_not_send_a_guessed_query(monkeypatch, conflict):
    ref = "NM_999888.7"
    item = {"notation": f"GENE {ref}:c.12+35A>G", "reference_accession": ref, "transcript_id": ref}
    goal = {"species": "human", "gene_symbol": "GENE", "patient_variant": item}
    if conflict == "gene":
        goal["gene_symbol"] = "OTHER"
    if conflict == "other_gene":
        item["gene_symbol"] = "OTHER"
    if conflict == "version":
        item["reference_accession"] = "NM_999888.6"
    if conflict == "accession":
        item["reference_accession"] = "NM_999889.7"
    if conflict == "two_transcripts":
        item["transcript_id"] = "NM_999888.2"
    if conflict == "no_gene":
        goal.pop("gene_symbol")
    monkeypatch.setattr(
        intake_constraints, "_ensembl_variant_json", lambda u: pytest.fail("Conflicting reference was submitted")
    )
    q, details = checked(goal)
    assert not q and details["status"] == "unresolved"
    result = intake._resolve_patient_variant_context(goal, {})
    assert result["status"] == "unresolved" and result["reason"] == details["reason"]


@pytest.mark.parametrize(
    "notation",
    [
        "NM_999888.7:c.12+35A>G",
        "NM_999888.7(GENE):c.12A>G",
        "NC_000001.7:g.13C>T",
        "NP_999888.7:p.Arg14Gln",
        "GENE NM_999888.7:c.12+35A>G detail",
        "GENE extra NM_999888.7:c.1C>T",
        "GENE:NM_999888.7:c.12A>G",
        "GENE NM_999888.7:c.12A>G/NM_999888.8:c.1C>T",
    ],
)
def test_do_not_strip_other_prefixes_or_silently_truncate_text(notation):
    assert checked({"gene_symbol": "GENE", "patient_variant": {"notation": notation}}) == (notation, {})


def test_the_gene_can_be_attested_on_the_variant_only_and_an_existing_lookup_failure_stays_unresolved(
    monkeypatch,
):
    ref = "ENST00000000001.5"
    coordinate = "c.12+35A>G"
    item = {"gene_symbol": "X-1", "notation": f"X-1\t{ref}:{coordinate}", "transcript_id": ref}
    goal = {"species": "human", "patient_variant": deepcopy(item)}
    sent = []

    def no_results(url):
        sent.append(url)
        return []

    monkeypatch.setattr(intake_constraints, "_ensembl_variant_json", no_results)
    result = intake._resolve_patient_variant_context(goal, {})
    assert len(sent) == 1 and unquote(sent[0]).endswith("/hgvs/" + ref + ":" + coordinate)
    assert "%2B" in sent[0] and "%3E" in sent[0]
    assert result["status"] == "unresolved" and result["source_url"] == sent[0]
    assert goal["patient_variant"]["notation"] == item["notation"]
