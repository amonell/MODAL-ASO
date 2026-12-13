"""A coordinate reference and a design reference can have different roles."""

from copy import deepcopy

import pytest
import run_goal_intake as intake


def objective():
    return {
        "isoform_label": "alternative product",
        "desired_abundance": "decrease",
        "objective_scope": "specific_isoform",
    }


def splice_goal(notation):
    return {
        "intent": "splice_modulation",
        "gene_symbol": "GENE",
        "species": "human",
        "splice_isoform_objectives": [objective()],
        "patient_variant": {"notation": notation, "kind": "cdna"},
    }


@pytest.mark.parametrize(
    "identifier,annotation",
    [
        ("NM_000211.7", ":c.12C>G"),
        ("NM_111112.5", "(GENE):c.12+4G>A"),
        ("NM_123456", ":c.-25A>C"),
        ("XM_122233.10", ":c.*3_*8del"),
        ("NR_000212.2", ":n.100_102del"),
        ("XR_120009", ":r.101a>g"),
        ("ENST00000000111.2", ":c.[8A>G;13G>C]"),
        ("ENSMUST00000000001.3", " : c. 21A>C"),
    ],
)
def test_variant_only_does_not_lock_the_named_product(identifier, annotation):
    text = identifier + annotation
    goal = splice_goal(text)
    before = deepcopy(goal)
    assert not intake._apply_explicit_transcript_lock_from_request_text(goal, "Study " + text + ".")
    assert goal == before
    assert intake._extract_explicit_transcript_accessions_from_text(text) == [identifier]


@pytest.mark.parametrize("kind", ["explicit_id", "reference_accession"])
@pytest.mark.parametrize("source", ["explicit_request_text", "user_request"])
def test_model_inferred_lock_cleared_from_goal_and_independent_envelope_copies(kind, source):
    v = "NM_123456.1:c.12G>A"
    req = "The observed variant is " + v + ". Choose a suitable reference."
    goal = splice_goal(v)
    goal.update(
        transcript_policy="user_locked",
        transcript_lock={"value": "NM_123456.1", "kind": kind, "source": source},
    )
    context = {**deepcopy(goal), "structured_goal": deepcopy(goal)}
    env = {**deepcopy(context), "tasks": [{"task_id": "design", "context": deepcopy(context)}]}
    result = intake._normalize_intake_output({**context, "request_envelope": env}, req)
    for container in (
        result,
        result["request_envelope"],
        result["request_envelope"]["tasks"][0]["context"],
    ):
        for scope in (container, container["structured_goal"]):
            assert "transcript_lock" not in scope
            assert scope.get("transcript_policy") != "user_locked"
            assert scope["patient_variant"]["notation"] == v
            assert "reference_accession" not in scope["splice_isoform_objectives"][0]


@pytest.mark.parametrize("separate", ["NM_123456.1", "NM_123456.2", "ENST00000000123.7"])
def test_separately_supplied_design_reference_is_kept_even_after_an_annotation(separate):
    v = "NM_123456.1:c.12G>A"
    for text in [
        "Variant " + v + ". Use transcript " + separate + ".",
        "Use " + separate + ". Variant " + v,
    ]:
        goal = splice_goal(v)
        intake._apply_explicit_transcript_lock_from_request_text(goal, text)
        assert goal["transcript_lock"]["value"] == separate
        assert goal["transcript_policy"] == "user_locked"
        assert goal["patient_variant"]["notation"] == v


def test_unrelated_prefix_and_neighbouring_version_do_not_substantiate_a_lock():
    goal = splice_goal("NM_123456.6:c.12G>A")
    goal.update(
        transcript_policy="user_locked",
        transcript_lock={"kind": "explicit_id", "source": "user_request", "value": "NM_123456.6"},
    )
    intake._apply_explicit_transcript_lock_from_request_text(
        goal, "Variant NM_123456.6:c.12G>A. Use NM_123456.3. Compare NM_1234567.6."
    )
    assert "transcript_lock" not in goal


def test_confirmed_reference_remains_locked_and_variant_keeps_its_coordinate_accession():
    v = "NM_123456.1:c.12G>A"
    goal = splice_goal(v)
    goal.update(
        transcript_policy="user_locked",
        transcript_lock={
            "kind": "reference_accession",
            "value": "NM_123456.1",
            "source": "reference_selected",
        },
    )
    before = deepcopy(goal)
    intake._apply_explicit_transcript_lock_from_request_text(goal, v)
    assert before == goal


def test_do_not_fill_different_versions_or_count_lookalikes_as_variant_notation():
    for text in ["Use NM_000001.3 or NM_000001.4.", "Use NM_000001.3 and ENST00000000034.5."]:
        goal = {}
        assert not intake._apply_explicit_transcript_lock_from_request_text(goal, text)
        assert not goal
    for text in ["NM_123456.7: choose this transcript.", "Use NM_123456.7: c. means coding."]:
        goal = {}
        assert intake._apply_explicit_transcript_lock_from_request_text(goal, text)
        assert goal["transcript_lock"]["value"] == "NM_123456.7"


@pytest.mark.parametrize("typed", [True, False])
@pytest.mark.parametrize("design", [None, "NM_123456.1", "NM_987654.8"])
def test_source_resolution_is_bound_to_the_annotation_and_cannot_create_a_design_lock(
    monkeypatch, typed, design
):
    ref = "NM_123456.1"
    goal = splice_goal(ref + ":c.12G>A")
    goal["patient_variant"].update(ref="G", alt="A")
    if typed:
        goal["patient_variant"]["reference_accession"] = ref
    if design:
        goal.update(
            transcript_policy="user_locked",
            transcript_lock={"kind": "reference_accession", "value": design, "source": "user_request"},
        )
    previous = deepcopy(goal.get("transcript_lock"))

    def fake(url):
        if "/vep/" in url:
            assert "NM_123456.1" in url
            return [
                {
                    "assembly_name": "GRCh38",
                    "seq_region_name": "7",
                    "start": 501,
                    "strand": 1,
                    "allele_string": "G/A",
                    "transcript_consequences": [
                        {
                            "transcript_id": "ENST00000000001",
                            "gene_id": "ENSG00000000001",
                            "gene_symbol": "GENE",
                            "strand": 1,
                            "biotype": "protein_coding",
                            "variant_allele": "A",
                            "cdna_start": 44,
                            "cds_start": 12,
                        }
                    ],
                }
            ]
        assert "/xrefs/id/ENST00000000001" in url
        return [{"display_id": ref, "primary_id": "NM_123456", "version": "1", "dbname": "RefSeq_mRNA"}]

    monkeypatch.setattr(intake, "_ensembl_variant_json", fake)
    envelope = {}
    result = intake._resolve_patient_variant_context(goal, envelope)
    assert result["status"] == "resolved"
    assert result["reference_accession_resolution"]["reference_accession"] == ref
    assert goal["patient_variant"]["resolved_transcript_id"] == "ENST00000000001"
    assert envelope["patient_variant"] == goal["patient_variant"]
    assert goal["patient_variant"]["reference_accession"] == ref
    for scope in (goal, envelope):
        if design:
            assert scope["transcript_lock"] == previous
        else:
            assert "transcript_lock" not in scope and "transcript_policy" not in scope


@pytest.mark.parametrize(
    "coordinate,typed,returned,expected",
    [
        ("ENST00000000002.4", None, "ENST00000000002", "ENST00000000002"),
        ("ENST00000000002.4", None, "ENST00000000002.4", "ENST00000000002"),
        ("ENST00000000002.4", None, "ENST00000000002.9", None),
        ("ENST00000000003.4", None, "ENST00000000002", None),
        ("NM_123456.1", None, "ENST00000000002", None),
        ("NM_123456.1", "NM_123456.2", "ENST00000000002", None),
    ],
)
def test_independent_design_lock_cannot_stand_in_for_a_missing_variant_reference(
    monkeypatch, coordinate, typed, returned, expected
):
    goal = splice_goal(coordinate + ":c.12G>A")
    if typed:
        goal["patient_variant"]["reference_accession"] = typed
    lock = {"kind": "explicit_id", "value": "ENST00000000001", "source": "user_request"}
    goal.update(transcript_policy="user_locked", transcript_lock=deepcopy(lock))

    def fake(url):
        if "/vep/" in url:
            return [
                {
                    "assembly_name": "GRCh38",
                    "seq_region_name": "7",
                    "start": 501,
                    "strand": 1,
                    "allele_string": "G/A",
                    "transcript_consequences": [
                        {
                            "transcript_id": identifier,
                            "gene_id": "ENSG00000000001",
                            "gene_symbol": "GENE",
                            "strand": 1,
                            "biotype": "protein_coding",
                            "variant_allele": "A",
                            "cdna_start": 44,
                            "cds_start": 12,
                        }
                        for identifier in (lock["value"], returned)
                    ],
                }
            ]
        assert "/xrefs/" in url
        return [{"display_id": "NM_123456.2", "primary_id": "NM_123456", "version": "2"}]

    monkeypatch.setattr(intake, "_ensembl_variant_json", fake)
    result = intake._resolve_patient_variant_context(goal, {})
    assert goal["transcript_lock"] == lock
    if expected:
        assert result["status"] == "resolved" and result["resolved_transcript_id"] == expected
        assert result["transcript_resolution"]["requested_accession"] == coordinate
    else:
        assert result["status"] == "unresolved"
        assert "resolved_transcript_id" not in goal["patient_variant"]


@pytest.mark.parametrize(
    "entry,matches",
    [
        ({"display_id": "NM_987654.3"}, True),
        ({"display_id": "NM_987654", "version": "3"}, True),
        ({"primary_id": "NM_987654.3"}, True),
        ({"display_id": "NM_987654", "version": 2}, False),
        ({"display_id": "NM_987654.3", "version": 2}, False),
        ({"display_id": "NM_987654"}, False),
    ],
)
def test_versioned_accession_requires_consistent_source_evidence(monkeypatch, entry, matches):
    monkeypatch.setattr(intake, "_ensembl_variant_json", lambda *_: [entry])
    result = intake._matching_refseq_transcript_from_vep("NM_987654.3", ["ENST00000000001"])
    assert bool(result) is matches
