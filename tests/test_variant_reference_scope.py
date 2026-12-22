"""A coordinate reference and a design reference can have different roles."""

from copy import deepcopy

import pytest
import run_goal_intake as intake

from aso_agents.intake import constraints as intake_constraints
from aso_agents.intake import services as intake_services
from aso_agents.intake import transcript_choice as intake_transcript_choice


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
    "field",
    [
        "reference_accession",
        "transcript_id",
        "target_transcript_id",
        "ensembl_transcript_id",
        "transcript",
    ],
)
@pytest.mark.parametrize("source", ["user_request", "explicit_request_text", None])
def test_named_product_cannot_inherit_a_coordinate_as_its_identity(field, source):
    accession = "ENST00000000123.5" if field == "ensembl_transcript_id" else "NM_123456.1"
    variant = accession + ":c.12G>A"
    goal = splice_goal(variant)
    goal["splice_isoform_objectives"][0][field] = accession
    if source:
        goal.update(
            transcript_lock={"value": accession, "source": source}, transcript_policy="user_locked"
        )
    goal["patient_variant"]["reference_accession"] = accession
    goal["splice_isoform_objectives"].append(
        {**objective(), "isoform_label": "second", "transcript_id": "ENST00000000987"}
    )
    context = {**deepcopy(goal), "structured_goal": deepcopy(goal)}
    env = {**deepcopy(context), "tasks": [{"task_id": "design", "context": deepcopy(context)}]}
    request = "Study the alternative product. Variant is " + variant + ". Select a reference."
    result = intake._normalize_intake_output({**context, "request_envelope": env}, request)
    for container in [
        result,
        result["request_envelope"],
        result["request_envelope"]["tasks"][0]["context"],
    ]:
        for scope in [container, container["structured_goal"]]:
            assert scope["splice_isoform_objectives"] == [
                objective(),
                goal["splice_isoform_objectives"][1],
            ]
            assert scope["patient_variant"] == goal["patient_variant"]
            assert "transcript_lock" not in scope


@pytest.mark.parametrize(
    "extra",
    [
        {"objective_scope": "specific_transcript"},
        {"objective_scope": "aggregate_class"},
        {"objective_scope": "default_exon_context"},
        {"isoform_label": "NM_123456.1"},
        {"junction_changes": [{"action": "increase"}]},
        {"artifact_ref_path": "supplied.dna"},
        {"snapgene_path": "supplied.dna"},
        {"isoform_label": ""},
        {"objective_scope": None},
    ],
)
def test_coordinate_guard_preserves_other_reference_roles(extra):
    variant = "NM_123456.1:c.12G>A"
    goal = splice_goal(variant)
    goal["splice_isoform_objectives"][0].update({"transcript_id": "NM_123456.1", **extra})
    expected = deepcopy(goal)
    intake._remove_unquoted_user_transcript_lock(goal, "Variant " + variant)
    assert goal == expected


@pytest.mark.parametrize("supplied", ["clarification_answer", "explicit_splice_target", "model_choice"])
def test_separate_structured_reference_survives_product_guard(supplied):
    variant = "NM_123456.1:c.12G>A"
    goal = splice_goal(variant)
    goal["transcript_lock"] = {"value": "NM_123456.1", "source": supplied}
    goal["splice_isoform_objectives"][0]["reference_accession"] = "NM_123456.1"
    expected = deepcopy(goal)
    intake._remove_unquoted_user_transcript_lock(goal, "Variant " + variant)
    assert goal == expected


def test_only_the_unconfirmed_version_of_a_named_product_is_unbound():
    variant = "NM_123456.1:c.12G>A"
    goal = splice_goal(variant)
    goal["splice_isoform_objectives"] = [
        {**objective(), "transcript_id": accession}
        for accession in ("NM_123456", "NM_123456.1", "NM_123456.2")
    ]
    intake._remove_unquoted_user_transcript_lock(
        goal, "Study " + variant + ". Use NM_123456.2 for design."
    )
    assert [o.get("transcript_id") for o in goal["splice_isoform_objectives"]] == [
        "NM_123456",
        None,
        "NM_123456.2",
    ]
    explicit = splice_goal(variant)
    explicit["splice_isoform_objectives"][0]["transcript_id"] = "NM_123456.1"
    intake._remove_unquoted_user_transcript_lock(
        explicit, "Study " + variant + ". Use NM_123456.1 for design."
    )
    assert explicit["splice_isoform_objectives"][0]["transcript_id"] == "NM_123456.1"


def test_removing_a_coordinate_copy_keeps_provenance_for_confirmed_products():
    goal = splice_goal("NM_123456.1:c.12G>A")
    goal["splice_isoform_objectives"] = [
        {**objective(), "isoform_label": label, "transcript_id": "NM_123456.1"}
        for label in ("named", "confirmed")
    ]
    goal["isoform_transcript_confirmations"] = [
        {"isoform_label": "confirmed", "transcript_id": "NM_123456.1", "decision": "accept"}
    ]
    intake._remove_unquoted_user_transcript_lock(goal, "Variant NM_123456.1:c.12G>A")
    assert [o.get("transcript_id") for o in goal["splice_isoform_objectives"]] == [None, "NM_123456.1"]


@pytest.mark.parametrize("identifier", ["NM_123456.1", "ENST00000000123.5"])
def test_product_matching_is_reached_when_only_a_coordinate_was_supplied(monkeypatch, identifier):
    text = "Choose a reference for the alternative product. Variant " + identifier + ":c.12G>A."
    source = splice_goal(identifier + ":c.12G>A")
    source["splice_isoform_objectives"][0]["transcript_id"] = identifier
    source["transcript_lock"] = {"source": "user_request", "value": identifier, "kind": "explicit_id"}
    source["transcript_policy"] = "user_locked"
    result = intake._normalize_intake_output({"structured_goal": source}, text)
    choices = [{"id": "ENST00000000123", "version": 5}, {"id": "ENST00000000987", "version": 2}]
    monkeypatch.setattr(intake_services, "list_transcripts", lambda **kw: {"transcripts": choices})

    def unexpected(*args, **kwargs):
        pytest.fail("Coordinate alone bypassed matching by product name")

    monkeypatch.setattr(intake_services, "resolve_external_transcript_accession", unexpected)
    monkeypatch.setattr(intake_transcript_choice, "_fetch_transcript_structure", unexpected)

    class ReachedMatching(BaseException):
        pass

    def match(gene, label, options, **kw):
        assert gene == "GENE" and label == "alternative product"
        assert options == choices
        assert "transcript_id" not in kw["objective"]
        raise ReachedMatching()

    monkeypatch.setattr(intake_services, "auto_match_isoform_transcript", match)
    with pytest.raises(ReachedMatching):
        intake._resolve_isoform_transcripts(
            result["structured_goal"], result, allow_interactive=False, user_request=text
        )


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
@pytest.mark.parametrize("prefix", ["", "GENE "])
def test_source_resolution_is_bound_to_the_annotation_and_cannot_create_a_design_lock(
    monkeypatch, typed, design, prefix
):
    ref = "NM_123456.1"
    original = prefix + ref + ":c.12G>A"
    goal = splice_goal(original)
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
            assert "GENE" not in url and "%20" not in url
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

    monkeypatch.setattr(intake_constraints, "_ensembl_variant_json", fake)
    envelope = {}
    result = intake._resolve_patient_variant_context(goal, envelope)
    assert result["status"] == "resolved"
    assert result["reference_accession_resolution"]["reference_accession"] == ref
    assert goal["patient_variant"]["resolved_transcript_id"] == "ENST00000000001"
    assert envelope["patient_variant"] == goal["patient_variant"]
    assert goal["patient_variant"]["reference_accession"] == ref
    assert goal["patient_variant"]["notation"] == original
    if prefix:
        assert result["hgvs_query_resolution"]["method"] == "separate_gene_label"
        assert result["hgvs_query_resolution"]["reference"] == ref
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

    monkeypatch.setattr(intake_constraints, "_ensembl_variant_json", fake)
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
    monkeypatch.setattr(intake_constraints, "_ensembl_variant_json", lambda *_: [entry])
    result = intake._matching_refseq_transcript_from_vep("NM_987654.3", ["ENST00000000001"])
    assert bool(result) is matches
