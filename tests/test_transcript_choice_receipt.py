"""The run must say how it selected a transcript and respect a supplied version."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

import run_goal_intake as intake
from aso_agents import report_explainer, pipeline_tools, transcript_rules


A = "ENST00000000112"
B = "ENST00000000113"
X = "NM_000000.7"


def goal(identifier=None):
    data = dict(gene_symbol="GENE", intent="splice_modulation", species="human")
    if identifier:
        data["transcript_policy"] = "user_locked"
        data["transcript_lock"] = dict(
            kind="reference_accession" if identifier == X else "explicit_id", value=identifier
        )
    return data


def structure(identifier, version=3):
    return {
        "id": identifier,
        "version": version,
        "strand": 1,
        "seq_region_name": "2",
        "exons_tx": [{"start": 1, "end": 50, "index": 1}, {"start": 100, "end": 150, "index": 2}],
    }


@pytest.fixture
def sources(monkeypatch):
    data = {"transcripts": [{"id": A}, {"id": B}], "structures": {i: structure(i) for i in (A, B)}}
    monkeypatch.setattr(
        intake, "_default_splice_context_transcript_listing", lambda *a, **kw: deepcopy(data)
    )
    monkeypatch.setattr(
        intake,
        "_fetch_transcript_structure",
        lambda *a, **kw: pytest.fail("Unexpected additional lookup"),
    )
    monkeypatch.setattr(intake, "_compute_splice_site_plan", lambda *a, **kw: ([], []))
    monkeypatch.setattr(intake, "_compute_steric_regions", lambda *a, **kw: [])
    return data


@pytest.mark.parametrize(
    "first,second,expected,basis,description",
    [
        ({"is_canonical": True}, {"is_mane_select": True}, B, "mane_select", "MANE Select"),
        ({"is_mane_select": "false"}, {"is_canonical": 1}, B, "canonical", "canonical"),
        (
            {"is_mane_select": True, "mane_select": False},
            {"is_canonical": True},
            B,
            "canonical",
            "canonical",
        ),
        ({"is_canonical": True}, {"MANE_Select": True}, B, "mane_select", "MANE Select"),
        (
            {"length": 10, "cdna_length": 9},
            {"length": 50, "cdna_length": 5},
            B,
            "genomic_span",
            "longest genomic span",
        ),
        ({}, {}, A, "catalog_order", "first eligible entry"),
    ],
)
def test_reason_uses_actual_selection_fields_and_reaches_the_reader(
    sources, first, second, expected, basis, description
):
    sources["transcripts"][0].update(first)
    sources["transcripts"][1].update(second)
    g, payload = goal(), {}
    result = intake._ensure_default_splice_context(g, payload)
    chosen = result["isoform_transcripts"][expected]
    info = chosen["match_info"]
    assert info["selection_basis"] == basis and description in info["rationale"]
    assert (
        g["isoform_transcripts"][expected]["match_info"]
        == info
        == payload["isoform_transcripts"][expected]["match_info"]
    )
    assert result["resolved_transcript_strategy"]["source"] == "resolver_inferred"
    assert (
        chosen["metadata"]["is_mane_select"] is None
    )  # lookup flags alone cannot change structure metadata
    context = report_explainer._build_transcript_context(g, payload)
    assert description in context["items"][0]["summary"]
    text = report_explainer._build_design_output_summary_markdown(
        {"structured_goal": g, "tiling": {"count": 2}}
    )
    assert expected + ".3" in text and description in text and "tissue" in text
    assert "resolver_inferred" not in text
    assert not any(token in text for token in ["catalog_order", "genomic_span", "mane_select"])


def test_missing_exon_information_names_fallback_without_claiming_ensembl_outage(sources):
    sources["transcripts"][0].update(is_mane_select=True)
    sources["structures"][A].pop("exons_tx")
    data = intake._ensure_default_splice_context(goal(), {})
    info = data["isoform_transcripts"][B]["match_info"]
    assert (
        info["method"] == "default_splice_context_fallback"
        and info["selection_basis"] == "available_alternative"
    )
    assert A in info["rationale"] and B in info["rationale"] and "Ensembl" not in info["rationale"]
    assert "canonical" not in info["rationale"]


def test_correct_version_reported_as_a_request_not_a_default(sources):
    g = goal(A)
    g["transcript_lock"]["version"] = 3
    sources["transcripts"][0].update(version=3)
    sources["transcripts"][1].update(is_mane_select=True)
    data = intake._ensure_default_splice_context(g, {})
    info = data["isoform_transcripts"][A]["match_info"]
    assert info["selection_basis"] == "supplied_id" and A + ".3" in info["rationale"]
    assert data["resolved_transcript_strategy"]["source"] == "user_locked"
    assert g["transcript_lock"]["value"] == A


@pytest.mark.parametrize(
    "issue",
    [
        "absent",
        "wrong_listing",
        "wrong_structure",
        "different_id",
        "separate_version",
        "contradiction",
        "missing_exons",
        "missing_structure_version",
        "refseq_no_match",
        "refseq_unavailable",
    ],
)
def test_a_locked_accession_is_never_replaced_silently(sources, issue, monkeypatch):
    g = goal(A + ".3")
    sources["transcripts"][0].update(version=3)
    sources["transcripts"][1].update(is_canonical=True)
    if issue == "absent":
        sources["transcripts"].pop(0)
    elif issue == "wrong_listing":
        sources["transcripts"][0].update(version=8)
    elif issue == "wrong_structure":
        sources["structures"][A]["version"] = 4
    elif issue == "different_id":
        sources["structures"][A]["id"] = B
    elif issue == "separate_version":
        g["transcript_lock"].update(value=A, version=8)
    elif issue == "contradiction":
        g["transcript_lock"]["version"] = 2
    elif issue == "missing_exons":
        sources["structures"][A].pop("exons_tx")
    elif issue == "missing_structure_version":
        sources["structures"][A].pop("version")
    else:
        g = goal(X)
        match = None
        if issue == "refseq_unavailable":
            match = {"transcript_id": A, "method": "external_accession_xref", "confidence": "high"}
            sources["structures"][A]["exons_tx"] = []
        monkeypatch.setattr(intake, "resolve_external_transcript_accession", lambda *a, **kw: match)
    before = deepcopy(g)
    outcome = {}
    with pytest.raises(ValueError, match="transcript") as problem:
        intake._ensure_default_splice_context(g, outcome)
    assert g["transcript_lock"]["value"] in str(problem.value)
    assert g == before and not outcome


def test_refseq_keeps_the_requested_id_and_the_verified_annotation(sources, monkeypatch):
    monkeypatch.setattr(
        intake,
        "resolve_external_transcript_accession",
        lambda *a, **kw: {"transcript_id": A, "method": "external_accession_xref", "confidence": "high"},
    )
    data = intake._ensure_default_splice_context(goal(X), {})
    info = data["isoform_transcripts"][A]["match_info"]
    assert info["selection_basis"] == "supplied_cross_reference" and info["reference_accession"] == X
    assert (
        info["confidence"] == "high" and data["resolved_transcript_strategy"]["source"] == "user_locked"
    )
    # A resolver without version evidence must not invent an exact alias receipt.
    assert not data["isoform_transcripts"][A]["metadata"]["reference_accession_resolution"][
        "exact_accession_verified"
    ]


def test_verified_cross_reference_survives_reuse(sources, monkeypatch):
    monkeypatch.setattr(
        intake,
        "resolve_external_transcript_accession",
        lambda *a, **kw: {
            "transcript_id": A,
            "method": "local_gencode_refseq_xref",
            "requested_accession": X,
        },
    )
    g = goal(X)
    first = intake._ensure_default_splice_context(g, {})
    assert first["isoform_transcripts"][A]["metadata"]["reference_accession_resolution"][
        "exact_accession_verified"
    ]
    second = intake._ensure_default_splice_context(g, {})
    assert first == second


def test_structure_can_verify_version_omitted_by_list(sources):
    data = intake._ensure_default_splice_context(goal(B + ".3"), {})
    assert data["isoform_transcripts"][B]["versioned_id"] == B + ".3"
    assert data["resolved_transcript_strategy"]["source"] == "user_locked"


def test_missing_both_listing_and_structure_version_remains_unresolved(sources):
    sources["structures"][B].pop("version")
    with pytest.raises(ValueError, match=B):
        intake._ensure_default_splice_context(goal(B + ".3"), {})


def test_service_error_during_cross_reference_lookup_is_not_a_missing_user_choice(sources, monkeypatch):
    def unavailable(*a, **kw):
        raise intake.EnsemblServiceError("service unavailable")

    monkeypatch.setattr(intake, "resolve_external_transcript_accession", unavailable)
    with pytest.raises(intake.EnsemblServiceError):
        intake._ensure_default_splice_context(goal(X), {})


@pytest.mark.parametrize(
    "result",
    [
        {"ambiguous": True},
        {"requested_accession": "NM_000000.2"},
        {"method": "local_gencode_refseq_xref"},
        {"method": "candidate_metadata_xref", "matched_accession": "NM_000000.1"},
    ],
)
def test_ambiguous_or_wrong_version_cannot_confirm_refseq_lock(sources, monkeypatch, result):
    monkeypatch.setattr(
        intake, "resolve_external_transcript_accession", lambda *a, **kw: {"transcript_id": A, **result}
    )
    with pytest.raises(ValueError, match=X):
        intake._ensure_default_splice_context(goal(X), {})


def test_reused_catalog_selects_the_requested_record_and_retains_others(sources, monkeypatch):
    g = goal(B + ".3")
    g["isoform_transcripts"] = {
        i: dict(transcript_id=i, versioned_id=i + ".3", exons_tx=s["exons_tx"], chrom="2", strand="+")
        for i, s in sources["structures"].items()
    }
    observed = []
    monkeypatch.setattr(
        intake, "_seed_default_splice_context_direction", lambda g, label: observed.append(label)
    )
    result = intake._ensure_default_splice_context(g, {})
    assert observed == [B]
    assert result["resolved_transcript_strategy"]["source"] == "user_locked"
    assert set(result["isoform_transcripts"]) == {A, B}


def test_reused_catalog_cannot_override_request_with_stale_first_record(sources):
    g = goal(B + ".3")
    g["isoform_transcripts"] = {
        A: dict(transcript_id=A, versioned_id=A + ".3", exons_tx=sources["structures"][A]["exons_tx"])
    }
    before = deepcopy(g)
    with pytest.raises(ValueError, match=B):
        intake._ensure_default_splice_context(g, {})
    assert before == g


def test_missing_id_requests_a_correction_instead_of_silently_selecting_alternative(
    tmp_path, sources, monkeypatch
):
    sources["transcripts"].pop(0)
    g = goal(A + ".3")
    g["target_context"] = "general human baseline"
    state_path = tmp_path / "state.json"
    state = dict(
        status="goal_schema_ready",
        phase="goal_schema_ready",
        request="Use " + A + ".3 for this gene.",
        run_dir=str(tmp_path),
        active_runner={"tool": "tool_resolve_isoforms_and_sites"},
        force_rerun_stages=[],
    )
    state_path.write_text(json.dumps(state))
    context = {
        "payload": {},
        "structured_goal": g,
        "final_payload": {"structured_goal": g},
        "request_envelope": {},
    }
    monkeypatch.setattr(
        transcript_rules, "resolve_transcript_rule", lambda *a: {"status": "not_applicable"}
    )
    monkeypatch.setattr(pipeline_tools, "provider_credentials_available", lambda: False)
    monkeypatch.setattr(
        pipeline_tools,
        "_prepare_execution_stage",
        lambda **kw: {"status": "ok", "state": state, "run_dir": str(tmp_path)},
    )
    monkeypatch.setattr(pipeline_tools, "_load_goal_context_from_run_dir", lambda _: context)
    monkeypatch.setattr(pipeline_tools, "_save_goal_payload", lambda *a: None)
    monkeypatch.setattr(
        pipeline_tools,
        "_maybe_rename_run_dir_with_gene",
        lambda **kw: (
            str(tmp_path),
            context["payload"],
            g,
            context["final_payload"],
            False,
            str(state_path),
        ),
    )
    monkeypatch.setattr(
        pipeline_tools,
        "_goal_runtime_module",
        lambda: SimpleNamespace(
            _resolve_isoform_transcripts=lambda *a, **kw: {},
            _ensure_default_splice_context=intake._ensure_default_splice_context,
        ),
    )
    result = pipeline_tools.tool_resolve_isoforms_and_sites(str(state_path))
    assert result.get("needs_user_input") and A + ".3" in result["questions"][0], result
    assert result["clarification_kind"] == "goal_intake"
    assert pipeline_tools._load_state(str(state_path))["clarification"]["restart_stage"] == "intake"
    assert "isoform_transcripts" not in g
