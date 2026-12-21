"""The run must say how it selected a transcript and respect a supplied version."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

import run_goal_intake as intake
from aso_agents import report_explainer, pipeline_tools, transcript_rules

from aso_agents.intake import services as intake_services
from aso_agents.intake import splice_plan as intake_splice_plan
from aso_agents.intake import strategy as intake_strategy
from aso_agents.intake import transcript_choice as intake_transcript_choice
from aso_agents.pipeline import checkpoints as pipeline_checkpoints
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import tiling as pipeline_tiling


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
        intake_strategy, "_default_splice_context_transcript_listing", lambda *a, **kw: deepcopy(data)
    )
    monkeypatch.setattr(
        intake_transcript_choice,
        "_fetch_transcript_structure",
        lambda *a, **kw: pytest.fail("Unexpected additional lookup"),
    )
    monkeypatch.setattr(intake_splice_plan, "_compute_splice_site_plan", lambda *a, **kw: ([], []))
    monkeypatch.setattr(intake_strategy, "_compute_steric_regions", lambda *a, **kw: [])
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


@pytest.mark.parametrize("legacy", [False, True])
def test_software_reference_never_becomes_a_user_choice(sources, legacy):
    data = goal(A + ".3")
    if legacy:
        data["transcript_lock"]["note"] = "Transcript resolved for atomic splice evaluation."
    else:
        from aso_agents.transcript_choice import remember_automatic_reference

        data = goal()
        remember_automatic_reference(data, A + ".3")
    final = {}
    result = intake._ensure_default_splice_context(data, final)
    assert result["resolved_transcript_strategy"]["source"] == "resolver_inferred"
    entry = result["isoform_transcripts"][A]
    assert entry["transcript_id"] == A and entry["versioned_id"] == A + ".3"
    assert entry["match_info"]["selection_basis"] == "automatic_reference"
    assert "user_locked" not in json.dumps(entry["match_info"])
    assert intake._select_primary_transcript(data)[0].partition(".")[0] == A
    context = report_explainer._build_transcript_context(data, final)
    assert context["policy"] == "agent_choice"
    assert "automatically" in context["items"][0]["summary"]
    text = report_explainer._build_design_output_summary_markdown(
        {"structured_goal": data, "tiling": {"count": 2}}
    )
    assert "automatically" in text and A + ".3" in text and "tissue" in text
    assert "request specified" not in text and "MANE Select" not in text


@pytest.mark.parametrize("flags, match, expected, detail", [
    ({"is_mane_select": True}, B, B, "requested description"),
    ({"is_mane_select": True}, None, A, "MANE Select"),
    ({"is_canonical": True}, None, A, "canonical"),
    ({}, None, B, "largest reported length"),
])
def test_noninteractive_choice_saves_its_actual_basis(monkeypatch, flags, match, expected, detail):
    from aso_agents.transcript_choice import choice_summary, remember_automatic_reference

    data = goal()
    listings = [{"id": A, "length": 10, **flags}, {"id": B, "length": 15}]
    monkeypatch.setattr(intake_services, "list_transcripts", lambda **kw: {"transcripts": listings})
    monkeypatch.setattr(intake_services, "auto_match_isoform_transcript",
                        lambda *a, **kw: {"transcript_id": match, "rationale": "PRIVATE_MARKER"})
    selected, origin = intake._recommend_transcript_for_splice_eval(
        data, user_request="Use the listed product.", allow_interactive=False)
    assert selected == expected
    remember_automatic_reference(data, selected, origin)
    text = choice_summary(data)[0]
    assert expected in text and detail in text and "PRIVATE_MARKER" not in text
    assert intake._select_primary_transcript(data)[0] == expected
    assert report_explainer._build_transcript_context(data, {})["items"][0]["summary"] == text


def test_automatic_reference_round_trip_without_an_isoform_catalog(tmp_path):
    from aso_agents.transcript_choice import choice_summary, remember_automatic_reference

    data = goal()
    remember_automatic_reference(data, A + ".3")
    pipeline_tools._save_goal_payload(str(tmp_path), {"request": "Choose the reference."}, data, {})
    saved = json.loads(next(tmp_path.glob("**/structured_goal.json")).read_text())
    assert saved["transcript_policy"] == "agent_choice"
    assert saved["transcript_lock"]["source"] == "automatic_splice_reference"
    assert intake._select_primary_transcript(saved) == (A + ".3", None)
    assert A + ".3" in choice_summary(saved)[0]
    item, = report_explainer._build_transcript_context(saved, {})["items"]
    assert "automatically" in item["summary"] and item["transcript_id"] == A + ".3"


def test_legacy_software_choice_keeps_the_saved_record_intact():
    from aso_agents.transcript_choice import choice_summary

    data = goal(A)
    data["transcript_lock"]["note"] = "Transcript resolved for atomic splice evaluation."
    data["isoform_transcripts"] = {A: {
        "transcript_id": A, "versioned_id": A + ".3",
        "match_info": {"method": "transcript_lock", "confidence": "user_locked",
                       "selection_basis": "supplied_id", "requested_accession": A},
    }}
    original = deepcopy(data)
    lines = choice_summary(data)
    assert "automatically" in lines[0] and A + ".3" in lines[0]
    assert "request specified" not in lines[0]
    assert data == original
    # The same label attached to a different record cannot establish attribution.
    data["isoform_transcripts"][A]["versioned_id"] = B + ".3"
    assert not any("automatically" in line for line in choice_summary(data))
    assert not any("request specified" in line for line in choice_summary(data))


def test_unknown_reference_source_cannot_be_rendered_as_an_explanation():
    from aso_agents.transcript_choice import choice_summary, remember_automatic_reference

    data = goal()
    remember_automatic_reference(data, A + ".3", "UNREVIEWED_TEXT")
    text = choice_summary(data)[0]
    assert "automatically" in text and "UNREVIEWED_TEXT" not in text
    data["transcript_lock"]["source"] = ["unexpected"]
    assert not choice_summary(data)


def test_missing_automatic_reference_does_not_claim_an_origin(monkeypatch):
    monkeypatch.setattr(intake_services, "list_transcripts", lambda **kw: {"transcripts": []})
    monkeypatch.setattr(intake_services, "auto_match_isoform_transcript", lambda *a, **kw: None)
    assert intake._recommend_transcript_for_splice_eval(
        goal(), user_request="Use the listed product.", allow_interactive=False
    ) == (None, None)


def test_explicit_user_choice_takes_precedence_over_a_stale_software_note(sources):
    data = goal(A + ".3")
    data["transcript_lock"].update(source="explicit_request_text",
                                   note="Transcript resolved for atomic splice evaluation.")
    result = intake._ensure_default_splice_context(data, {})
    assert result["resolved_transcript_strategy"]["source"] == "user_locked"
    assert result["isoform_transcripts"][A]["match_info"]["selection_basis"] == "supplied_id"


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


def described_transcript():
    data = goal(A)
    description = "canonical protein-coding transcript"
    data["transcript_lock"].update(source="resolved_user_rule", original_rule=description)
    data["transcript_rule_resolution"] = dict(
        status="resolved",
        rule=description,
        rule_quote="Use the " + description + ".",
        selected_transcript_id=A,
        annotation={"id": A, "versioned_id": A + ".3"},
        plan={"filters": {"is_canonical": True, "biotype": "protein_coding"}, "order_by": None},
    )
    return data


def test_named_rule_identifies_the_software_as_the_source_of_the_accession(sources):
    g = described_transcript()
    payload = {}
    result = intake._ensure_default_splice_context(g, payload)
    entry = result["isoform_transcripts"][A]
    info = entry["match_info"]
    assert info["method"] == "resolved_user_rule"
    assert info["selection_basis"] == "requested_description"
    assert "requested_accession" not in info
    assert entry["transcript_id"] == A
    assert payload["isoform_transcripts"][A]["match_info"] == info
    assert entry["exons_tx"] == sources["structures"][A]["exons_tx"]
    assert "description" in info["rationale"] and A + ".3" in info["rationale"]


@pytest.mark.parametrize("with_table", [True, False])
@pytest.mark.parametrize("description", [True, False])
def test_local_report_keeps_transcript_reason_out_of_compact_manifest(
    tmp_path, monkeypatch, sources, with_table, description
):
    from aso_agents.transcript_choice import choice_summary

    data = described_transcript() if description else goal(A)
    final = {"tiling_results": {"count": 2}} if with_table else {}
    intake._ensure_default_splice_context(data, final)
    expected = choice_summary(data)
    assert expected and ("description" in expected[0]) == description
    data["isoform_transcripts"][A]["private"] = "PRIVATE_MARKER"
    saved = deepcopy(data["isoform_transcripts"])
    from aso_agents.pipeline import checkpoints, recommendations, report_payload, stage, state, tiling

    monkeypatch.setattr(
        stage,
        "_prepare_execution_stage",
        lambda **kw: {"status": "ok", "state": {}, "run_dir": str(tmp_path)},
    )
    monkeypatch.setattr(state, "_run_path", lambda root, name: tmp_path / name)
    monkeypatch.setattr(
        tiling,
        "_load_goal_context_from_run_dir",
        lambda root: {"payload": {}, "structured_goal": data, "final_payload": final},
    )
    monkeypatch.setattr(recommendations, "_emit_v2_generated_design_artifacts", lambda *a, **kw: {})
    monkeypatch.setattr(checkpoints, "_save_goal_payload", lambda *a: None)
    monkeypatch.setattr(stage, "_promote_atomic_status", lambda **kw: kw)
    monkeypatch.setattr(
        report_payload,
        "_generate_report_explainer",
        lambda **kw: {
            "explainer": {"summary": {"headline": "Example"}, "key_decisions": [{"title": "Decision"}]}
        },
    )
    result = pipeline_tools.tool_write_markdown_report(str(tmp_path / "state.json"))
    assert result["status"] == "report_markdown_ready"
    manifest = final["report_payload"]
    assert bool(manifest.get("tiling")) == with_table
    assert "isoform_transcripts" not in manifest["structured_goal"]
    markdown = (tmp_path / "report.md").read_text()
    assert "PRIVATE_MARKER" not in markdown + json.dumps(manifest)
    assert data["isoform_transcripts"] == saved
    for line in expected:
        assert markdown.count(line) == 1
    assert ("tissue of interest" in markdown) == description


@pytest.mark.parametrize(
    "old_record",
    [
        None,
        {"method": "user_provided_transcript_id"},
        {"method": "transcript_lock", "selection_basis": "supplied_id", "requested_accession": A},
    ],
)
def test_saved_rule_reaches_both_reports_without_rewriting_history(old_record):
    g = described_transcript()
    entry = {"transcript_id": A, "versioned_id": A + ".3"}
    if old_record:
        entry["match_info"] = deepcopy(old_record)
    g["isoform_transcripts"] = {A: entry}
    before = deepcopy(g)
    context = report_explainer._build_transcript_context(
        g, {"isoform_transcripts": g["isoform_transcripts"]}
    )
    lines = report_explainer._build_design_output_summary_markdown(
        {"structured_goal": g, "tiling": {"count": 2}}
    )
    assert g == before
    for text in (lines, context["items"][0]["summary"]):
        assert A + ".3" in text and "description" in text and "canonical" in text
        assert "request specified transcript" not in text and "user_provided_transcript_id" not in text
    assert "tissue" in lines


def test_an_unrelated_accession_or_unverified_rule_cannot_borrow_a_description():
    from aso_agents.transcript_choice import choice_summary

    data = described_transcript()
    data["isoform_transcripts"] = {
        B: {
            "transcript_id": B,
            "match_info": {
                "method": "transcript_lock",
                "selection_basis": "supplied_id",
                "requested_accession": B,
            },
        }
    }
    assert choice_summary(data) == [f"The request specified transcript {B}."]
    data["isoform_transcripts"] = {
        A: {
            "transcript_id": A,
            "versioned_id": A + ".9",
            "match_info": {"method": "user_provided_transcript_id"},
        }
    }
    assert all(
        "canonical" not in text and "specified transcript" not in text for text in choice_summary(data)
    )
    data["isoform_transcripts"][A]["versioned_id"] = A + ".3"
    data["transcript_rule_resolution"]["plan"]["filters"]["<unsafe>"] = "private value"
    data["transcript_rule_resolution"]["rule_quote"] = "private value"
    text = " ".join(choice_summary(data))
    assert A + ".3" in text and "<unsafe>" not in text and "private value" not in text


@pytest.mark.parametrize(
    "plan", [None, [], {"filters": 42}, {"filters": {}, "unresolved_reason": "ambiguous"}]
)
def test_unusable_selection_plan_does_not_create_a_literal_user_request(plan):
    from aso_agents.transcript_choice import choice_summary

    data = described_transcript()
    data["transcript_rule_resolution"]["plan"] = plan
    data["isoform_transcripts"] = {A: {"transcript_id": A, "versioned_id": A + ".3"}}
    reason = choice_summary(data)[0]
    assert "do not verify" in reason and "request specified" not in reason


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
        monkeypatch.setattr(intake_services, "resolve_external_transcript_accession", lambda *a, **kw: match)
    before = deepcopy(g)
    outcome = {}
    with pytest.raises(ValueError, match="transcript") as problem:
        intake._ensure_default_splice_context(g, outcome)
    assert g["transcript_lock"]["value"] in str(problem.value)
    assert g == before and not outcome


def test_refseq_keeps_the_requested_id_and_the_verified_annotation(sources, monkeypatch):
    monkeypatch.setattr(
        intake_services,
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
        intake_services,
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


@pytest.mark.parametrize("automatic", [False, True])
def test_cross_reference_attribution_is_separate_from_version_verification(sources, monkeypatch, automatic):
    from aso_agents.transcript_choice import choice_summary, remember_automatic_reference

    monkeypatch.setattr(
        intake_services, "resolve_external_transcript_accession",
        lambda *a, **kw: {"transcript_id": A, "method": "local_gencode_refseq_xref",
                          "requested_accession": X},
    )
    data = goal(X)
    if automatic:
        data = goal()
        remember_automatic_reference(data, X)
    else:
        data["transcript_lock"]["source"] = "reference_selected"
    first = intake._ensure_default_splice_context(data, {})
    assert first["isoform_transcripts"][A]["metadata"]["reference_accession_resolution"][
        "exact_accession_verified"
    ]
    assert first == intake._ensure_default_splice_context(data, {})
    text = choice_summary(data)[0]
    assert X in text and A + ".3" in text
    assert ("automatically" in text) is automatic
    assert ("requested accession" in text) is not automatic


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

    monkeypatch.setattr(intake_services, "resolve_external_transcript_accession", unavailable)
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
        intake_services, "resolve_external_transcript_accession", lambda *a, **kw: {"transcript_id": A, **result}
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
        intake_strategy, "_seed_default_splice_context_direction", lambda g, label: observed.append(label)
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
    monkeypatch.setattr(pipeline_runtime, "provider_credentials_available", lambda: False)
    monkeypatch.setattr(
        pipeline_stage,
        "_prepare_execution_stage",
        lambda **kw: {"status": "ok", "state": state, "run_dir": str(tmp_path)},
    )
    monkeypatch.setattr(pipeline_tiling, "_load_goal_context_from_run_dir", lambda _: context)
    monkeypatch.setattr(pipeline_checkpoints, "_save_goal_payload", lambda *a: None)
    monkeypatch.setattr(
        pipeline_checkpoints,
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
        pipeline_runtime,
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
