"""A product name should be interpreted alongside what the user wants to preserve."""
from copy import deepcopy
from importlib import import_module
import json
from types import SimpleNamespace

import pytest

import run_goal_intake as intake
from aso_agents import preservation_context as scope

from aso_agents.intake import services as intake_services
from aso_agents.intake import transcript_choice as intake_transcript_choice

chooser = import_module("aso_agents.transcript_chooser_agent")


def named(label, direction="decrease"):
    return {
        "isoform_label": label,
        "desired_abundance": direction,
        "objective_scope": "specific_isoform",
    }


def protected(label):
    return {"action": "preserve", "preservation_target_type": "isoform", "isoform_label": label}


def target():
    return {
        "gene_symbol": "GENE",
        "species": "human",
        "intent": "splice_modulation",
        "splice_isoform_objectives": [named("affected form")],
        "preservation_targets": [
            protected("usual form"),
            {**protected("other"), "gene_symbol": "OTHER"},
        ],
    }


REF = "ENST00000000111"
OTHER = "ENST00000000222"
CATALOG = [{"id": REF, "is_canonical": True}, {"id": OTHER}]


def test_product_mapper_receives_both_roles_and_prior_proposal_without_filtering_catalog(monkeypatch):
    goal = target()
    received = {}

    class SecondChoice(BaseException):
        pass

    def map_form(gene, label, references, objective, species):
        assert references == CATALOG
        received[label] = deepcopy(objective)
        if len(received) == 2:
            raise SecondChoice
        return {
            "transcript_id": REF,
            "method": "uncited_model_proposal",
            "requires_confirmation": True,
            "rationale": "Reference proposed for confirmation.",
            "confidence": "medium",
        }

    monkeypatch.setattr(intake_services, "list_transcripts", lambda **kw: {"transcripts": deepcopy(CATALOG)})
    monkeypatch.setattr(intake_services, "auto_match_isoform_transcript", map_form)
    with pytest.raises(SecondChoice):
        intake._resolve_isoform_transcripts(
            goal, {}, allow_interactive=False, user_request="Compare the forms."
        )
    change = {"isoform_label": "affected form", "action": "decrease"}
    keep = {"isoform_label": "usual form", "action": "preserve"}
    assert received["affected form"]["product_goals"] == [change, keep]
    assert received["usual form"]["product_goals"] == [{**change, "proposed_transcript": REF}, keep]
    assert goal["splice_isoform_objectives"] == target()["splice_isoform_objectives"]
    assert goal["preservation_targets"] == target()["preservation_targets"]


@pytest.mark.parametrize(
    "products",
    [
        [],
        [named("A")],
        [named("A"), named("B")],
        [named("A"), {"isoform_label": "B", "role": "beneficial"}],
        [named("A"), named("A", "increase")],
        [named("A"), {**named("B", "increase"), "objective_scope": "aggregate_class"}],
        [named("A"), None, {"isoform_label": [], "desired_abundance": "increase"}],
    ],
)
def test_a_single_or_ambiguous_role_cannot_invent_a_contrast(products):
    assert not scope.product_goals(products, "A", {}, [])


def test_context_omits_notes_and_uses_current_assignment_before_proposal():
    goals = [
        {**named("B", "increase"), "notes": "unrelated", "other": "private"},
        named("A"),
        named("A"),
        {
            "objective_scope": "specific_isoform",
            "isoform_label": "C",
            "resolution_purpose": "preservation_reference",
            "role": "beneficial",
        },
    ]
    selected = {"C": {"transcript_id": OTHER, "versioned_id": OTHER + ".7", "description": "private"}}
    pending = [{"isoform_label": "C", "suggested_transcript_id": REF, "rationale": "private"}]
    expected = [
        {"isoform_label": "A", "action": "decrease"},
        {"isoform_label": "B", "action": "increase"},
        {"isoform_label": "C", "action": "preserve", "assigned_transcript": OTHER + ".7"},
    ]
    for ordering in (goals, goals[::-1]):
        assert scope.product_goals(ordering, "A", selected, pending) == expected
        assert not scope.product_goals(ordering, "unrelated", selected, pending)


def test_shared_reference_asks_for_confirmation_even_when_second_mapper_is_confident(monkeypatch):
    goal = target()

    def propose(gene, label, references, objective, species):
        return dict(
            transcript_id=REF,
            method="auto",
            confidence="high",
            requires_confirmation=label == "affected form",
            rationale="Original rationale.",
        )

    monkeypatch.setattr(intake_services, "list_transcripts", lambda **kw: {"transcripts": deepcopy(CATALOG)})
    monkeypatch.setattr(intake_services, "auto_match_isoform_transcript", propose)
    monkeypatch.setattr(
        intake_transcript_choice, "get_transcript_structure", lambda *a, **kw: pytest.fail("Unexpected fetch")
    )
    result = intake._resolve_isoform_transcripts(
        goal, {}, allow_interactive=False, user_request="Compare the forms."
    )
    first, second = result["pending_isoform_transcript_confirmations"]
    assert first["rationale"] == "Original rationale."
    assert second["suggested_transcript_id"] == first["suggested_transcript_id"] == REF
    assert second["confidence"] == "unverified"
    assert "affected form" in second["rationale"]
    assert "cannot distinguish" in second["rationale"]
    assert second["rationale"].endswith("Original rationale.")
    assert not goal.get("isoform_resolution_locked")


@pytest.mark.parametrize(
    "identifier, shared", [(REF, True), (REF + ".4", True), (OTHER, False), ("", False)]
)
def test_same_accession_is_a_caution_only_across_different_roles(identifier, shared):
    goals = [named("A"), named("B", "increase"), named("C")]
    contrast = scope.product_goals(
        goals, "A", {"B": {"versioned_id": REF + ".7"}, "C": {"transcript_id": OTHER}}, []
    )
    assert scope.shared_accession_labels(contrast, "A", identifier) == (["B"] if shared else [])
    assert not scope.shared_accession_labels(contrast, "D", identifier)
    assert not scope.shared_accession_labels([], "A", identifier)


@pytest.mark.parametrize("field", ["product_goals", "product_comparison"])
def test_opposite_objectives_are_not_deterministic_keywords_or_extra_search_data(field):
    candidates = [{"id": REF, "protein_length_aa": 800}, {"id": OTHER, "protein_length_aa": 40}]
    obj = named("uncharacterized")
    contrast = {**obj, field: [{"isoform_label": "shorter", "action": "preserve"}]}
    standard = chooser._fallback_transcript_match(candidates, "uncharacterized", obj)
    assert chooser._fallback_transcript_match(candidates, "uncharacterized", contrast) == standard
    original = chooser._build_candidate_constrained_transcript_query(
        "GENE", "uncharacterized", candidates, objective=obj
    )
    actual = chooser._build_candidate_constrained_transcript_query(
        "GENE", "uncharacterized", candidates, objective=contrast
    )
    assert actual == original


def test_both_products_reach_mapper_without_passing_other_labels_to_search(monkeypatch):
    goal = target()
    obj = {
        **goal["splice_isoform_objectives"][0],
        "product_goals": [
            {"isoform_label": "affected form", "action": "decrease"},
            {"isoform_label": "usual form", "action": "preserve"},
        ],
    }
    monkeypatch.setattr(chooser, "provider_credentials_available", lambda: False)
    seen = []

    def run(agent, *, input, **kw):
        seen.append((agent.instructions, json.loads(input)))
        return SimpleNamespace(
            final_output=json.dumps(
                {
                    "transcript_id": REF,
                    "confidence": "medium",
                    "requires_confirmation": True,
                    "rationale": "Provisional label.",
                }
            )
        )

    monkeypatch.setattr(chooser.Runner, "_run_sync", run)
    chooser.auto_match_isoform_transcript("GENE", "affected form", CATALOG, objective=obj)
    ((instructions, packet),) = seen
    assert packet["objective"] == obj and "product_goals" in instructions
    assert {t["id"] for t in packet["transcripts"]} == {OTHER, REF}
