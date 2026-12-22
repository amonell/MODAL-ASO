"""A reference ordinal names a feature, not a request-wide transcript or outcome."""
from copy import deepcopy

import pytest

import run_goal_intake as intake
from aso_agents import pipeline_tools as pipeline
from aso_agents.reference_exon_identity import verified_reference_exon

from aso_agents.intake import catalog as intake_catalog


def records(strand="+"):
    def transcript(stable, version, spans):
        return {
            "transcript_id": stable,
            "metadata": {"id": stable, "versioned_id": f"{stable}.{version}", "version": version},
            "chrom": "6", "strand": strand,
            "exons_tx": [
                {"index": i, "start": a, "end": b, "seq_region_name": "6"}
                for i, (a, b) in enumerate(spans, 1)
            ],
        }
    spans = [(30, 50), (90, 120), (180, 221)]
    if strand == "-":
        spans.reverse()
    extra = [(1, 7)] if strand == "+" else [(240, 255)]
    catalog = {
        "other": transcript("REF", 1, extra + spans),
        "named": transcript("REF", 2, spans),
        "without": transcript("SECOND", 5, spans[::2]),
    }
    anchor = dict(target_type="exon", objective_type="identity_anchor",
                  chrom="chr6", strand=strand, start=90, end=120,
                  reference_transcript_id="REF.2", exon_index=2)
    goal = dict(intent="splice_modulation", evaluation_targets=[anchor],
                splice_isoform_objectives=[
                    {"objective_scope": "specific_transcript", "isoform_label": "named",
                     "transcript_id": "REF.2", "desired_abundance": "decrease"},
                    {"objective_scope": "specific_transcript", "isoform_label": "without",
                     "transcript_id": "SECOND.5", "desired_abundance": "increase"},
                ])
    return goal, catalog


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("source", ["intake", "overlay"])
def test_ordinal_stays_with_named_reference_without_lock_or_rewrite(strand, source, monkeypatch):
    goal, catalog = records(strand)
    if source == "overlay":
        goal = pipeline._overlay_request_context_on_goal(
            goal, {"evaluation_targets": goal["evaluation_targets"]}, ""
        )
    before = deepcopy(goal["evaluation_targets"])
    monkeypatch.setattr(intake_catalog, "_pick_canonical_transcript_id",
                        lambda **kwargs: pytest.fail("Do not guess a temporary reference"))
    goal["gene_symbol"] = "EXAMPLE"
    intake._ensure_explicit_splice_target_context(goal, {})
    assert not goal.get("isoform_transcripts") and not goal.get("transcript_lock")
    goal["isoform_transcripts"] = deepcopy(catalog)
    for _ in range(2):
        intake._ensure_explicit_splice_target_context(goal, {})
        target, = goal["explicit_splice_targets"]
        assert target["isoform_label"] == target["base_isoform_label"] == "named"
        assert target["exon_label"] == target["reference_exon_index"] == 2
        assert target["synthetic_exon_created"] is False
        assert not target.get("desired_delta") and not goal.get("transcript_lock")
        assert not intake._apply_explicit_exon_overrides(goal, goal["isoform_transcripts"])
        assert goal["isoform_transcripts"] == catalog
        assert goal["evaluation_targets"] == before
    normalized, = intake._normalize_explicit_splice_targets(goal, catalog)
    assert normalized["reference_exon_index"] == normalized["exon_label"] == 2
    plan = intake._explicit_splice_plan_from_targets([normalized], catalog)
    assert len(plan) == 2
    assert all(site["exon_indices"] == {"other": 3, "named": 2} for site in plan)
    assert all(set(site["delta_per_isoform"].values()) == {"context"} for site in plan)


@pytest.mark.parametrize("defect", [
    "other_version", "version_conflict", "id_conflict", "duplicate", "missing",
    "modified", "ordinal", "interval", "chrom", "strand", "alias", "synthetic",
    "exon_chrom", "metadata_strand", "repeated_span", "repeated_ordinal",
])
def test_no_fallback_to_unrelated_ordinal_or_altered_model(defect):
    goal, catalog = records()
    target, = intake._evaluation_targets_to_explicit_splice_targets(goal)
    entry = catalog["named"]
    if defect == "other_version":
        catalog = {"other": catalog["other"]}
    elif defect == "version_conflict":
        entry["metadata"]["version"] = 1
    elif defect == "id_conflict":
        entry["transcript_id"] = "ANOTHER"
    elif defect == "duplicate":
        catalog["again"] = deepcopy(entry)
    elif defect == "missing":
        catalog = {}
    elif defect == "modified":
        entry["metadata"]["explicit_target_modified"] = True
    elif defect == "ordinal":
        target["reference_exon_index"] = 3
    elif defect == "interval":
        target["start"] += 1
    elif defect == "chrom":
        target["chrom"] = "chr8"
    elif defect == "strand":
        target["strand"] = "-"
    elif defect == "alias":
        target["isoform_label"] = "other"
    elif defect == "synthetic":
        target["synthetic_exon_created"] = True
    elif defect == "exon_chrom":
        entry["exons_tx"][1]["seq_region_name"] = "7"
    elif defect == "metadata_strand":
        entry["metadata"]["strand"] = "-"
    elif defect == "repeated_span":
        entry["exons_tx"].append({**entry["exons_tx"][1], "index": 4})
    elif defect == "repeated_ordinal":
        entry["exons_tx"][2]["index"] = 2
    assert verified_reference_exon(target, catalog) is None
    goal.update(isoform_transcripts=deepcopy(catalog), explicit_splice_targets=[target])
    intake._ensure_explicit_splice_target_context(goal, {})
    normalized, = intake._normalize_explicit_splice_targets(goal, catalog)
    assert normalized["isoform_label"] is None and normalized["exon_label"] is None
    assert not intake._apply_explicit_exon_overrides(goal, catalog)
    # Materialization drops a stale generated model before checking the
    # remaining annotations. None of those may be edited or replaced.
    assert goal["isoform_transcripts"] == {
        k: v for k, v in catalog.items() if not v["metadata"].get("explicit_target_modified")
    }


@pytest.mark.parametrize("extra", [
    {"transcript_id": "OTHER.5"}, {"isoform_label": "other"},
    {"exon_numbering_reference_transcript_id": "NUMBER.4"}, {"exon_label": 3},
    {"objective_type": "monitoring_safeguard"}, {"target_type": "window"},
    {"exon_index": True}, {"exon_index": 0}, {"exon_index": None},
])
def test_distinct_roles_and_numbering_conventions_stay_separate(extra):
    goal, _ = records()
    goal["evaluation_targets"][0].update(extra)
    for item in intake._evaluation_targets_to_explicit_splice_targets(goal):
        assert "reference_exon_index" not in item


def typed_site(strand="+", kind="acceptor"):
    goal, catalog = records(strand)
    catalog.pop("other")
    goal["isoform_transcripts"] = catalog
    intake._ensure_explicit_splice_target_context(goal, {})
    normalized = intake._normalize_explicit_splice_targets(goal, catalog)
    goal["splice_site_plan"] = intake._explicit_splice_plan_from_targets(normalized, catalog)
    program = dict(program_id="typed", modality="steric", intent="splice_modulation",
                   transcript_id="REF.2", site_kind=kind, target_type=f"splice_{kind}",
                   exon_index=2, desired_delta="decrease")
    return goal, program


def scoped(goal, program):
    entries, _ = pipeline._collect_exploratory_splice_site_entries(goal)
    return pipeline._scope_exploratory_sites_to_program(
        structured_goal=goal, base_program=program, site_entries=entries,
    )


@pytest.mark.parametrize("strand,kind,position", [
    ("+", "acceptor", 90), ("+", "donor", 120), ("-", "acceptor", 120), ("-", "donor", 90),
])
def test_context_identifies_a_boundary_only_for_an_independently_typed_program(strand, kind, position):
    goal, program = typed_site(strand, kind)
    original = deepcopy((goal, program))
    site, = scoped(goal, program)
    assert site["position"] == position and site["site"] == kind
    assert site["delta_direction"] == "context" and site["delta_per_isoform"] == {"named": "context"}
    binding = site["reference_exon_binding"]
    assert binding["reference_transcript_id"] == "REF.2" and binding["exon_index"] == 2
    assert binding["reference_role"] == "identity_anchor"
    assert binding["direction_source"] == "design_program" and binding["desired_delta"] == "decrease"
    derived, meta = pipeline._derive_exploratory_steric_programs(
        structured_goal=goal, base_program=program,
    )
    assert derived[0]["reference_exon_binding"] == meta["reference_exon_binding"] == binding
    assert derived[0]["anchor_sites"] == [f"{kind}@{position}"]
    assert (goal, program) == original


@pytest.mark.parametrize("defect", [
    "anchor", "direction", "outcome", "outcome_alias", "monitor", "program_alias",
    "shared", "protected", "wrong_boundary", "wrong_version", "no_version",
    "duplicate_site", "duplicated_target", "reversed", "conflicting_outcomes",
    "program_index", "program_position", "program_chrom", "program_strand",
    "site_type", "no_kind", "unverified", "supplemental", "artificial",
    "contradictory", "duplicate_anchor", "not_ordinal", "coding_label", "stale_catalog", "bad_absence",
])
def test_location_alone_cannot_supply_missing_or_conflicting_intent(defect):
    goal, program = typed_site()
    anchor, = goal["evaluation_targets"]
    record, = goal["explicit_splice_targets"]
    site = next(row for row in goal["splice_site_plan"] if row["site"] == "acceptor")
    objectives = goal["splice_isoform_objectives"]
    if defect == "anchor":
        goal["evaluation_targets"] = []
    elif defect == "direction":
        program.pop("desired_delta")
    elif defect == "outcome":
        objectives.clear()
    elif defect == "outcome_alias":
        objectives[0]["transcript_id"] = "REF.1"
    elif defect == "monitor":
        anchor["objective_type"] = "monitoring_safeguard"
    elif defect == "program_alias":
        program["isoform_label"] = "unrelated"
    elif defect == "shared":
        site["present_in"].append("without")
    elif defect == "protected":
        goal["preservation_targets"] = [
            dict(action="preserve", preservation_target_type="transcript", transcript_id="REF.2")
        ]
    elif defect == "wrong_boundary":
        site["position"] += 1
    elif defect == "wrong_version":
        program["transcript_id"] = "REF.1"
    elif defect == "no_version":
        program["transcript_id"] = "REF"
    elif defect == "duplicate_site":
        goal["splice_site_plan"].append(deepcopy(site))
    elif defect == "duplicated_target":
        goal["explicit_splice_targets"].append(deepcopy(record))
    elif defect == "reversed":
        program["desired_delta"] = "increase"
    elif defect == "conflicting_outcomes":
        objectives.append({**objectives[0], "desired_abundance": "increase"})
    elif defect == "program_index":
        program["exon_index"] = 3
    elif defect == "program_position":
        program["position"] = 93
    elif defect == "program_chrom":
        program["chrom"] = "chr8"
    elif defect == "program_strand":
        program["strand"] = "-"
    elif defect == "site_type":
        program["target_type"] = "splice_donor"
    elif defect == "no_kind":
        program.pop("site_kind")
    elif defect == "unverified":
        site.pop("anatomical_presence_status")
    elif defect == "supplemental":
        site["explicit_target_role"] = "supplemental"
    elif defect == "artificial":
        record["synthetic_exon_created"] = True
    elif defect == "contradictory":
        site["delta_per_isoform"]["named"] = "increase"
    elif defect == "duplicate_anchor":
        goal["evaluation_targets"].append(deepcopy(anchor))
    elif defect == "not_ordinal":
        anchor["exon_index"] = "2"
    elif defect == "coding_label":
        program["exon_label"] = 3
    elif defect == "stale_catalog":
        goal["isoform_transcripts"]["without"]["exons_tx"][1]["start"] = 90
    elif defect == "bad_absence":
        site["absent_in"] = [{"label": "without"}]
    assert scoped(goal, program) == []
