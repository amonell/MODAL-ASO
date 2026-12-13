"""A reference ordinal names a feature, not a request-wide transcript or outcome."""
from copy import deepcopy

import pytest

import run_goal_intake as intake
from aso_agents import pipeline_tools as pipeline
from aso_agents.reference_exon_identity import verified_reference_exon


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
    monkeypatch.setattr(intake, "_pick_canonical_transcript_id",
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
