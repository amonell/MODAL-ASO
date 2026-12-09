import csv
import json
from pathlib import Path

import pytest

from aso_agents import oligoai, pipeline_tools as pipeline, target_accessibility
from aso_agents.conserved_gapmer_activity import triage_key
from aso_agents.response_artifacts import write_json
from aso_agents.tiling_agent import _resolve_num_mismatches
from test_oligoai import predictor, reference, row


TRANSCRIPTS = {"human": "ENST00000000001.4", "mouse": "ENSMUST00000000001.7"}


def goal():
    return {
        "intent": "knockdown",
        "species": "human",
        "gene_symbol": "Fixture",
        "candidate_limit": 12,
        "cross_species_requirement": {
            "mode": "joint_exact_match",
            "required": True,
            "species": list(TRANSCRIPTS),
        },
        "species_targets": [
            {"species": s, "transcript_id": tx, "gene_symbol": "Fixture"} for s, tx in TRANSCRIPTS.items()
        ],
        "design_programs": [{"program_id": "kd", "modality": "gapmer"}],
    }


def screen(one=0):
    return {
        "off_target_search_status": "complete",
        "off_target_count_status": "complete_within_declared_scope",
        "off_target_exact_count_unit": "genes",
        "Off_target_mismatch_budget": 2,
        "Off_target_exact_count": 0,
        "Off_target_1mm_count": one,
        "Off_target_2mm_count": 0,
    }


def library():
    rows = []
    for i in range(91):
        suffix = "".join("ACGT"[(i // 4**j) % 4] for j in range(4))
        c = row("ACGTCAGACTTAGCAC" + suffix)
        c.update(
            program_id="kd",
            job_id="job",
            selection_rank=i + 1,
            chrom="chrFixture",
            strand="+",
            start=100 + 150 * i,
            end=119 + 150 * i,
            cross_species_required=True,
            cross_species_pass=True,
            cross_species_method="target_cdna_exact_sequence_search",
            cross_species_matches={s: [tid] for s, tid in TRANSCRIPTS.items()},
            off_target_by_species={"human": screen(), "mouse": screen(one=int(i == 90))},
            off_target_search_provenance_by_species={s: {"assembly": s} for s in TRANSCRIPTS},
            **screen(),
        )
        rows.append(c)
    return rows


@pytest.mark.parametrize("limited", [False, True], ids=["full-native-library", "saved-panel-and-companion"])
def test_native_export_scores_every_sequence_in_both_species_before_limiting(tmp_path, monkeypatch, limited):
    rows = library()
    source = pipeline._write_run_path(tmp_path, "gapmer_tiling", "gapmer_scored_uniqueness.json")
    write_json(
        pipeline._write_run_path(tmp_path, "goal_intake.json"), {"final_payload": {"structured_goal": goal()}}
    )
    if limited:
        decision = {
            "status": "complete",
            "method": "top_ranked_after_required_evidence_and_constraints",
            "candidate_limit": 12,
            "eligible_count": 91,
            "selected_count": 12,
            "unselected_count": 79,
            "output_path": "/moved/run/" + source.name,
        }
        write_json(source, {"candidate_selection": decision, "rows": rows[:12]})
        write_json(
            pipeline._gapmer_unselected_path(source), {"candidate_selection": decision, "rows": rows[12:]}
        )
    else:
        write_json(source, {"rows": rows})
    runtime = pipeline._goal_runtime_module()
    monkeypatch.setattr(runtime, "_resolve_patient_reference_fasta", lambda g: None)
    monkeypatch.setattr(
        runtime,
        "_resolve_cross_species_gene_targets",
        lambda g, spp: {
            s: {"status": "resolved", "gene_symbol": "Fixture", "gene_id": "gene-" + s} for s in spp
        },
    )
    references_built = []

    def resolve(symbol, sp, *, gene_id, transcript_ids, transcript_records, canonical_only):
        assert transcript_ids == [TRANSCRIPTS[sp]] and gene_id == "gene-" + sp
        references_built.append(sp)
        flank = ("A" if sp == "human" else "T") * 50
        transcript_records[transcript_ids[0]] = {"reference_binding": {"species": sp, "assembly": sp}}
        return {transcript_ids[0]: "".join(flank + r["sequence"] + flank for r in rows)}, None

    monkeypatch.setattr(runtime, "_resolve_cross_species_cdna_sequences", resolve)
    monkeypatch.setattr(
        oligoai, "target_references", lambda *args: pytest.fail("used the primary-only reference path")
    )
    folded = []

    def fold(sequence, length, directory):
        folded.append(sequence)
        return {(i * 120 + 70, 20): 0.25 for i in range(91)}, {"method": "RNAplfold", "version": "fixture"}

    monkeypatch.setattr(target_accessibility, "unpaired_probabilities", fold)
    indices = {r["synthesized_antisense_sequence"]: i for i, r in enumerate(rows)}

    def model(inputs, directory):
        assert len(inputs) == 182
        result = predictor(inputs, directory)
        for prediction, item in zip(result["predictions"], inputs):
            i = indices[item["antisense_5to3"]]
            val = {0: (99, 5), 89: (85, 80), 90: (100, 95)}.get(i, (40, 40))
            prediction["predicted_inhibition_percent"] = val[int(item["rna_context"][0] == "U")]
        return result

    monkeypatch.setattr(oligoai, "released_model_predict", model)
    artifacts = pipeline._emit_v2_generated_design_artifacts(str(tmp_path))
    panel = json.loads(Path(artifacts["generated_aso_set_json"]).read_text())
    evidence = panel["oligoai_evaluation"]
    assert (
        evidence["status"] == "complete" and evidence["candidate_count"] == evidence["predicted_count"] == 91
    )
    assert (
        len(panel["rows"]) == 12
        and panel["rows"][0]["synthesized_antisense_sequence"] == rows[89]["synthesized_antisense_sequence"]
    )
    assert {r["synthesized_antisense_sequence"] for r in panel["rows"]}.isdisjoint(
        {rows[k]["synthesized_antisense_sequence"] for k in (0, 90)}
    )
    assert sorted(references_built) == ["human", "mouse"] and len(folded) == 2
    assert all(
        len(c["contexts"]) == 2 and c["minimum_target_unpaired_probability"] == 0.25
        for c in evidence["candidates"]
    )
    with open(artifacts["oligoai_activity_ranking_csv"]) as f:
        ranked = list(csv.DictReader(f))
    assert len(ranked) == 91 and [r["antisense_5to3"] for r in ranked[:2]] == [
        rows[k]["synthesized_antisense_sequence"] for k in (90, 89)
    ]
    assert ranked[-1]["minimum_predicted_inhibition_percent"] == "5"
    assert len(list(csv.DictReader(Path(evidence["artifact_csv"]).read_text().splitlines()))) == 182
    assert "conserved_gapmer_activity.csv" in oligoai.html_section(evidence)
    assert evidence["modal_aso"]["version"]


@pytest.mark.parametrize("saved_method", [True, False], ids=["native", "explicit-mature-program"])
def test_missing_or_wrong_version_cannot_complete_a_two_species_prediction(tmp_path, saved_method):
    candidate = library()[0]
    seq = candidate["synthesized_antisense_sequence"]
    request = goal()
    if not saved_method:
        del candidate["cross_species_method"]
        request["design_programs"][0]["coordinate_space"] = "cdna"
    h = {**reference(seq), "species": "human", "transcript_id": TRANSCRIPTS["human"], "kind": "mature_rna"}
    m = {**h, "species": "mouse", "transcript_id": TRANSCRIPTS["mouse"].replace(".7", ".8")}
    e = oligoai.evaluate_candidates(
        [candidate],
        {**request, "target_accessibility": False},
        tmp_path,
        references=[h, m, {**h, "kind": "pre_mrna"}],
        predictor=predictor,
    )
    assert e["status"] == "incomplete" and e["predicted_count"] == 0
    c = e["candidates"][0]
    assert c["contexts"][0]["predicted_inhibition_percent"] == 73.125
    assert c["missing_mature_references"] == {"mouse": [TRANSCRIPTS["mouse"]]} and "activity_rank" not in c
    with open(e["activity_ranking_csv"]) as f:
        assert next(csv.DictReader(f))["activity_rank"] == ""


@pytest.mark.parametrize("fault", ["missing", "different_receipt", "duplicates"])
def test_partial_legacy_library_reports_coverage(tmp_path, fault):
    saved = tmp_path / "gapmer_scored_uniqueness.json"
    rows = library()[:2]
    receipt = {
        "method": "ranked",
        "candidate_limit": 1,
        "eligible_count": 2,
        "selected_count": 1,
        "unselected_count": 1,
        "output_path": str(saved),
    }
    write_json(saved, {"rows": [rows[0]], "candidate_selection": receipt})
    if fault != "missing":
        write_json(
            pipeline._gapmer_unselected_path(saved),
            {
                "rows": [rows[int(fault == "different_receipt")]],
                "candidate_selection": {
                    **receipt,
                    "method": "other" if fault == "different_receipt" else "ranked",
                },
            },
        )
    available = pipeline._saved_gapmer_assessment_rows(saved)
    assert len(available) == 1
    c = pipeline._normalized_generated_candidate_row({**available[0], "_source_path": str(saved)})
    e = oligoai.evaluate_candidates(
        [c], {}, tmp_path, references=[reference(c["synthesized_antisense_sequence"])], predictor=predictor
    )
    assert e["status"] == "incomplete" and e["candidate_scope"] == "available_rows_of_previously_limited_pool"
    assert "1 of 2 eligible" in oligoai.markdown_section(e)


def test_exact_target_conservation_does_not_narrow_an_off_target_search():
    g = {**goal(), "constraints": {"match_policy": {"scope": "on_target", "max_mismatches": 0}}}
    assert _resolve_num_mismatches(g) == 2
    assert _resolve_num_mismatches({**g, "num_mismatches": 0}) == 0
    assert (
        _resolve_num_mismatches(
            {
                "constraints": {"match_policy": {"max_mismatches": 0}},
                "evaluation_targets": {"off_target": {"max_mismatches": 1}},
            }
        )
        == 1
    )


def test_accessibility_and_gc_break_ties_within_an_activity_band():
    base = {
        "minimum_predicted_inhibition_percent": 72.0,
        "minimum_target_unpaired_probability": 0.4,
        "gc_percent": 50,
        "other_gene_counts_by_species": {"human": [0, 0], "mouse": [0, 0]},
    }
    less_accessible = {
        **base,
        "minimum_predicted_inhibition_percent": 74.9,
        "minimum_target_unpaired_probability": 0.3,
    }
    higher_gc = {**base, "minimum_predicted_inhibition_percent": 74.9, "gc_percent": 65}
    stronger_band = {**less_accessible, "minimum_predicted_inhibition_percent": 75}
    assert sorted([less_accessible, higher_gc, base, stronger_band], key=triage_key) == [
        stronger_band,
        base,
        higher_gc,
        less_accessible,
    ]
