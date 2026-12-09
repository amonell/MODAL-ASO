"""Exercise physical length jobs, the native panel selector, and saved reports."""
import csv
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_goal_intake as runtime
from aso_agents import pipeline_tools as pipeline, shortlist_review
from aso_agents.candidate_assessment import assess_candidates, write_assessment_artifacts
from aso_agents.candidate_presentation import length_description, physical_length
from aso_agents.chemical_identity import attest_candidate_rows
from aso_agents.length_references import POLICY, REFERENCES, exact_cdna, genomic_reference_matches, resolved_reference
from aso_agents.length_selection import prepare_length_jobs
from aso_chemistry import encode_idt_oligo
from test_shortlist_review import model, selector


REFERENCE = next(ref for ref in REFERENCES if ref.gene == "APOC3")
GENOMIC = "".join(Path(__file__).with_name("fixtures").joinpath("length_reference_apoc3.fa").read_text().splitlines()[1:])
EXONS = [(116829907, 116829940), (116830570, 116830637), (116830773, 116830896), (116832764, 116833072)]
CDNA = "".join(GENOMIC[start - 1 - REFERENCE.start:end - REFERENCE.start] for start, end in EXONS)
FLAGS = {"length_selection": POLICY}


def native_job(tmp_path, modality="gapmer"):
    tx = REFERENCE.transcript
    goal = {"species": "human", "gene_symbol": REFERENCE.gene, "candidate_limit": 1,
            "isoform_transcripts": {"template": {"transcript_id": tx, "chrom": "chr11", "strand": "+",
                "exons_tx": [{"start": start, "end": end, "index": idx} for idx, (start, end) in enumerate(EXONS, 1)],
                "metadata": {"id": tx, "assembly_name": "GRCh38", "species": "homo_sapiens"}}},
            "design_programs": [{"program_id": "p", "label": "Requested site", "modality": modality,
                "intent": "knockdown" if modality == "gapmer" else "binding", "isoform_label": "template",
                "candidate_limit": 1}]}
    rows = [[tx, 0, 55, "site", 0, "+"]] if modality == "gapmer" else [
        ["chr11", REFERENCE.start, REFERENCE.start + 55, "site", 0, "+"]]
    final = {}
    jobs = pipeline._ensure_design_jobs_metadata(run_dir=str(tmp_path), structured_goal=goal,
        final_payload=final, modality=modality, rows=rows,
        jobs_override=[{"job_id": "p", "program_id": "p", "label": "Requested site", "region_rows": rows}])
    baseline = pipeline._chemistry_payload_from_label("5-10-5" if modality == "gapmer" else "steric-hindrance",
                                                     source="fallback")
    pipeline._assign_job_chemistry(jobs[0], baseline)
    goal["chemistry_profiles"] = {"goal_chemistry_input": None, "by_program": {"p": baseline}}
    return goal, final


@pytest.fixture
def reference_reader(monkeypatch):
    # Match the physical genomic slice requested by the production reader. Source
    # bytes are the complete public locus, so the production SHA check runs in CI.
    class Region:
        def __getitem__(self, interval):
            assert interval == slice(REFERENCE.start, REFERENCE.end)
            return GENOMIC

    class Genome(dict):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    import pyfaidx
    monkeypatch.setattr(pyfaidx, "Fasta", lambda *_a, **_kw: Genome(chr11=Region()))
    return SimpleNamespace(_build_isoform_cdna_sequences=lambda entries, species: {key: CDNA for key in entries})


@pytest.mark.parametrize("modality", ["steric", "gapmer"])
def test_native_groups_keep_parent_scope_on_retry(tmp_path, reference_reader, modality, monkeypatch):
    goal, final = native_job(tmp_path, modality)
    key = modality + "_design_jobs"
    for _ in range(2):
        if modality == "steric":
            monkeypatch.setattr(pipeline, "_goal_runtime_module", lambda: reference_reader)
            output = pipeline._emit_steric_group_tiling_configs(run_dir=str(tmp_path),
                structured_goal=goal, final_payload=final, bed_rows=final[key][0]["region_rows"], length_flags=FLAGS)
            assert not output.get("error")
            configs = output["configs"]
            assert {item["chemistry_length"] for item in configs} == {18, 20, 22}
            for item in configs:
                assert f"TILE_LEN: {item['chemistry_length']}" in Path(item["config"]["config_path"]).read_text()
        else:
            prepare_length_jobs(goal, final, modality, FLAGS, reference_reader, primary="template")
        assert [j["chemistry_length"] for j in final[key]] == [20, 18, 22]
        assert len({j["output_dir"] for j in final[key]}) == 3
        assert {j["program_id"] for j in final[key]} == {"p"}
        assert all(j["region_rows"] == final[key][0]["region_rows"] for j in final[key])
    lengths = [j["chemistry_length"] for j in final[key]]
    assert goal["design_programs"][0]["candidate_limit"] == 1
    assert lengths == [20, 18, 22]


@pytest.mark.parametrize("constraint", [
    {"length": 17}, {"constraints": {"oligo_length_nt": 20}}, {"parameter_constraints": {"tile_len": 18}},
    {"length_range": [16, 22]}, {"chemistry": "5-10-5"}, {"chemistry_policy": "leave_unspecified"},
])
def test_user_constraints_take_precedence(tmp_path, reference_reader, constraint):
    goal, final = native_job(tmp_path)
    goal["design_programs"][0].update(constraint)
    prepare_length_jobs(goal, final, "gapmer", FLAGS, reference_reader)
    assert len(final["gapmer_design_jobs"]) == 1
    assert final["gapmer_design_jobs"][0]["length_selection"]["source"] in {
        "requested_length", "configured_architecture", "chemistry_deferred"}


def test_reference_binding_and_legacy_run_policy(tmp_path, reference_reader):
    goal, final = native_job(tmp_path)
    entry = goal["isoform_transcripts"]["template"]
    assert exact_cdna(REFERENCE, CDNA)
    assert not exact_cdna(REFERENCE, CDNA[:-1])
    assert resolved_reference(goal, entry) == REFERENCE
    assert resolved_reference(goal, {**entry, "transcript_id": "ENST00000000000"}) is None
    assert resolved_reference(goal, {**entry, "versioned_id": REFERENCE.transcript + "0"}) is None
    assert resolved_reference({**goal, "patient_variant": {"status": "resolved"}}, entry) is None
    assert resolved_reference({**goal, "species": "mouse"}, entry) is None
    assert resolved_reference({**goal, "gene_symbol": "OTHER"}, entry) is None
    for flags in ({}, {**FLAGS, "skip_shortlist": True}):
        prepare_length_jobs(goal, final, "gapmer", flags, reference_reader)
        assert len(final["gapmer_design_jobs"]) == 1
        choice = final["gapmer_design_jobs"][0].get("length_selection")
        assert choice == ({"source": "chemistry_baseline"} if flags.get("skip_shortlist") else None)
    goal["design_programs"][0]["transcript_id"] = "ENST00000000000"
    prepare_length_jobs(goal, final, "gapmer", FLAGS, reference_reader)
    assert [j["chemistry_length"] for j in final["gapmer_design_jobs"]] == [20]
    del goal["design_programs"][0]["transcript_id"]
    prepare_length_jobs(goal, final, "gapmer", FLAGS, reference_reader)
    assert len(final["gapmer_design_jobs"]) == 3
    changed = SimpleNamespace(_build_isoform_cdna_sequences=lambda *_: {"template": CDNA[:-1]})
    prepare_length_jobs(goal, final, "gapmer", FLAGS, changed, primary="template")
    assert [j["chemistry_length"] for j in final["gapmer_design_jobs"]] == [20]
    assert {ref.gene for ref in REFERENCES} == {
        "ANGPTL3", "APOC3", "CIDEB", "HAO1", "HSD17B13", "LPA", "MAPT", "NPC1L1", "PCSK9", "TTR"}


def test_steric_requires_exact_native_interval_and_sequence(tmp_path, reference_reader, monkeypatch):
    goal, final = native_job(tmp_path, "steric")
    job = final["steric_design_jobs"][0]
    assert genomic_reference_matches(REFERENCE, job)
    for field, value in ((0, "chr12"), (1, REFERENCE.start - 1), (2, REFERENCE.end + 1), (5, "-")):
        other = deepcopy(job)
        other["region_rows"][0][field] = value
        assert not genomic_reference_matches(REFERENCE, other)
    mapt = next(ref for ref in REFERENCES if ref.gene == "MAPT")
    assert not genomic_reference_matches(mapt, job)
    monkeypatch.setitem(globals(), "GENOMIC", GENOMIC[:-1])
    assert not genomic_reference_matches(REFERENCE, job)


def physical_pool(tmp_path, reference_reader):
    goal, final = native_job(tmp_path)
    prepare_length_jobs(goal, final, "gapmer", FLAGS, reference_reader, primary="template")
    rows = []
    for j in final["gapmer_design_jobs"]:
        n = j["chemistry_length"]
        sequence = CDNA[10:10 + n].translate(str.maketrans("ACGT", "TGCA"))[::-1]
        rows.append({"synthesized_antisense_sequence": sequence, "IDT": encode_idt_oligo(sequence, j["chemistry_label"]),
                     "job_id": j["job_id"], "program_id": "p", "source_modality": "gapmer",
                     "chrom": REFERENCE.transcript, "start": 10, "end": 10 + n, "strand": "+",
                     "selection_rank": 1})
    rows = assess_candidates(attest_candidate_rows(rows, goal), goal)
    assert all(row["length_selection"]["comparison_status"] == "available" for row in rows)
    return goal, rows


@pytest.mark.parametrize("preferred", [(18,), (20,), (22,), (18, 22)], ids=["short", "baseline", "long", "mixed"])
def test_checked_reviewer_follows_binding_evidence_and_exports(tmp_path, reference_reader, monkeypatch, preferred):
    goal, rows = physical_pool(tmp_path, reference_reader)
    goal["candidate_limit"] = goal["design_programs"][0]["candidate_limit"] = len(preferred)
    goal["target_accessibility"] = True
    for row in rows:
        row["target_accessibility"] = {"status": "measured"}
        row["target_accessibility_min_probability"] = 0.8 if row["length_nt"] in preferred else 0.2
    explanations = 0
    def reviewer(kind, payload, schema):
        nonlocal explanations
        response, usage = model(kind, payload, schema)
        if kind == "rank":
            evidence = payload["evidence"]
            # Resolve the recorded measurements of the actual candidates presented to the model.
            assert "/contexts/0/target_accessibility_min_probability" in evidence["fields"]["target_accessibility_min_probability"]
            order = [row["id"] for row in sorted(evidence["rows"],
                     key=lambda row: row["values"]["target_accessibility_min_probability"], reverse=True)]
            response.update(ordered_ids=order, preferred_ids=order[:payload["promotion_limit"]], suggested_size=len(preferred))
        if kind == "explain":
            explanations += 1
            for item in response["recommendations"]:
                item["why_chosen"] = "This length covers the assessed site with higher recorded target accessibility."
                item["evidence_paths"] = ["/contexts/0/candidate_assessment/duplex_reference/tm_c"]
                if explanations > 1 or len(preferred) == 1:
                    item["evidence_paths"].append("/contexts/0/target_accessibility_min_probability")
                    handle = payload.get("same_start_length_phrases", {}).get(item["candidate_id"])
                    if handle:
                        item["why_chosen"] += " " + handle + "."
        return response, usage
    monkeypatch.setattr(shortlist_review, "_model_call", reviewer)
    picked, _, receipt = shortlist_review.recommend_panel(rows, goal, tmp_path, select_panel=selector(tmp_path),
                                                           allow_model_calls=True, review_strategy="exhaustive")
    assert receipt["status"] == "completed", receipt
    if len(preferred) > 1:
        assert explanations >= 2
    assert sorted(row["length_nt"] for row in picked) == sorted(preferred)
    artifacts = write_assessment_artifacts(rows, attest_candidate_rows(picked, goal), goal, tmp_path, review=receipt)
    records = json.loads(Path(artifacts["recommended_shortlist_json"]).read_text())["records"]
    assert [record["length_nt"] for record in records] == [row["length_nt"] for row in picked]
    csv_rows = list(csv.DictReader(Path(artifacts["recommended_shortlist_csv"]).read_text().splitlines()))
    assert [int(row["length_nt"]) for row in csv_rows] == [record["length_nt"] for record in records]
    markdown = Path(artifacts["recommended_shortlist_md"]).read_text()
    assert len(json.loads(Path(artifacts["candidate_assessments_json"]).read_text())["rows"]) == 3
    from aso_agents.report_explorer_data import project_run
    from aso_agents.report_recommendations import recommendations_html
    explorer = project_run(tmp_path, goal=goal)
    assert len(explorer["contexts"]) == 1
    assert {r["origin"]["job"] for r in explorer["records"]} == set(explorer["contexts"][0]["producer_jobs"])
    html = recommendations_html(explorer)
    for record in records:
        assert record["length_selection"]["lengths_nt"] == [18, 20, 22]
        assert record["length_selection"]["comparison_status"] == "available"
        assert "accessibility" in record["reason"] and record["recommendation_review"]["evidence"]
        assert any(c["path"].endswith("/target_accessibility_min_probability")
                   for c in record["recommendation_review"]["evidence"])
        assert f"{record['length_nt']} nt (binding-evidence review)" in markdown
        assert f"{record['length_nt']}-nt gapmer (binding-evidence review)" in html
        assert record["antisense_5to3"] in html and record["reason"] in html


def test_missing_evidence_skip_and_legacy_reports(tmp_path, reference_reader, monkeypatch):
    goal, rows = physical_pool(tmp_path, reference_reader)
    provisional, _, receipt = shortlist_review.recommend_panel(rows, goal, tmp_path, select_panel=selector(tmp_path))
    assert receipt["status"] == "pending" and [row["length_nt"] for row in provisional] == [20]
    provisional, _, receipt = shortlist_review.recommend_panel(rows, goal, tmp_path, select_panel=selector(tmp_path),
                                                               skip_shortlist=True)
    assert receipt["status"] == "skipped" and [row["length_nt"] for row in provisional] == [20]
    from aso_agents import candidate_assessment
    monkeypatch.setattr(candidate_assessment, "duplex_reference", lambda *_a, **_kw: {"status": "unavailable"})
    reassessed = assess_candidates(rows, goal)
    assert [row["length_nt"] for row in reassessed if row["candidate_assessment"]["selection_eligible"]] == [20]
    assert all(row["length_selection"]["comparison_status"] == "insufficient_binding_evidence" for row in reassessed)
    assert [r["length_selection"] for r in attest_candidate_rows(reassessed, goal)] == [
        r["length_selection"] for r in reassessed]
    stale = deepcopy(rows[0])
    stale["length_selection"]["reference"] = "older_reference"
    assert "comparison_status" not in attest_candidate_rows([stale], goal)[0]["length_selection"]
    assert length_description({"antisense_5to3": CDNA[:19], "start": 10, "end": 200}) == "19 nt"
    assert physical_length({"start": 10, "end": 28, "IDT": "vendor notation"}) is None


@pytest.mark.parametrize("compare", [False, True])
def test_report_distinguishes_starting_chemistry_from_panel(compare, tmp_path, reference_reader):
    from aso_agents.html_report import _build_decision_timeline
    goal, final = native_job(tmp_path)
    pipeline._ensure_program_chemistry_profiles(structured_goal=goal, final_payload=final, modality="gapmer")
    if not compare:
        goal["design_programs"][0]["length"] = 20
    prepare_length_jobs(goal, final, "gapmer", FLAGS, reference_reader)
    title = "Starting chemistry" if compare else "Chemistry selection"
    length_label = "Starting length" if compare else "Length"
    decisions = runtime._build_pipeline_decisions(goal, final, [])
    stage = next(step for step in decisions if step["title"] == title)
    assert {"label": length_label, "value": "20"} in stage["items"]
    for profiles in (True, False):
        if not profiles:
            for container in (goal, final):
                container.pop("chemistry_profiles")
        timeline = _build_decision_timeline(core_payload={}, report_manifest={}, qa_history=[],
            artifact_inventory={}, structured_goal=goal, final_payload=final)
        step = next(step for step in timeline if step["title"] == title)
        if profiles:
            assert ("20 nt starting length" if compare else "(20 nt)") in step["bullets"][0]
        else:
            assert {"label": length_label, "value": 20} in step["facts"]


def test_atomic_gapmer_tiling_and_scoring_use_each_jobs_chemistry(tmp_path, reference_reader, monkeypatch):
    goal, final = native_job(tmp_path)
    catalog = goal["isoform_transcripts"]
    context = {"payload": {}, "final_payload": final, "structured_goal": goal}
    monkeypatch.setattr(pipeline, "_prepare_execution_stage", lambda **_: {
        "status": "ok", "run_dir": str(tmp_path), "state": {"flags": FLAGS}, "force_stage": True})
    monkeypatch.setattr(pipeline, "_load_goal_context_from_run_dir", lambda _: context)
    monkeypatch.setattr(pipeline, "_save_goal_payload", lambda *_: None)
    monkeypatch.setattr(pipeline, "_materialize_atomic_homopolymer_constraints", lambda **_: None)
    monkeypatch.setattr(pipeline, "_resolve_intent_knockdown", lambda _: True)
    monkeypatch.setattr(pipeline, "_artifact_markers_for_run", lambda _: {})
    monkeypatch.setattr(pipeline, "_resolve_gapmer_atomic_context", lambda **_: {
        "isoform_transcripts": catalog, "all_transcripts_full": catalog,
        "iso_label_primary": "template", "transcript_id": REFERENCE.transcript})
    monkeypatch.setattr(pipeline, "_promote_atomic_status", lambda **kw: kw)
    monkeypatch.setattr(runtime, "_build_isoform_cdna_sequences",
        lambda entries, species, **kwargs: {key: CDNA for key in entries})
    monkeypatch.setattr(runtime, "_annotate_tile_rows_with_rnafold", lambda rows: None)
    monkeypatch.setattr(runtime, "_build_gapmer_bed_rows", lambda *a, **kw: [])
    result = pipeline.tool_run_gapmer_tiling(str(tmp_path / "state.json"))
    assert result["status"] == "gapmer_tiling_ready", result
    assert len(final["gapmer_tiling_results_by_job"]) == 3
    for job in final["gapmer_design_jobs"]:
        saved = final["gapmer_tiling_results_by_job"][job["job_id"]]
        assert saved["executed_reference"]["transcript_id"] == REFERENCE.transcript
        assert saved["tile_len"] == job["chemistry_length"]
        rows = json.loads(Path(saved["json_path"]).read_text())["rows"]
        assert rows and {len(r["Synthesis"]) for r in rows} == {job["chemistry_length"]}
        assert all(r["Start"] <= 55 for r in rows)
    assert final["gapmer_tiling_results"]["job_count"] == 3

    # Intake retains the starting chemistry on the goal while its jobs carry distinct templates.
    goal["chemistry"] = final["gapmer_design_jobs"][0]["chemistry"]
    observed = {}

    def resolve_chemistry(scoped_goal, tile_len):
        label = runtime._resolve_gapmer_chemistry(scoped_goal, tile_len=tile_len)
        observed[tile_len] = label
        return label

    scoring_runtime = SimpleNamespace(
        _apply_initial_tiling_filters=runtime._apply_initial_tiling_filters,
        _resolve_patient_reference_fasta=runtime._resolve_patient_reference_fasta,
        _build_isoform_cdna_sequences=runtime._build_isoform_cdna_sequences,
        _build_gapmer_kmer_index_by_len=runtime._build_gapmer_kmer_index_by_len,
        _annotate_gapmer_uniqueness=runtime._annotate_gapmer_uniqueness,
        _resolve_gapmer_chemistry=resolve_chemistry,
    )
    monkeypatch.setattr(pipeline, "_goal_runtime_module", lambda: scoring_runtime)
    monkeypatch.setattr(pipeline, "_annotate_gapmer_offtargets_by_species", lambda **_: {})
    monkeypatch.setattr(pipeline, "_annotate_repeat_risk_json", lambda **_: {})
    result = pipeline.tool_score_gapmer_uniqueness(str(tmp_path / "state.json"))
    assert result["status"] == "gapmer_uniqueness_ready", result
    assert observed == {18: "4-10-4", 20: "5-10-5", 22: "6-10-6"}
    assert runtime._resolve_gapmer_chemistry(goal, tile_len=20) == "5-10-5"


def test_runtime_export_uses_producing_job_and_shows_panel_length(tmp_path, reference_reader, monkeypatch):
    from aso_molecule import validate_candidate_molecule
    from aso_agents.report_explorer_data import project_run
    from aso_agents.artifact_io import write_json
    from aso_agents.report_recommendations import recommendations_html
    goal, final = native_job(tmp_path)
    prepare_length_jobs(goal, final, "gapmer", FLAGS, reference_reader)
    rows = []
    for job in final["gapmer_design_jobs"]:
        n = job["chemistry_length"]
        target = CDNA[10:10+n]
        antisense = target.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        rows.append({"Synthesis": antisense, "IDT": encode_idt_oligo(antisense, job["chemistry_label"]),
                     "Sequence": target, "Chrom": REFERENCE.transcript, "Start": 11, "End": 10+n, "Strand": "+",
                     "coordinate_system": "1based_inclusive",
                     "selection_rank": 1, "job_id": job["job_id"], "program_id": "p", "source_modality": "gapmer"})
    source = pipeline._write_run_path(tmp_path, "gapmer_tiling", "gapmer_scored_uniqueness.json")
    write_json(source, {"rows": rows})
    monkeypatch.setattr(pipeline, "_goal_payload_context", lambda *_: {"structured_goal": goal, "final_payload": final})
    from aso_agents import oligoai
    monkeypatch.setattr(oligoai, "evaluate_candidates", lambda *_a, **_kw: {})
    results = pipeline._emit_v2_generated_design_artifacts(str(tmp_path))
    pool = json.loads(Path(results["candidate_assessments_json"]).read_text())["rows"]
    assert sorted(r["length_nt"] for r in pool) == [18, 20, 22]
    assert all(r["length_selection"]["comparison_status"] == "available" for r in pool)
    for row in pool:
        molecule = validate_candidate_molecule(row)
        length = row["length_nt"]
        wing = (length - 10) // 2
        assert molecule["architecture"] == f"{wing}-10-{wing}"
        assert molecule["nucleotide_sugars_5to3"] == ["2MOE"] * wing + ["DNA"] * 10 + ["2MOE"] * wing
        assert molecule["linkages_5to3"] == ["PS"] * (length - 1)
    selected = json.loads(Path(results["recommended_shortlist_json"]).read_text())
    assert [r["length_nt"] for r in selected["records"]] == [20]
    [delivered] = json.loads(Path(results["generated_aso_set_json"]).read_text())["rows"]
    baseline = next(r for r in pool if r["length_nt"] == 20)
    assert selected["records"][0]["length_selection"] == delivered["length_selection"] == baseline["length_selection"]
    for report_goal in (goal, {}):
        data = project_run(tmp_path, goal=report_goal)
        assert len(data["records"]) == len({r["molecule"] for r in data["records"]}) == 3
        assert len(data["contexts"]) == 1
        context = data["contexts"][0]
        assert set(context["producer_jobs"]) == {r["origin"]["job"] for r in data["records"]}
        assert all(r["context"] == context["id"] for r in data["records"])
        assert {r["name"] for r in data["records"]} == {"ASO 1", "ASO 2", "ASO 3"}
        assert {r["order"] for r in data["records"]} == {1, 2, 3}
        for r in data["records"]:
            assert r["native_rank"] == 1
            assert sum(p["end"] - p["start"] + 1 for p in r["intervals"]) == len(r["aso"])
        assert next(f["value"] for f in data["facts"] if f["label"] == "ASOs assessed") == "3"
        assert [r["aso"] for r in data["records"] if r["panel_rank"]] == [selected["records"][0]["antisense_5to3"]]
        html = recommendations_html(data)
        assert "20-nt gapmer (chemistry baseline)" in html
        assert "20-nt gapmer · 20 nt" not in html


def test_paged_comparisons_retain_citable_binding_values(tmp_path, reference_reader):
    from aso_agents.shortlist_evidence import compact_packet, evidence_catalog
    _, rows = physical_pool(tmp_path, reference_reader)
    for row in rows:
        row["target_accessibility"] = {"status": "measured"}
        row["target_accessibility_min_probability"] = 0.0
    entries = list(evidence_catalog(rows).values())
    for entry in entries:
        entry["review_facts"] = {"/contexts/0/length_nt": entry["facts"]["/contexts/0/length_nt"]}
    packet = compact_packet(entries)
    paths = {p for f in packet["facts"] for p in f["paths"].values()}
    assert "/contexts/0/candidate_assessment/duplex_reference/tm_c" in paths
    assert "/contexts/0/candidate_assessment/duplex_reference/delta_g_kcal_mol" in paths
    assert "/contexts/0/target_accessibility_min_probability" in paths


def test_accessibility_citations_resolve_to_the_compared_window():
    from aso_agents.shortlist_evidence import length_accessibility_paths
    prefix = "/contexts/0/"
    measure = "target_accessibility/measurements/human/0/full_window_unpaired_probability"
    valid = {"target_accessibility_min_probability", "selection_score_components/target_accessibility_min_probability",
             "target_accessibility/species_scores/human", measure}
    facts = {prefix + key: 0.0 for key in valid}
    facts.update({prefix + "target_accessibility/status": "measured",
                  prefix + measure.replace("/0/", "/1/"): 0.4, prefix + "native_rank": 0,
                  "/contexts/1/" + measure: 0.0})
    assert length_accessibility_paths(facts, [prefix]) == {prefix + key for key in valid}
    facts[prefix + "target_accessibility/status"] = "unavailable"
    assert not length_accessibility_paths(facts, [prefix])


@pytest.mark.parametrize("strand,edge", [("+", 100), ("-", 200)])
def test_length_comparison_uses_the_same_rna_start(strand, edge):
    from aso_agents.shortlist_evidence import length_comparison_site
    from aso_agents.shortlist_facts import verified_phrases
    def entry(length, start_on_rna, probability):
        start = start_on_rna if strand == "+" else start_on_rna - length + 1
        interval = {"chrom": "chr11", "start": start, "end": start + length - 1}
        view = {"context": 0, "length": length, "length_selection": {"comparison_status": "available",
                "parent_job_id": "p", "reference": REFERENCE.transcript},
                "binding_and_objective": {"binding_intervals_1based": [interval], "strand": strand}}
        return {"eligible": True, "overview": [view], "binding_sources": [["/contexts/0/start"]],
                "facts": {"/contexts/0/start": start, "/contexts/0/length_nt": length,
                          "/contexts/0/target_accessibility/status": "measured",
                          "/contexts/0/target_accessibility_min_probability": probability,
                          "/contexts/0/candidate_assessment/duplex_reference/tm_c": float(40 + length)}}
    catalog = {"baseline": entry(20, edge, 0.04), "different_start": entry(18, edge + 1, 0.7),
               "longer": entry(22, edge, 0.01), "shorter": entry(18, edge, 0.09)}
    assert length_comparison_site(catalog["baseline"]) == length_comparison_site(catalog["longer"])
    phrases = verified_phrases(catalog, ["baseline"], {}, compare_accessibility=True)
    [comparison] = [f for f in phrases.values() if f.get("length_comparison")]
    assert {ref["candidate_id"] for ref in comparison["sources"]} == {"baseline", "longer", "shorter"}
    assert "0.09 and 58.0 °C for 18 nt" in comparison["text"]
    assert "0.01 and 62.0 °C for 22 nt" in comparison["text"]
