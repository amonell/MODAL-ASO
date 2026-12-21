"""Deterministic, chemistry-aware evidence for candidate selection.

These are computational triage annotations, never safety or potency predictions.
All sequence operations use the attested synthesized antisense strand, 5' to 3'.
"""
from copy import deepcopy
from .artifact_io import file_sha256, write_json
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from .candidate_presentation import distinct_in_order, molecule_key

VERSION = "candidate-assessment/2"
IUPAC = {**dict(zip("ACGT", "ACGT")), "R":"AG", "Y":"CT", "S":"GC", "W":"AT",
         "K":"GT", "M":"AC", "B":"CGT", "D":"AGT", "H":"ACT", "V":"ACG", "N":"ACGT"}
MOTIF_SOURCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC4005641/"
CPG_SOURCE = "https://www.idtdna.com/pages/products/functional-genomics/antisense-oligos"
THERMO_SOURCE = "https://doi.org/10.1021/bi00035a029"


def number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _positions(sequence, motif):
    motif = motif.upper().replace("U", "T")
    if not motif or set(motif) - IUPAC.keys():
        raise ValueError("Motif must be a nonempty IUPAC sequence, not a regular expression")
    pattern = "".join("[" + IUPAC[base] + "]" for base in motif)
    return [match.start() + 1 for match in re.finditer("(?=" + pattern + ")", sequence)]


def motif_screen(sequence, molecule=None, rules=()):
    """Published context flags plus explicitly requested, configurable exclusions."""
    if not sequence or set(sequence) - set("ACGT"):
        return {"status":"unavailable", "reason":"physical_antisense_sequence_unresolved", "flags":[]}
    molecule = molecule or {}
    sugars = molecule.get("nucleotide_sugars_5to3") or []
    linkages = molecule.get("linkages_5to3") or []
    modifications = molecule.get("base_modifications_5to3") or []
    lna_383 = sugars == ["LNA"] * 3 + ["DNA"] * 8 + ["LNA"] * 3
    cpg_positions = _positions(sequence, "CG")
    linkage_known = len(linkages) == len(sequence) - 1 and all(linkages)
    modifications_known = len(modifications) == len(sequence) and all(modifications)
    full_ps = all(linkage == "PS" for linkage in linkages) if linkage_known else None
    cpg_methylated = (all(modifications[p - 1] == "5mC" for p in cpg_positions)
                      if modifications_known else None)
    if len(sugars) != len(sequence):
        applicability = "chemistry_unresolved"
    elif not lna_383:
        applicability = "outside_studied_architecture"
    elif not linkage_known or not modifications_known:
        applicability = "chemistry_unresolved"
    elif not full_ps or not cpg_methylated or any(value not in {"none", "5mC"} for value in modifications):
        applicability = "outside_studied_chemistry"
    else:
        applicability = "matches_studied_chemistry"
    flags = []
    for motif in ("TGC", "TCC"):
        positions = _positions(sequence, motif)
        if positions:
            flags.append({"rule_id":"lna_383_" + motif.lower(), "motif":motif,
                "positions_1based":positions, "action":"flag", "source":MOTIF_SOURCE,
                "applicability":applicability,
                "study_chemistry":{"lna_383":lna_383, "fully_phosphorothioate":full_ps,
                    "cpg_positions_1based":cpg_positions, "cpg_methylation_matches":cpg_methylated},
                "context":"Association in mouse liver with fully PS LNA 3-8-3 gapmers and methylated CpG motifs; other or unresolved chemistry retains a contextual flag, not a validated toxicity prediction."})
    positions = cpg_positions
    if positions:
        methylated = len(modifications) == len(sequence) and all(modifications[p - 1] == "5mC" for p in positions)
        flags.append({"rule_id":"cpg_immune_context", "motif":"CG", "positions_1based":positions,
            "action":"flag", "source":CPG_SOURCE, "applicability":"context_dependent",
            "cytosines_5mC_at_all_hits":methylated,
            "context":"CpG-associated innate immune recognition depends on chemistry, methylation, sequence and species; a sequence match alone does not predict toxicity."})
    seen = set()
    for rule in rules:
        key = rule["rule_id"]
        if key in seen:
            raise ValueError("Duplicate custom motif rule_id: " + key)
        seen.add(key)
        if rule.get("action") not in {"flag", "exclude"}:
            raise ValueError("Custom motif action must be flag or exclude")
        positions = _positions(sequence, rule["motif"])
        if positions:
            flags.append({"rule_id":key, "motif":rule["motif"], "positions_1based":positions,
                "action":rule["action"], "applicability":"user_defined", "source":"explicit_user_rule",
                "context":rule.get("reason") or "Requested sequence-screening rule; no inferred biological toxicity."})
    return {"status":"screened", "rule_set_version":VERSION, "sequence_orientation":"antisense_5to3",
        "flags":flags, "excluded":any(flag["action"] == "exclude" for flag in flags),
        "interpretation":"Absence of these motif flags is not evidence of safety."}


def duplex_reference(sequence, molecule=None, *, temperature_c=37.0, strand_concentration_nm=500.0):
    """Perfect-match unmodified RNA/DNA NN reference at the parameter set's 1 M Na+.

    No modified-base/sugar/backbone, mismatch, self-structure, or cellular correction
    is invented. The RNA strand is the reverse complement of synthesized ASO DNA.
    """
    from Bio.Seq import Seq
    from Bio.SeqUtils import MeltingTemp as mt
    from Bio import __version__ as biopython_version
    temperature_c, concentration = number(temperature_c), number(strand_concentration_nm)
    if temperature_c is None or temperature_c <= -273.15 or concentration is None or concentration <= 0:
        raise ValueError("Thermodynamic reference requires a physical temperature and positive strand concentration")
    if not sequence or len(sequence) < 2 or set(sequence) - set("ACGT"):
        return {"status":"unavailable", "reason":"unambiguous_physical_sequence_required"}
    rna_dna_alphabet = str(Seq(sequence).reverse_complement())
    complement = str(Seq(rna_dna_alphabet).complement())
    table = mt.R_DNA_NN1
    dh, ds = table["init"]
    for i in range(len(sequence) - 1):
        pair = rna_dna_alphabet[i:i+2] + "/" + complement[i:i+2]
        h, s = table[pair]  # All 16 RNA/DNA oriented Watson-Crick stacks.
        dh, ds = dh + h, ds + s
    tm = mt.Tm_NN(rna_dna_alphabet, nn_table=table, dnac1=concentration,
                  dnac2=concentration, Na=1000, saltcorr=0, selfcomp=False)
    molecule = molecule or {}
    unmodified = (molecule.get("nucleotide_sugars_5to3") == ["DNA"] * len(sequence)
                  and molecule.get("linkages_5to3") == ["PO"] * (len(sequence)-1)
                  and molecule.get("base_modifications_5to3") == ["none"] * len(sequence))
    return {"status":"unmodified_duplex_prediction" if unmodified else "unmodified_reference_proxy",
        "model":"Sugimoto1995_RNA_DNA", "source":THERMO_SOURCE,
        "biopython_version":biopython_version,
        "parameter_table_sha256":hashlib.sha256(json.dumps(table,sort_keys=True).encode()).hexdigest(),
        "complementary_reference_rna_5to3":rna_dna_alphabet.replace("T", "U"),
        "reference_antisense_dna_5to3":sequence, "tm_c":tm,
        "delta_g_kcal_mol":dh - (temperature_c + 273.15) * ds / 1000,
        "delta_h_kcal_mol":dh, "delta_s_cal_mol_k":ds,
        "conditions":{"temperature_c":temperature_c, "sodium_mm":1000,
            "strand_1_nm":concentration, "strand_2_nm":concentration, "salt_correction":"none"},
        "calibration_length_nt":[5,13], "length_extrapolation":not 5 <= len(sequence) <= 13,
        "modified_chemistry_tm_c":None, "modified_chemistry_delta_g_kcal_mol":None,
        "limitation":"Perfect-match unmodified reference at 1 M sodium. Modified ASOs (including 2MOE and PS) have no validated parameters in this calculation. This is not their measured affinity, Kd, potency or specificity; larger Tm is not automatically better."}


def off_target_evidence(row):
    values = {**(row.get("source_annotations") or {}), **row}
    budget = number(values.get("Off_target_mismatch_budget"))
    bins = [number(values.get("Off_target_" + label + "_count")) for label in ("exact","1mm","2mm","3mm")]
    count_status = values.get("off_target_count_status")
    complete_status = (count_status == "complete_within_declared_scope"
                       or (not count_status and values.get("off_target_search_status") == "complete"))
    complete = (complete_status and values.get("off_target_search_status") not in
                {"incomplete_or_censored", "incomplete", "failed", "unavailable", "not_run"}
                and not values.get("off_target_mapping_capped") and budget in {0,1,2,3}
                and all(value is not None and value >= 0 and value.is_integer() for value in bins[:int(budget)+1]))
    return {"status":"complete_within_declared_scope" if complete else "incomplete_or_unavailable",
        "mismatch_budget":int(budget) if budget in {0,1,2,3} else None,
        "counts_by_mismatch":bins, "unit":values.get("off_target_exact_count_unit") or "unresolved",
        "search_status":values.get("off_target_search_status"),
        "incomplete_reasons":values.get("off_target_incomplete_reasons") or [],
        "reference_coverage":values.get("off_target_reference_coverage") or {},
        "references_by_species":values.get("off_target_search_provenance_by_species") or {},
        "species_evidence":values.get("off_target_by_species") or {},
        "species_statuses":values.get("off_target_screening_status_by_species") or {},
        "expression_weighted_risk":number(values.get("Off_target_expression_weighted_risk")),
        "expression_tissue":values.get("Off_target_expression_tissue"),
        "limitation":"Counts are scoped computational matches, not established RNA binding or cellular off-target effects. Missing counts are never zero."}


def assess_candidates(rows, goal):
    from .splice_priority_scope import product_reference_limit
    reference_limit = product_reference_limit(goal)
    result = []
    for original in rows:
        row = deepcopy(original)
        molecule = row.get("molecule_specification") or {}
        sequence = molecule.get("antisense_5to3") or row.get("synthesized_antisense_sequence") or ""
        sequence = sequence.upper().replace("U", "T")
        motifs = motif_screen(sequence, molecule, goal.get("sequence_motif_rules") or [])
        thermo = duplex_reference(sequence, molecule, **(goal.get("thermodynamic_reference_conditions") or {}))
        screen = off_target_evidence(row)
        cryptic = row.get("cryptic_splice_evidence") or (row.get("source_annotations") or {}).get("cryptic_splice_evidence") or {"status":"not_evaluated"}
        if isinstance(cryptic,str):
            try:
                cryptic = json.loads(cryptic)
            except ValueError:
                cryptic = {"status":"unavailable","reason":"malformed_persisted_evidence"}
        missing = []
        if motifs["status"] != "screened":
            missing.append("physical_sequence_motif_screen")
        if screen["status"] != "complete_within_declared_scope":
            missing.append("complete_off_target_screen")
        if not screen["references_by_species"]:
            missing.append("off_target_reference_identity")
        if not molecule:
            missing.append("attested_physical_chemistry")
        accessibility = row.get("target_accessibility")
        joint = row.get("oligoai_evaluation") or {}
        if ((not isinstance(accessibility, dict) or accessibility.get("status") != "measured")
                and joint.get("minimum_target_unpaired_probability") is None):
            missing.append("target_RNA_accessibility")
        if joint.get("required_mature_transcripts") and joint.get("minimum_predicted_inhibition_percent") is None:
            missing.append("required_species_mature_RNA_activity")
        if joint.get("required_mature_transcripts") and not joint.get("other_gene_counts_by_species") and "complete_off_target_screen" not in missing:
            missing.append("complete_off_target_screen")
        native_status = row.get("recommendation_status")
        guard_priority = row.get("safeguard_priority") or {}
        guard_status = guard_priority.get("status", "not_requested")
        if guard_status == "unmeasured":
            missing.append("splice_safeguard_measurements")
        if any((report.get('review') or {}).get('status') == 'unavailable'
               for report in row.get('safeguard_report') or []):
            missing.append('splice_safeguard_review')
        exploratory = native_status in {"opposing_predictions", "no_directional_support",
            "mixed_or_partial_predictions", "incomplete_prediction_evidence"} or guard_status in {"failed", "unmeasured"}
        if reference_limit:
            missing.append("distinct_product_references")
            exploratory = True
        row["candidate_assessment"] = {"version":VERSION, "motifs":motifs,
            "splice_safeguards":{"status":guard_status, "priority":deepcopy(guard_priority),
                "reports":deepcopy(row.get("safeguard_report") or []),
                "scope":"Recorded perturbation bounds; a pass is not proof of cellular neutrality."},
            "cryptic_splice_evidence":deepcopy(cryptic),
            "duplex_reference":thermo, "off_target":screen, "unavailable_evidence":missing,
            "selection_eligible":not motifs.get("excluded", False) and not (
                motifs["status"] != "screened" and any(rule["action"]=="exclude" for rule in goal.get("sequence_motif_rules") or [])),
            "recommendation_status":"exploratory" if exploratory else "provisional" if missing else "computational_candidate",
            "native_prediction":{"recommendation_tier":row.get("recommendation_tier"),
                "directional_status":row.get("recommendation_status"),
                "selection_rank":row.get("selection_rank"), "ranking_scope":row.get("ranking_scope") or row.get("job_id"),
                "selection_score_components":row.get("selection_score_components")}}
        result.append(row)
    return result


def evidence_sort_key(row):
    """Conservative triage before native within-scope rank, without invented weights.

    Never compare unlike hit units or scopes as a scalar risk score. A completed
    search precedes unavailable evidence; counts are comparable only in a cohort
    with the same search signature (handled by rank_candidates).
    """
    assessment = row.get("candidate_assessment") or {}
    screen = assessment.get("off_target") or {}
    native = row.get("recommendation_rank_key") or []
    tier = number(native[0]) if isinstance(native, (list,tuple)) and native else None
    guard_key = (row.get("safeguard_priority") or {}).get("rank_key") or [2, 0]
    guard_key = [number(v) for v in guard_key]
    if len(guard_key) != 2 or any(v is None for v in guard_key):
        guard_key = [1, 0]
    proximity = number(row.get("requested_exon_proximity_tier")) or 0
    return (not assessment.get("selection_eligible", True), proximity, -(tier if tier is not None else 0),
            *(-v for v in guard_key),
            screen.get("status") != "complete_within_declared_scope")


def search_comparison_scope(row):
    """One search definition for both the ordering and its report."""
    screen = (row.get("candidate_assessment") or {}).get("off_target") or {}
    return json.dumps([screen.get("mismatch_budget"),screen.get("unit"),screen.get("references_by_species"),
                       screen.get("expression_tissue"),
                       row.get("program_id"),row.get("ranking_scope") or row.get("job_id")], sort_keys=True)


def rank_candidates(rows):
    """Preserve native scientific order between incomparable evidence cohorts."""
    groups = {}
    for index, row in enumerate(rows):
        screen = (row.get("candidate_assessment") or {}).get("off_target") or {}
        key = search_comparison_scope(row)
        activity = row.get("oligoai_evaluation") or {}
        if activity.get("required_mature_transcripts"):
            # Activity remains comparable when a whole cohort lacks screen data.
            # Unverified hit counts do not enter the conserved-gapmer sort.
            key = (key, json.dumps([activity["required_mature_transcripts"], activity.get("conditions"),
                                    activity.get("screen_mismatch_budget")], sort_keys=True))
        elif screen.get("unit") in {None,"","unresolved"} or not screen.get("references_by_species"):
            key = (key, index)  # Missing search identity cannot establish comparability.
        groups.setdefault(key, []).append((index,row))
    ranked = list(rows)
    for group in groups.values():
        def key(item):
            index,row = item
            assessment = row.get("candidate_assessment") or {}
            screen = assessment.get("off_target") or {}
            activity = row.get("oligoai_evaluation") or {}
            if activity.get("required_mature_transcripts"):
                from .conserved_gapmer_activity import triage_key
                return evidence_sort_key(row), triage_key(activity), index
            counts = (tuple(v if v is not None else math.inf for v in screen.get("counts_by_mismatch", []))
                      if screen.get("status") == "complete_within_declared_scope" else (math.inf,)*4)
            applicable = sum(flag["applicability"] in {"matches_studied_chemistry", "user_defined"}
                             for flag in (assessment.get("motifs") or {}).get("flags", []))
            expression = screen.get("expression_weighted_risk")
            if not screen.get("expression_tissue") or expression is not None and expression < 0:
                expression = None
            return evidence_sort_key(row), counts, (expression if expression is not None else math.inf), applicable, index
        for (slot,_),(_,row) in zip(group, sorted(group,key=key)):
            ranked[slot] = row
    return sorted(ranked, key=evidence_sort_key)


def _shortlist_chemistry(row, record):
    """Use only the physical record for this selected row, even for identical base sequences."""
    from aso_molecule import validate_candidate_molecule
    from .design_delivery import molecule_chemistry_summary

    blank = {"chemistry_description": "", "molecule_specification": ""}
    if not record.get("molecule_specification"):
        return {**blank, "chemistry_export_status": "unavailable"}
    try:
        molecule = validate_candidate_molecule(row)
    except (ValueError, TypeError):
        return {**blank, "chemistry_export_status": "inconsistent"}
    if (molecule["antisense_5to3"] != record.get("antisense_5to3")
            or molecule != record["molecule_specification"]):
        return {**blank, "chemistry_export_status": "inconsistent"}
    status = molecule["ordering_status"]
    if status == "chemistry_unspecified":
        return {**blank, "chemistry_export_status": status}
    return {"chemistry_description": " ".join(molecule_chemistry_summary(molecule).split()),
            "chemistry_export_status": status, "molecule_specification": molecule}


def _write_shortlist_csv(csv_path, records, shortlisted, *, review_status=None, reference_limit=None):
    """Append chemistry to the existing columns without changing the saved JSON or rank."""
    fields = ["recommendation_order","antisense_5to3","native_rank","native_rank_basis","native_rank_scope",
              "recommendation_rank_components","chrom","start","end","strand","coordinate_system","binding_intervals_1based",
              "program_id","job_id","route_label","primary_objective_site","primary_objective_direction",
              "primary_objective_delta_deletion","primary_objective_delta_replacement","primary_objective_directional_mean",
              "binding_contexts","recommendation_status","off_target_status",
              "off_target_counts","motif_flags","cryptic_splice_evidence","safeguard_status","safeguard_report","reference_tm_c","reference_delta_g_kcal_mol","thermodynamic_status","reason","panel_role","tradeoff","recommendation_review"]
    fields.append("recommendation_review_status")
    fields.extend(["chemistry_description", "chemistry_export_status", "molecule_specification"])
    if reference_limit:
        fields.append("product_reference_limit")
    if any(record.get("provisional_order") for record in records):
        fields.append("provisional_order")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for record, row in zip(records, shortlisted, strict=True):
            exported = {**record, **_shortlist_chemistry(row, record), "recommendation_review_status": review_status}
            if reference_limit:
                exported["product_reference_limit"] = reference_limit["message"]
            writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in exported.items()})


def write_assessment_artifacts(pool, selected, goal, directory, *, review=None):
    """Retain full pre-selection evidence and a distinct, explained shortlist."""
    directory = Path(directory)
    from .candidate_export_evidence import export_context, named_rank_components, with_native_ranks, candidate_context_key
    pool = [{**row, 'recommendation_rank_components':named_rank_components(row)} for row in with_native_ranks(pool)]
    rank_lookup = {candidate_context_key(row):row for row in reversed(pool)}
    selected = [{**row, **{key:rank_lookup.get(candidate_context_key(row),{}).get(key,row.get(key))
                          for key in ('native_rank','native_rank_basis')}} for row in selected]
    contexts_by_molecule = {}
    for member in pool:
        contexts_by_molecule.setdefault(molecule_key(member), []).append(export_context(member))
    pool_path, shortlist_path = directory / "candidate_assessments.json", directory / "recommended_shortlist.json"
    csv_path, md_path = directory / "recommended_shortlist.csv", directory / "recommended_shortlist.md"
    shortlisted = distinct_in_order(selected)
    review = review or {}
    payload = {"version":VERSION,"pool_row_count":len(pool),"pool_molecule_count":len({molecule_key(r) for r in pool}),
        "scope":"native_hard_eligible_pool_before_final_panel_selection_and_explicit_motif_exclusions",
        "rows":pool}
    write_json(pool_path, payload)
    from .provisional_order import provisional_order
    from .shortlist_report_sources import pool_comparison, report_recommendations
    recommendations = report_recommendations(pool, shortlisted, review)
    order_notes = provisional_order(pool, shortlisted, review.get("status"))
    records = []
    for rank, row in enumerate(shortlisted, 1):
        a = row.get("candidate_assessment") or {}
        screen, thermo = a.get("off_target") or {}, a.get("duplex_reference") or {}
        reasons = ["Recorded off-target status: " + str(screen.get("status", "unavailable")) + "."]
        if screen.get("status") == "complete_within_declared_scope":
            reasons.append("Exact through " + str(screen.get("mismatch_budget")) + " substitution counts: " +
                str(screen.get("counts_by_mismatch",[])[:screen["mismatch_budget"]+1]) + " " + str(screen.get("unit")) + ".")
        native = a.get("native_prediction") or {}
        if native.get("directional_status"):
            reasons.append("Native directional evidence: " + str(native["directional_status"]) + ".")
        activity = row.get("oligoai_evaluation") or {}
        if activity.get("minimum_predicted_inhibition_percent") is not None:
            reasons.append(f"Lowest required-species mature RNA inhibition prediction "
                           f"{activity['minimum_predicted_inhibition_percent']:.2f}%.")
        guards = a.get("splice_safeguards") or {}
        if guards.get("status") not in {None, "not_requested"}:
            reasons.append("Splice safeguards: " + str(guards["status"]) + ".")
        if a.get("unavailable_evidence"):
            reasons.append("Unavailable evidence: " + ", ".join(a["unavailable_evidence"]) + ".")
        from .shortlist_evidence import molecule_id
        recommendation = recommendations.get(molecule_id(row)) or {}
        order_note = order_notes.get(candidate_context_key(row))
        if order_note:
            reasons.insert(0, order_note["explanation"])
        records.append({"recommendation_order":rank,"antisense_5to3":row.get("synthesized_antisense_sequence"),
            **({"provisional_order":order_note} if order_note else {}),
            "molecule_identity":molecule_key(row),"assessment":a,
            "molecule_specification":row.get("molecule_specification"),
            "reason":recommendation.get("why_chosen") or " ".join(reasons),
            "panel_role":recommendation.get("panel_role"), "tradeoff":recommendation.get("tradeoff"),
            "recommendation_review":recommendation,
            **export_context(row),"binding_intervals":row.get("binding_intervals_bed0_half_open") or [],
            "binding_contexts":contexts_by_molecule.get(molecule_key(row), []),
            "off_target_status":screen.get("status"),"off_target_counts":screen.get("counts_by_mismatch"),
            "motif_flags":[flag["rule_id"] for flag in (a.get("motifs") or {}).get("flags",[])],
            "cryptic_splice_evidence":a.get("cryptic_splice_evidence"),
            "safeguard_status":guards.get("status", "not_requested"), "safeguard_report":guards.get("reports", []),
            "reference_tm_c":thermo.get("tm_c"),"reference_delta_g_kcal_mol":thermo.get("delta_g_kcal_mol"),
            "thermodynamic_status":thermo.get("status"),"recommendation_status":a.get("recommendation_status")})
    minimum = goal.get("candidate_minimum")
    shortfall = max(0,minimum-len(records)) if type(minimum) is int else 0
    from .splice_priority_scope import product_reference_limit
    blocked = review.get("status") == "reference_conflict" and not records
    limit = product_reference_limit(goal) if records or blocked else None
    shortlist = {"version":VERSION,"status":("reference_conflict" if blocked
        else "no_recommended_candidates" if not shortlisted and pool and review.get("status") == "completed"
        else "no_eligible_candidates" if not shortlisted else "insufficient_eligible_candidates" if shortfall
        else "provisional" if limit or review.get('status') in {'pending', 'unavailable', 'skipped'} else "ready"),
        "review": review,
        "ranking_use":{"off_target":"Comparable search scopes, count units and tissue evidence only",
            "motifs":"Only applicable or explicit user flags affect ordering; published flags never imply universal toxicity",
            "duplex_reference":"Descriptive reference proxy; never maximized as a potency score",
            "cryptic_splice_evidence":"Review flags with exact genomic scope; no validated biological cutoff is assumed"},
        "selection_policy":("awaiting_distinct_product_evidence" if blocked
                            else "llm_evidence_review_with_checked_constraints" if review.get("status") == "completed"
                            else "hard_constraints_then_evidence_triage_with_explicit_objective_precedence"),
        "pool_artifact":str(pool_path),"pool_sha256":file_sha256(pool_path),
        "count":len(records),"requested_count":goal.get("candidate_limit"),"minimum_count_shortfall":shortfall,"records":records}
    if limit:
        shortlist["product_reference_limit"] = limit
    if comparison := pool_comparison(pool, shortlisted, review, recommendations, with_sources=True):
        shortlist["pool_comparison"], sources = comparison
        # The comparison belongs to the panel. Keep its citations once, after
        # the first member's own comparisons, without modifying the reviewer.
        first = records[0]["recommendation_review"]
        existing = first.get("comparison_evidence") or []
        records[0]["recommendation_review"] = {
            **first, "pool_evidence_start": len(existing), "comparison_evidence": [*existing, *sources]}
    write_json(shortlist_path, shortlist)
    _write_shortlist_csv(csv_path, records, shortlisted, review_status=review.get("status"), reference_limit=limit)
    from .report_assessment import render_shortlist_markdown
    md_path.write_text(render_shortlist_markdown(shortlist, payload['pool_molecule_count'], goal=goal))
    return {**({"recommendation_review_json": review["receipt_path"]} if review.get("receipt_path") else {}),
            "candidate_assessments_json":str(pool_path),"recommended_shortlist_json":str(shortlist_path),
            "recommended_shortlist_csv":str(csv_path),"recommended_shortlist_md":str(md_path)}


def shortlist_size_specified(goal):
    if goal.get("shortlist_size_preference") == "all_eligible":
        return True
    def bounded(scope, keys=("candidate_limit", "candidate_limit_per_site", "per_site_candidate_limit")):
        return isinstance(scope, dict) and any(
            type(scope.get(key)) is int and scope[key] > 0 for key in keys)
    if bounded(goal) or goal.get("candidate_role_selection") is not None:
        return True
    programs = goal.get("design_programs") or []
    # A bound on one program says nothing about the size of the others.
    return bool(programs) and all(bounded(program, ("candidate_limit",)) for program in programs)
