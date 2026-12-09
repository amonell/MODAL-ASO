"""OligoAI evidence on the mature references used for conserved gapmer designs."""

from collections import defaultdict
import csv
import hashlib
import json
import math
import subprocess

from .species_config import normalize_requested_species
from .species_targets import explicit_targets


def requested_scope(goal):
    from .pipeline_tools import _cross_species_required, _requested_species_from_contexts

    species = _requested_species_from_contexts(None, goal)
    if len(species) < 2 or not _cross_species_required(None, goal):
        return {}
    resolved = goal.get("cross_species_targets") or {}
    scope = {}
    for key in species:
        target = resolved.get(key) or {}
        ids = [r["transcript_id"] for r in explicit_targets(goal, key) if r.get("transcript_id")]
        scope[key] = sorted(
            set(ids or target.get("transcript_ids") or target.get("resolved_transcript_ids") or [])
        )
    return scope


def uses_conserved_cdna(row, goal):
    method = row.get("cross_species_method")
    if method:
        return method == "target_cdna_exact_sequence_search"
    placements = row.get("cross_species_match_placements") or {}
    if isinstance(placements, dict):
        spaces = {
            p.get("coordinate_scope")
            for group in placements.values()
            if isinstance(group, list)
            for p in group
            if isinstance(p, dict)
        }
        if spaces:
            return spaces == {"transcript_cdna"}
    programs = [p for p in goal.get("design_programs") or [] if isinstance(p, dict)]
    if row.get("program_id"):
        programs = [p for p in programs if p.get("program_id") == row["program_id"]]
    return len(programs) == 1 and programs[0].get("coordinate_space") == "cdna"


def joint_references(goal, runtime, scope):
    """Resolve each organism once per pool, using the exact conservation reference locks."""
    from .oligoai import target_references

    targets = runtime._resolve_cross_species_gene_targets(goal, list(scope))
    primary = normalize_requested_species(goal.get("species"))
    patient = runtime._resolve_patient_reference_fasta(goal)
    references, errors = [], {}
    for species, locks in scope.items():
        target = targets.get(species) or {}
        if target.get("status") != "resolved":
            errors[species] = target.get("error") or "target_gene_unresolved"
            continue
        if patient and species == primary:
            # Only the patient's bound catalog may supply this organism's RNA.
            for ref in target_references(goal, runtime):
                binding = ref["provenance"]["reference_binding"]
                if (
                    ref["kind"] == "mature_rna"
                    and normalize_requested_species(ref["species"]) == species
                    and binding.get("patient_reference_applied")
                ):
                    references.append(ref)
            continue
        records = {}
        sequences, error = runtime._resolve_cross_species_cdna_sequences(
            target.get("gene_symbol"),
            species,
            gene_id=target.get("gene_id"),
            canonical_only=True,
            transcript_records=records,
            **({"transcript_ids": locks} if locks else {}),
        )
        if error:
            errors[species] = error
            continue
        for tid, sequence in sequences.items():
            entry = records.get(tid) or {}
            binding = entry.get("reference_binding") or {}
            versioned = (entry.get("metadata") or {}).get("versioned_id")
            references.append(
                {
                    "species": species,
                    "transcript_id": tid,
                    "label": tid,
                    "kind": "mature_rna",
                    **(
                        {"versioned_transcript_id": versioned}
                        if versioned and versioned.split(".")[0] == tid.split(".")[0]
                        else {}
                    ),
                    "assembly": binding.get("assembly") or (entry.get("metadata") or {}).get("assembly_name"),
                    "sequence": sequence,
                    "site_start0": 0,
                    "site_end0": len(sequence),
                    "provenance": {
                        "reference_binding": binding,
                        "sequence_evidence": entry.get("sequence_evidence") or {},
                    },
                }
            )
    return references, errors


def candidate_references(row, scope, references):
    matches = row.get("cross_species_matches") or {}
    required = {sp: ids or sorted(set(matches.get(sp) or [])) for sp, ids in scope.items()}
    selected = []
    for ref in references:
        sp = normalize_requested_species(ref.get("species"))
        if ref.get("kind") != "mature_rna" or sp not in required:
            continue
        tid = ref.get("versioned_transcript_id") or ref["transcript_id"]
        if required[sp] and not any(
            wanted == tid or ("." not in wanted and wanted == tid.split(".")[0]) for wanted in required[sp]
        ):
            continue
        selected.append({**ref, "species": sp, "transcript_id": tid})
    return required, selected


def summarize(entry):
    required = entry["required_mature_transcripts"]
    observed = defaultdict(list)
    for ctx in entry["contexts"]:
        if ctx.get("status") == "predicted":
            observed[ctx["species"]].append(ctx)
    missing = {}
    for species, tids in required.items():
        seen = {ctx["transcript_id"] for ctx in observed[species]}
        absent = [
            tid
            for tid in tids
            if tid not in seen and ("." in tid or not any(t.split(".")[0] == tid for t in seen))
        ]
        if absent or not seen:
            missing[species] = absent or tids
    entry["missing_mature_references"] = missing
    if missing and entry["status"] == "predicted":
        entry.update(
            status="incomplete", reason="missing_required_mature_RNA_predictions: " + ", ".join(missing)
        )
    if entry["status"] == "predicted":
        values = {
            sp: min(ctx["predicted_inhibition_percent"] for ctx in contexts)
            for sp, contexts in observed.items()
        }
        entry["predicted_inhibition_percent_by_species"] = values
        entry["minimum_predicted_inhibition_percent"] = min(values.values())


def annotate_accessibility(entries, references, directory):
    """Fold each distinct mature transcript once, then look up every scored footprint."""
    from .target_accessibility import unpaired_probabilities

    requests = defaultdict(list)
    for entry in entries:
        if "required_mature_transcripts" in entry:
            for ctx in entry["contexts"]:
                requests[ctx["reference_sequence_sha256"]].append(ctx)
    evidence = {}
    for ref in references:
        if ref["kind"] != "mature_rna":
            continue
        seq = ref["sequence"].upper().replace("U", "T")
        key = hashlib.sha256(seq.encode()).hexdigest()
        contexts = requests.pop(key, [])
        if not contexts:
            continue
        length = max(c["end1"] - c["start1"] + 1 for c in contexts)
        try:
            table, metadata = unpaired_probabilities(seq, length, directory / f"{key}-{length}")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            evidence[key] = {"status": "unavailable", "reason": str(exc)}
            continue
        evidence[key] = {"status": "measured", **metadata}
        for ctx in contexts:
            value = table.get((ctx["end1"], ctx["end1"] - ctx["start1"] + 1))
            if value is not None:
                ctx["target_unpaired_probability"] = value
    for entry in entries:
        if "minimum_predicted_inhibition_percent" in entry:
            values = [ctx.get("target_unpaired_probability") for ctx in entry["contexts"]]
            if values and all(v is not None for v in values):
                entry["minimum_target_unpaired_probability"] = min(values)
    return evidence


def annotate_screen(entry, row):
    from .candidate_assessment import off_target_evidence

    sequence = entry.get("antisense_5to3")
    if sequence:
        entry["gc_percent"] = 100 * (sequence.count("G") + sequence.count("C")) / len(sequence)
    species = entry["required_mature_transcripts"]
    by_species = row.get("off_target_by_species") or {}
    provenance = row.get("off_target_search_provenance_by_species") or {}
    screens = {sp: off_target_evidence(by_species.get(sp) or {}) for sp in species}
    if not all(
        provenance.get(sp) and s["status"] == "complete_within_declared_scope" and s["unit"] == "genes"
        for sp, s in screens.items()
    ):
        return
    budgets = {s["mismatch_budget"] for s in screens.values()}
    if len(budgets) != 1:
        return
    budget = budgets.pop()
    entry["screen_mismatch_budget"] = budget
    entry["other_gene_counts_by_species"] = {
        sp: s["counts_by_mismatch"][: budget + 1] for sp, s in screens.items()
    }


def triage_key(entry):
    """Compare only records with the same assay, target and screening scope."""
    scores = entry.get("other_gene_counts_by_species") or {}
    exact = any(v[0] > 0 for v in scores.values())
    near = any(len(v) > 1 and v[1] > 0 for v in scores.values())
    activity = entry.get("minimum_predicted_inhibition_percent", -math.inf)
    band = math.floor(activity / 5) if math.isfinite(activity) else -math.inf
    access = entry.get("minimum_target_unpaired_probability", -math.inf)
    return (
        not bool(scores),
        exact,
        near,
        -band,
        -access,
        abs(entry.get("gc_percent", math.inf) - 50),
        -activity,
    )


def write_library_ranking(candidates, directory):
    """Rank comparable conditions and requested references; keep all unavailable rows visible."""
    groups = defaultdict(list)
    for entry in candidates:
        if "required_mature_transcripts" in entry:
            scope = [
                entry.get("program_id"),
                entry.get("job_id"),
                entry["required_mature_transcripts"],
                entry.get("conditions"),
            ]
            groups[json.dumps(scope, sort_keys=True)].append(entry)
    if not groups:
        return None
    fields = [
        "activity_rank",
        "candidate_id",
        "antisense_5to3",
        "program_id",
        "job_id",
        "status",
        "minimum_predicted_inhibition_percent",
        "predicted_inhibition_percent_by_species",
        "required_mature_transcripts",
        "missing_mature_references",
        "gc_percent",
        "minimum_target_unpaired_probability",
        "screen_mismatch_budget",
        "other_gene_counts_by_species",
        "conditions",
        "reason",
    ]
    path = directory / "conserved_gapmer_activity.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for group in groups.values():
            group.sort(key=lambda e: -e.get("minimum_predicted_inhibition_percent", float("-inf")))
            for rank, entry in enumerate(group, 1):
                if "minimum_predicted_inhibition_percent" in entry:
                    entry["activity_rank"] = rank
                writer.writerow(
                    {
                        key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                        for key, value in entry.items()
                        if key in fields
                    }
                )
    return str(path)
