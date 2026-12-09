"""Stable candidate identity and presentation order; no scientific re-scoring."""
import json
import math


def length_comparison_modalities(goal, final):
    return {modality for modality in ("steric", "gapmer")
            if any(isinstance(job, dict) and
                   (job.get("length_selection") or {}).get("source") == "binding_evidence_comparison"
                   for job in (goal.get(f"{modality}_design_jobs") or final.get(f"{modality}_design_jobs") or []))}


def physical_length(row):
    from .report_explorer_data import sequence
    bases = sequence(row)
    return len(bases) if bases and set(bases) <= set("ACGTURYSWKMBDHVN") else None


def length_description(row, reviewed=False, *, chemistry_label=""):
    length = physical_length(row)
    if length is None:
        return chemistry_label or "Unavailable"
    source = (row.get("length_selection") or {}).get("source")
    reason = {"requested_length": "requested length", "configured_length": "configured length",
              "configured_architecture": "fixed chemistry", "chemistry_baseline": "chemistry baseline",
              "chemistry_deferred": "chemistry deferred"}.get(source)
    if source == "binding_evidence_comparison":
        comparison = row["length_selection"]
        reason = ("binding-evidence review" if reviewed and comparison.get("comparison_status") == "available"
                  else "chemistry baseline" if not comparison.get("alternative") else "comparison candidate")
    label = f"{length} nt"
    if chemistry_label:
        label = (chemistry_label if chemistry_label.startswith(f"{length}-nt ")
                 else f"{chemistry_label} · {label}")
    return label + (f" ({reason})" if reason else "")


def program_group_labels(goal):
    programs = [program for program in goal.get("design_programs") or []
                if isinstance(program, dict) and program.get("program_id")]
    labels = [str(program.get("label") or program["program_id"]) for program in programs]
    return {str(program["program_id"]): (label if labels.count(label) == 1 else str(program["program_id"]))
            for program, label in zip(programs, labels)}


def bind_candidate_program_groups(rows, goal):
    """Join persisted job/program identities without parsing labels or filenames."""
    labels = program_group_labels(goal)
    aliases = {}
    for program in goal.get("design_programs") or []:
        program_id = str(program.get("program_id") or "")
        if program_id not in labels:
            continue
        for alias in (program_id, program.get("label")):
            if alias:
                aliases.setdefault(str(alias), set()).add(program_id)
    for job in [*(goal.get("steric_design_jobs") or []), *(goal.get("gapmer_design_jobs") or [])]:
        program_id = str(job.get("program_id") or "")
        if program_id in labels and job.get("job_id"):
            aliases.setdefault(str(job["job_id"]), set()).add(program_id)
    bound = []
    for row in rows:
        identity = None
        for key in ("program_id", "job_id", "design_job_id", "job_label", "target_region_label"):
            matches = aliases.get(str(row.get(key) or ""), set())
            if len(matches) == 1:
                identity = next(iter(matches))
                break
        if identity is None and not any(row.get(key) for key in
                ("program_id", "job_id", "design_job_id", "job_label", "target_region_label")):
            # Aggregate single-producer exports can omit job annotations. The
            # recorded source modality still identifies the only possible
            # producer. Never guess across multiple producers or replace a
            # conflicting explicit identity with this fallback.
            producers = [str(program.get("program_id")) for program in goal.get("design_programs") or []
                         if program.get("program_id") in labels and row.get("source_modality")
                         and program.get("modality") == row["source_modality"]]
            if len(producers) == 1:
                identity = producers[0]
        bound.append({**row, "program_id": identity, "candidate_group_label": labels[identity]}
                     if identity else row)
    return bound


def molecule_key(row):
    annotations = row.get("source_annotations") or {}
    molecule = row.get("molecule_specification") or {}
    sequence = (molecule.get("antisense_5to3") or row.get("synthesized_antisense_sequence") or row.get("Synthesis")
                or row.get("chemistry_synthesis") or annotations.get("chemistry_synthesis")
                or annotations.get("Synthesis"))
    chemistry = (row.get("IDT") or row.get("chemistry_idt") or annotations.get("IDT")
                 or annotations.get("chemistry_idt") or molecule.get("ordering_notation"))
    # Preserve existing ordering-based identities. Chemistries without supplier
    # notation (including PMO) still have an attested physical identity.
    if not chemistry and molecule.get("physical_molecule_sha256"):
        chemistry = {"physical_molecule_sha256": molecule["physical_molecule_sha256"]}
    chemistry = chemistry or row.get("chemistry_label") or row.get("chemistry")
    if not sequence:
        # Unverified sequence identity cannot justify deduplicating molecules.
        return ("unverified", json.dumps(row, sort_keys=True, default=str))
    return (str(sequence).upper(), json.dumps(chemistry, sort_keys=True, default=str))


def ordered_rows(rows, rank_field="selection_rank"):
    def key(item):
        index, row = item
        value = row.get(rank_field)
        try:
            rank = float(value) if not isinstance(value, bool) else float("inf")
        except (TypeError, ValueError):
            rank = float("inf")
        if not math.isfinite(rank) or rank <= 0:
            rank = float("inf")
        return rank, index
    return [row for _, row in sorted(enumerate(rows), key=key)]


def distinct_ranked_rows(rows):
    result, seen = [], set()
    for row in ordered_rows(rows):
        key = molecule_key(row)
        if key not in seen:
            result.append(row)
            seen.add(key)
    return result
