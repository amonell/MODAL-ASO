"""Bounded physical length alternatives for reference-verified native design jobs."""

from copy import deepcopy
from pathlib import Path

from aso_chemistry import (GapmerArchitecture, STERIC_SUGARS, chemistry_components, chemistry_label,
                           gapmer_architecture, require_linkage_specification)
from .chemical_requirements import requirement_configuration_errors
from .chemistry_contracts import chemistry_contract_errors
from .length_references import POLICY, exact_cdna, genomic_reference_matches, resolved_reference


LENGTH_FIELDS = ("length", "length_nt", "aso_length_nt", "oligo_length_nt", "tile_length", "tile_len",
                 "aso_length", "oligo_length", "chemistry_length", "length_range", "lengths",
                 "min_length", "max_length", "length_min", "length_max", "requested_lengths",
                 "oligo_length_range", "min_length_nt", "max_length_nt")


def length_constraint(goal, program, chemistry):
    """Consult original scoped input and its recorded requirements, never a generated summary."""
    profiles = goal.get("chemistry_profiles") or {}
    original = {**goal, "chemistry": profiles.get("goal_chemistry_input", goal.get("chemistry"))}
    for scope in (original, program):
        if scope.get("chemistry_policy") == "leave_unspecified":
            return "chemistry_deferred"
        for block in (scope, *(scope.get(k) for k in (
                "constraints", "parameter_constraints", "sequence_constraints", "candidate_parameters"))):
            if not isinstance(block, dict):
                continue
            if any(block.get(key) not in (None, "", []) for key in LENGTH_FIELDS):
                return "requested_length"
            configured = block.get("chemistry")
            if isinstance(configured, dict):
                configured = configured.get("recommendation") or configured
                if any(configured.get(key) not in (None, "", []) for key in LENGTH_FIELDS):
                    return "configured_length"
                if configured.get("linkage_specification") or configured.get("linkages"):
                    return "configured_architecture"
                configured = configured.get("CHEMISTRY") or configured.get("profile") or configured.get("chemistry")
            if gapmer_architecture(chemistry_label(configured)):
                return "configured_architecture"
    fields = {r.get("field") for r in chemistry.get("chemical_requirements", [])}
    if "length" in fields:
        return "requested_length"
    if {"wing_5prime", "dna_gap", "wing_3prime"} <= fields and gapmer_architecture(
            chemistry_label((chemistry.get("recommendation") or {}).get("CHEMISTRY"))):
        return "configured_architecture"
    return None


def _alternative_chemistry(baseline, difference, modality):
    config = baseline["recommendation"]
    label = config["CHEMISTRY"]
    length = config["length"] + difference
    architecture = gapmer_architecture(label)
    if architecture:
        wing_shift = difference // 2
        if min(architecture.wing_5prime, architecture.wing_3prime) + wing_shift < 1:
            return None
        label = GapmerArchitecture(architecture.wing_5prime + wing_shift, architecture.dna_gap,
                                   architecture.wing_3prime + wing_shift, architecture.wing_chemistry).label
    elif label not in STERIC_SUGARS:
        return None
    if length < 2:
        return None
    # Keep the backbone, sugar, gap and explicit requirements of the native baseline.
    # A previous review of a different physical architecture does not attest this one.
    alternative = {**config, **chemistry_components(label), "CHEMISTRY": label, "length": length,
                   "linkage_specification": (None if label == "steric-pmo" else require_linkage_specification(length)),
                   "rationale": f"{length}-nt {label} within the same chemistry family for binding-evidence review."}
    payload = {"source": "reference_length_comparison", "recommendation": alternative}
    requirements = baseline.get("chemical_requirements") or []
    if (chemistry_contract_errors(payload, length, native_modality=modality, native_design=True)
            or requirement_configuration_errors(requirements, alternative)):
        return None
    if requirements:
        payload["chemical_requirements"] = deepcopy(requirements)
    return payload


def _reference_for_job(goal, program, job, modality, catalog, primary, runtime):
    from .pipeline_tools import _resolve_gapmer_job_iso_label
    if modality == "gapmer":
        label = _resolve_gapmer_job_iso_label(job=job, structured_goal=goal, isoform_transcripts=catalog,
                                              fallback_iso_label=primary, runtime=runtime)
        reference = resolved_reference(goal, catalog.get(label))
        if not reference:
            return None
        expected = {reference.transcript, reference.transcript.split(".")[0]}
        if any(tx and tx not in expected for tx in (program.get("transcript_id"), job.get("transcript_id"))):
            return None
        if reference.gene == "MAPT" and (program.get("intent") or goal.get("intent")) != "knockdown":
            return None
        sequences = runtime._build_isoform_cdna_sequences({label: catalog[label]}, "human")
        if exact_cdna(reference, sequences.get(label)):
            return reference
        return None
    named = [job.get("isoform_label"), (job.get("selection_meta") or {}).get("isoform_label"),
             program.get("isoform_label"), program.get("transcript_id"), job.get("transcript_id")]
    references = {ref for label, entry in catalog.items() if (ref := resolved_reference(goal, entry))
                  and all(not name or name in (label, ref.transcript, ref.transcript.split(".")[0])
                          for name in named)}
    return next((ref for ref in references if genomic_reference_matches(ref, job)), None)


def prepare_length_jobs(goal, final, modality, flags, runtime, *, catalog=None, primary=None):
    """Re-derive jobs from the resolved physical inputs, preserving the original panel scope."""
    from .pipeline_tools import (_assign_job_chemistry, _design_job_is_skipped, _design_program_for_job,
                                 _get_design_jobs, _cross_species_required)
    jobs = _get_design_jobs(final, modality)
    enabled = flags.get("length_selection") == POLICY
    # Saved comparisons can be regenerated on a stage retry. A pre-feature run
    # never acquires new jobs merely because its report or pipeline is resumed.
    if not enabled and not any(job.get("length_selection") for job in jobs):
        return
    originals = [job for job in jobs if not (job.get("length_selection") or {}).get("alternative")]
    job_ids = {job["job_id"] for job in originals}
    catalog = catalog if catalog is not None else goal.get("isoform_transcripts") or {}
    planned = []
    for job in originals:
        job.pop("length_selection", None)
        planned.append(job)
        program = _design_program_for_job(goal, modality, job)
        baseline = job.get("chemistry") or {}
        if not enabled or not program or _design_job_is_skipped(job) or not baseline.get("recommendation"):
            continue
        constraint = length_constraint(goal, program, baseline)
        if constraint:
            job["length_selection"] = {"source": constraint}
            continue
        job["length_selection"] = {"source": "chemistry_baseline"}
        if (flags.get("skip_shortlist") or _cross_species_required(None, goal) or not isinstance(catalog, dict)
                or any(goal.get(k) for k in ("patient_variant", "patient_reference"))):
            continue
        try:
            reference = _reference_for_job(goal, program, job, modality, catalog, primary, runtime)
        except (OSError, ValueError, KeyError):
            # Lack of reference evidence disables this optional comparison.
            reference = None
        if not reference:
            continue
        baseline_length = baseline["recommendation"].get("length")
        if type(baseline_length) is not int:
            continue
        family = []
        for difference in (-2, 2):
            chemistry = _alternative_chemistry(baseline, difference, modality)
            if not chemistry:
                continue
            length = chemistry["recommendation"]["length"]
            variant_id = f"{job['job_id']}__length_{length}"
            if variant_id in job_ids:
                continue
            sibling = deepcopy(job)
            sibling.update(job_id=variant_id, output_dir=str(Path(job["output_dir"]).with_name(variant_id)))
            _assign_job_chemistry(sibling, chemistry)
            family.append(sibling)
            job_ids.add(variant_id)
        if family:
            lengths = sorted([baseline_length, *(sibling["chemistry_length"] for sibling in family)])
            for member in [job, *family]:
                member["length_selection"] = {
                    "source": "binding_evidence_comparison", "policy": POLICY,
                    "gene": reference.gene, "reference": reference.transcript, "parent_job_id": job["job_id"],
                    "baseline_nt": baseline_length, "lengths_nt": lengths, "alternative": member is not job,
                }
            planned.extend(family)
    removed = {job["job_id"] for job in jobs} - {job["job_id"] for job in planned}
    for container in (goal, final):
        results = container.get(f"{modality}_tiling_results_by_job") or {}
        for job_id in removed:
            results.pop(job_id, None)
    key = f"{modality}_design_jobs"
    final[key] = planned
    goal[key] = planned
