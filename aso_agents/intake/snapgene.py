"""Read submitted files and map their isoform labels and reference context."""

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import catalog as reference_sequences, services
from .normalization import _coerce_positive_int
from agents import Agent, Runner
from aso_agents.annotation_catalog import catalog_path
from aso_agents.goal_values import parse_bool as _coerce_bool
from aso_agents.model_defaults import DEFAULT_SMALL_MODEL
from aso_agents.run_layout import canonical_run_path
from aso_agents.snapgene_ingestion import (
    ingest_snapgene_file, _write_patient_reference, _write_patient_vcf,
)
from aso_agents.species_config import normalize_species


SNAPGENE_EXTENSIONS = (".dna", ".gb", ".gbk", ".genbank", ".snapgene")
SNAPGENE_PATH_PATTERN = re.compile(
    r"([A-Za-z]:)?[^\s\"']+\.(?:dna|gbk|genbank|gb|snapgene)",
    re.IGNORECASE,
)
snapgene_isoform_mapper_agent = Agent(
    name="SnapGene Isoform Mapper",
    instructions=(
        "Map each SnapGene file to the isoform label it represents.\n"
        "Input JSON: {user_request, isoform_objectives:[{isoform_label, desired_abundance, rationale}], snapgene_paths}\n"
        "Rules:\n"
        "- Assign every snapgene path to exactly one isoform_label.\n"
        "- Only use isoform_label values from isoform_objectives.\n"
        "- Prefer labels explicitly tied to the SnapGene file in the user_request.\n"
        "- Return the snapgene path string exactly as provided in the input.\n"
        "Output JSON only: {\"assignments\": [{\"path\": \"...\", \"isoform_label\": \"...\"}, ...]}.\n"
        "- If error_hint is provided, fix the output accordingly.\n"
    ),
    tools=[],
    model=DEFAULT_SMALL_MODEL,
)


def _revcomp(seq: str) -> str:
    comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(comp)[::-1]


def _resolve_snapgene_path(path_str: str) -> Optional[Path]:
    if not path_str:
        return None
    candidate = Path(path_str).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd().joinpath(candidate).resolve()
    if candidate.is_file():
        return candidate
    return None


def _detect_snapgene_paths(*texts: str) -> List[str]:
    found: List[str] = []
    seen: Set[str] = set()
    for text in texts:
        if not text:
            continue
        quoted = [match[2] for match in re.finditer(
            r"([\"'])(.+?\.(?:dna|gbk|genbank|gb|snapgene))\1", text, re.IGNORECASE)]
        candidates = quoted + [match.group(0) for match in SNAPGENE_PATH_PATTERN.finditer(text)]
        for candidate in candidates:
            # Try the literal name first: punctuation can be part of a filename.
            # Parentheses/brackets around a prose path are not part of that path.
            resolved = (_resolve_snapgene_path(candidate)
                        or _resolve_snapgene_path(candidate.lstrip("([{<")))
            if resolved:
                path_str = str(resolved)
                if path_str not in seen:
                    seen.add(path_str)
                    found.append(path_str)
    return found


def _select_snapgene_isoform_labels_with_llm(
    user_request: str,
    snapgene_paths: List[str],
    isoform_objectives: List[Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]] = None,
    max_attempts: int = 3,
) -> Dict[str, str]:
    if not snapgene_paths or not isoform_objectives:
        return {}
    objectives: List[Dict[str, Any]] = []
    valid_labels: Set[str] = set()
    snapgene_labels: Set[str] = set()
    for obj in isoform_objectives:
        label = str(obj.get("isoform_label") or "").strip()
        if not label:
            continue
        if structured_goal and _objective_uses_snapgene(obj, structured_goal):
            snapgene_labels.add(label)
        objectives.append(
            {
                "isoform_label": label,
                "desired_abundance": obj.get("desired_abundance"),
                "rationale": obj.get("rationale"),
            }
        )
    if snapgene_labels:
        valid_labels = set(snapgene_labels)
    else:
        valid_labels = {obj.get("isoform_label") for obj in isoform_objectives if obj.get("isoform_label")}
    if not objectives:
        return {}

    error_hint = ""
    for _ in range(max_attempts):
        payload = {
            "user_request": user_request or "",
            "isoform_objectives": objectives,
            "snapgene_paths": snapgene_paths,
            "error_hint": error_hint,
        }
        try:
            result = Runner._run_sync(
                snapgene_isoform_mapper_agent,
                input=json.dumps(payload, ensure_ascii=False),
                max_steps=1,
            )
        except Exception:
            result = None

        choice = result.final_output if result is not None else None
        parsed: Optional[Dict[str, Any]] = None
        if isinstance(choice, str):
            try:
                parsed = json.loads(choice)
            except Exception:
                parsed = None
        elif isinstance(choice, dict):
            parsed = choice

        assignments = (parsed or {}).get("assignments") if isinstance(parsed, dict) else None
        if not isinstance(assignments, list):
            error_hint = "Return JSON with assignments: list of {path, isoform_label}."
            continue

        mapping: Dict[str, str] = {}
        for item in assignments:
            if not isinstance(item, dict):
                continue
            path = item.get("path")
            label = item.get("isoform_label")
            if isinstance(path, str) and path in snapgene_paths and isinstance(label, str) and label in valid_labels:
                mapping[path] = label
        if len(mapping) == len(snapgene_paths):
            return mapping
        error_hint = "Each snapgene path must be assigned to a valid isoform_label from isoform_objectives."
    return {}


def _objective_uses_snapgene(objective: Dict[str, Any], structured_goal: Dict[str, Any]) -> bool:
    label = str(objective.get("isoform_label") or "").strip().lower()
    if "snapgene" in label or "snap gene" in label:
        return True
    if (objective.get("snapgene_path") or objective.get("source") == "snapgene"
            or (objective.get("artifact_ref_path") and not catalog_path(objective, structured_goal))):
        return True
    preseeded = structured_goal.get("preseeded_isoform_transcripts") or {}
    entry = preseeded.get(objective.get("isoform_label"))
    if isinstance(entry, dict):
        metadata = entry.get("metadata") or {}
        if str(metadata.get("source") or "").lower() == "snapgene":
            return True
    return False


def _normalize_snapgene_objective_labels(
    structured_goal: Dict[str, Any],
    snapgene_paths: List[str],
) -> Dict[str, str]:
    """Replace isoform labels that are raw snapgene paths with stable SnapGene labels."""
    if not isinstance(structured_goal, dict):
        return {}
    objectives = structured_goal.get("splice_isoform_objectives")
    if not isinstance(objectives, list) or not objectives:
        return {}
    path_set = {str(p) for p in snapgene_paths if p}
    if not path_set:
        return {}

    existing_labels: Set[str] = set()
    for obj in objectives:
        if isinstance(obj, dict):
            label = str(obj.get("isoform_label") or "").strip()
            if label:
                existing_labels.add(label)

    name_map: Dict[str, str] = {}
    stem_map: Dict[str, str] = {}
    for p in path_set:
        try:
            name_map.setdefault(Path(p).name, p)
            stem_map.setdefault(Path(p).stem, p)
        except Exception:
            continue

    def _strip_snapgene_prefix(raw: str) -> Optional[str]:
        if not raw:
            return None
        lowered = raw.strip().lower()
        if lowered.startswith("snapgene:") or lowered.startswith("snap gene:"):
            return raw.split(":", 1)[1].strip() or None
        return None

    def _resolve_path_from_label(label: str) -> Optional[str]:
        if not label:
            return None
        if label in path_set:
            return label
        maybe = _strip_snapgene_prefix(label)
        if maybe:
            if maybe in path_set:
                return maybe
            try:
                maybe_norm = str(Path(maybe).expanduser())
            except Exception:
                maybe_norm = maybe
            if maybe_norm in path_set:
                return maybe_norm
            try:
                maybe_name = Path(maybe).name
                maybe_stem = Path(maybe).stem
            except Exception:
                maybe_name = None
                maybe_stem = None
            if maybe_name and maybe_name in name_map:
                return name_map[maybe_name]
            if maybe_stem and maybe_stem in stem_map:
                return stem_map[maybe_stem]
        return None

    path_label_map: Dict[str, str] = {}
    for obj in objectives:
        if not isinstance(obj, dict):
            continue
        label = str(obj.get("isoform_label") or "").strip()
        resolved_path = _resolve_path_from_label(label)
        if not label or not resolved_path:
            continue
        filename = Path(resolved_path).name or Path(resolved_path).stem or "snapgene"
        base_label = f"SnapGene isoform ({filename})"
        new_label = base_label
        counter = 1
        while new_label in existing_labels:
            counter += 1
            new_label = f"{base_label} #{counter}"
        existing_labels.discard(label)
        existing_labels.add(new_label)
        obj["isoform_label"] = new_label
        path_label_map[resolved_path] = new_label

    if path_label_map:
        hints = structured_goal.get("site_direction_hints")
        if isinstance(hints, list):
            for hint in hints:
                if not isinstance(hint, dict):
                    continue
                label = str(hint.get("isoform_label") or "").strip()
                resolved = _resolve_path_from_label(label)
                if resolved and resolved in path_label_map:
                    hint["isoform_label"] = path_label_map[resolved]
        targets = structured_goal.get("explicit_splice_targets")
        if isinstance(targets, list):
            for target in targets:
                if not isinstance(target, dict):
                    continue
                label = str(target.get("isoform_label") or "").strip()
                resolved = _resolve_path_from_label(label)
                if resolved and resolved in path_label_map:
                    target["isoform_label"] = path_label_map[resolved]

    return path_label_map


def _snapgene_patient_reference_requested(structured_goal: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    if structured_goal.get("use_supplied_sequence_variants") is True:
        return True
    if isinstance(structured_goal.get("patient_variant"), dict):
        return True
    patient_variants = structured_goal.get("patient_variants")
    if isinstance(patient_variants, list) and patient_variants:
        return True
    patient_reference_cfg = structured_goal.get("patient_reference")
    if isinstance(patient_reference_cfg, dict):
        if patient_reference_cfg.get("fasta_path") or patient_reference_cfg.get("vcf_path"):
            return True
        if any(
            _coerce_bool(patient_reference_cfg.get(key))
            for key in (
                "build_from_snapgene",
                "generate_from_snapgene",
                "use_snapgene_variants",
            )
        ):
            return True
    return any(
        _coerce_bool(structured_goal.get(key))
        for key in (
            "build_patient_reference",
            "generate_patient_reference",
            "patient_reference_from_snapgene",
            "snapgene_patient_reference",
        )
    )


def _apply_patient_reference_from_snapgene_annotations(
    structured_goal: Optional[Dict[str, Any]],
    final_payload: Optional[Dict[str, Any]],
    run_dir: str,
    annotations: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(structured_goal, dict) or not run_dir:
        return None
    if structured_goal.get("patient_reference"):
        return structured_goal.get("patient_reference")

    variant_map: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}
    reference_path: Optional[Path] = None
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        ref_path = annotation.get("reference_fasta_path")
        if reference_path is None and isinstance(ref_path, str) and ref_path:
            candidate = Path(ref_path).expanduser()
            if candidate.exists():
                reference_path = candidate
        for variant in annotation.get("patient_variants") or []:
            if not isinstance(variant, dict):
                continue
            chrom = str(variant.get("chrom") or "").strip()
            pos = _coerce_positive_int(variant.get("pos"))
            ref = str(variant.get("ref") or "").strip().upper()
            alt = str(variant.get("alt") or "").strip().upper()
            if not chrom or pos is None or not ref or not alt:
                continue
            variant_map[(chrom, int(pos), ref, alt)] = {
                "chrom": chrom,
                "pos": int(pos),
                "ref": ref,
                "alt": alt,
            }

    if not variant_map:
        return None

    if reference_path is None or not reference_path.exists():
        species_key = normalize_species(structured_goal.get("species"))
        reference_path = Path(services.get_species_config(species_key).genome_fasta)
        if not reference_path.exists():
            return None

    patient_base_dir = canonical_run_path(run_dir, "patient_reference")
    aggregated_vcf_path = patient_base_dir / "patient_variants.vcf"
    aggregated_fasta_path = patient_base_dir / "patient_reference.fa"
    patient_base_dir.mkdir(parents=True, exist_ok=True)

    from aso_agents.snapgene_ingestion import merge_substitution_variants
    variant_list = merge_substitution_variants(list(variant_map.values()))
    sample_name = str(structured_goal.get("gene_symbol") or "patient")
    _write_patient_vcf(variant_list, reference_path, aggregated_vcf_path, sample_name=sample_name)

    if not _snapgene_patient_reference_requested(structured_goal):
        variant_evidence = {
            "vcf_path": str(aggregated_vcf_path),
            "reference_fasta_path": str(reference_path),
            "variant_count": len(variant_list),
            "patient_reference_fasta_generated": False,
            "note": (
                "SnapGene-derived sequence differences were recorded as variant evidence; "
                "no whole-genome patient FASTA was generated because the request did not "
                "explicitly ask for a patient-specific reference."
            ),
        }
        structured_goal["snapgene_variant_evidence"] = variant_evidence
        if isinstance(final_payload, dict):
            final_payload["snapgene_variant_evidence"] = deepcopy(variant_evidence)
        for annotation in annotations:
            if not isinstance(annotation, dict):
                continue
            annotation["snapgene_variant_evidence"] = deepcopy(variant_evidence)
        return None

    _write_patient_reference(reference_path, variant_list, aggregated_fasta_path, sample_name=sample_name)

    patient_reference = {
        "vcf_path": str(aggregated_vcf_path),
        "fasta_path": str(aggregated_fasta_path),
        "variant_count": len(variant_list),
        "matches_reference": False,
    }
    structured_goal["patient_reference"] = patient_reference
    structured_goal["patient_reference_combined"] = patient_reference
    if isinstance(final_payload, dict):
        final_payload["patient_reference"] = patient_reference
        final_payload["patient_reference_combined"] = patient_reference
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        annotation["patient_reference"] = patient_reference
        annotation["patient_reference_combined"] = patient_reference
    return patient_reference


def _prepare_snapgene_objectives(
    structured_goal: Optional[Dict[str, Any]],
    final_payload: Optional[Dict[str, Any]],
    run_dir: str = "",
    *,
    user_request: Optional[str] = None,
) -> Dict[str, Any]:
    if not isinstance(structured_goal, dict):
        return {}

    from aso_agents.isoform_outcome_contract import complete_isoform_outcomes
    complete_isoform_outcomes(structured_goal)

    raw_objectives = structured_goal.get("splice_isoform_objectives")
    isoform_objectives = raw_objectives if isinstance(raw_objectives, list) else []
    detected_texts: List[str] = []
    if isinstance(user_request, str) and user_request.strip():
        detected_texts.append(user_request)
    snapgene_path_value = str(structured_goal.get("snapgene_path") or "").strip()
    if snapgene_path_value:
        detected_texts.append(snapgene_path_value)
    for objective in isoform_objectives:
        if not isinstance(objective, dict):
            continue
        for key in ("isoform_label", "snapgene_path", "artifact_ref_path", "rationale"):
            text = str(objective.get(key) or "").strip()
            if text:
                detected_texts.append(text)
    detected_paths = _detect_snapgene_paths(*detected_texts)
    snapgene_paths = []
    # Typed paths survive spaces and punctuation, and cannot silently disappear
    # because a prose path detector fails. Format does not assign biological role.
    declared_paths = [ref.get("path") for ref in structured_goal.get("artifact_refs") or []
                      if isinstance(ref, dict)]
    declared_paths += [obj.get(key) for obj in isoform_objectives if isinstance(obj, dict)
                       for key in ("artifact_ref_path", "snapgene_path")]
    if snapgene_path_value:
        declared_paths.insert(0, snapgene_path_value)
    for path in declared_paths:
        if not isinstance(path, str) or Path(path).suffix.lower() not in SNAPGENE_EXTENSIONS:
            continue
        resolved = _resolve_snapgene_path(path)
        if resolved is None:
            raise ValueError("supplied_isoform_reference_unavailable: " + path)
        if str(resolved) not in snapgene_paths:
            snapgene_paths.append(str(resolved))
    snapgene_paths.extend(path for path in detected_paths if path not in snapgene_paths)
    if not snapgene_paths:
        return {}

    if snapgene_path_value:
        resolved_primary = _resolve_snapgene_path(snapgene_path_value)
        if resolved_primary:
            resolved_text = str(resolved_primary)
            if resolved_text not in snapgene_paths:
                snapgene_paths.insert(0, resolved_text)

    from aso_agents.supplied_reference_identity import canonical_supplied_paths, single_declared_reference
    snapgene_paths = canonical_supplied_paths(snapgene_paths, structured_goal)
    path_label_map = _normalize_snapgene_objective_labels(structured_goal, snapgene_paths)
    for objective in isoform_objectives:
        if not isinstance(objective, dict):
            continue
        path_value = objective.get("artifact_ref_path") or objective.get("snapgene_path")
        if not path_value:
            continue
        resolved = _resolve_snapgene_path(path_value)
        label = str(objective.get("isoform_label") or "").strip()
        if resolved and label:
            path = str(resolved)
            if path in path_label_map and path_label_map[path] != label:
                raise ValueError("supplied_isoform_reference_ambiguous: " + path)
            path_label_map[path] = label
    declared_reference = single_declared_reference(structured_goal)
    # A named desired splice product is an outcome, not a label for the input
    # template. Explicit objective/file bindings above take precedence; otherwise
    # bind the sole file to the sole typed reference and verify that identity.
    if len(snapgene_paths) == 1 and declared_reference and not path_label_map:
        path_label_map[snapgene_paths[0]] = declared_reference
    unresolved_paths = [path for path in snapgene_paths if path not in path_label_map]
    if unresolved_paths and isoform_objectives:
        llm_mapping = _select_snapgene_isoform_labels_with_llm(
            user_request or "",
            unresolved_paths,
            isoform_objectives,
            structured_goal,
        )
        if isinstance(llm_mapping, dict):
            for path, label in llm_mapping.items():
                if path not in path_label_map and isinstance(label, str) and label.strip():
                    path_label_map[path] = label.strip()

    reverse_label_map: Dict[str, str] = {}
    for path, label in path_label_map.items():
        if isinstance(label, str) and label.strip():
            if label in reverse_label_map and reverse_label_map[label] != path:
                raise ValueError("supplied_isoform_reference_ambiguous: " + label)
            reverse_label_map[label] = path

    for target in structured_goal.get("evaluation_targets") or []:
        if not isinstance(target, dict):
            continue
        path = target.get("artifact_ref_path") or target.get("isoform_label")
        if not isinstance(path, str):
            continue
        resolved = _resolve_snapgene_path(path)
        if resolved and str(resolved) in path_label_map:
            target["isoform_label"] = path_label_map[str(resolved)]

    for objective in isoform_objectives:
        if not isinstance(objective, dict):
            continue
        label = str(objective.get("isoform_label") or "").strip()
        mapped_path = reverse_label_map.get(label)
        if mapped_path:
            objective["source"] = "snapgene"
            objective["snapgene_path"] = mapped_path

    if isinstance(final_payload, dict) and isoform_objectives:
        final_payload["splice_isoform_objectives"] = deepcopy(isoform_objectives)

    preseeded = structured_goal.get("preseeded_isoform_transcripts")
    if not isinstance(preseeded, dict):
        preseeded = {}
    else:
        preseeded = deepcopy(preseeded)

    existing_annotations_raw = structured_goal.get("snapgene_annotations")
    existing_annotations: Dict[str, Dict[str, Any]] = {}
    if isinstance(existing_annotations_raw, dict):
        for label, annotation in existing_annotations_raw.items():
            if isinstance(annotation, dict):
                existing_annotations[str(label)] = deepcopy(annotation)
    existing_single = structured_goal.get("snapgene_annotation")
    if isinstance(existing_single, dict):
        single_label = str(existing_single.get("snapgene_label") or "").strip()
        if single_label:
            existing_annotations.setdefault(single_label, deepcopy(existing_single))

    prepared_annotations: Dict[str, Dict[str, Any]] = {}
    expected_chroms = reference_sequences._collect_expected_chroms(structured_goal)
    expected_strand = reference_sequences._collect_expected_strand(structured_goal)
    species_key = normalize_species(structured_goal.get("species"))
    patient_reference_fasta = reference_sequences._resolve_patient_reference_fasta(structured_goal)
    # Discover differences independently of the decision to apply them. A default
    # false intake flag must not hide a supplied non-reference background.
    derive_patient_variants = True
    resolution_notes = final_payload.setdefault("isoform_resolution_notes", {}) if isinstance(final_payload, dict) else {}
    snapgene_errors: Dict[str, str] = {}

    for path in snapgene_paths:
        label = path_label_map.get(path)
        if not label:
            snapgene_errors[path] = "snapgene_label_unresolved"
            continue

        from aso_agents.supplied_reference_role import artifact_sha256
        input_sha256 = artifact_sha256(path)
        annotation = existing_annotations.get(label)
        if (not isinstance(annotation, dict) or str(annotation.get("snapgene_path") or "") != path
                or not annotation.get("variant_derivation_attempted")
                or annotation.get("input_file_sha256") != input_sha256):
            try:
                annotation = ingest_snapgene_file(
                    path,
                    gene_symbol=str(structured_goal.get("gene_symbol") or "").strip() or None,
                    expected_chroms=expected_chroms or None,
                    expected_strand=expected_strand,
                    reference_fasta_path=patient_reference_fasta,
                    species=species_key,
                    derive_patient_variants=derive_patient_variants,
                )
            except Exception as exc:
                snapgene_errors[path] = f"snapgene_ingest_failed: {exc}"
                continue
        annotation = deepcopy(annotation)
        annotation["input_file_sha256"] = input_sha256
        annotation["snapgene_label"] = label
        references = {obj.get("transcript_id") for obj in isoform_objectives
                      if isinstance(obj, dict) and obj.get("isoform_label") == label and obj.get("transcript_id")}
        if len(snapgene_paths) == 1 and declared_reference and label == declared_reference:
            references.add(declared_reference)
        if len(references) == 1:
            annotation["declared_reference"] = next(iter(references))
        prepared_annotations[label] = annotation

        transcript_entry = reference_sequences._build_snapgene_transcript_entry(annotation, label)
        if not isinstance(transcript_entry, dict):
            snapgene_errors[path] = "snapgene_transcript_entry_missing"
            continue
        preseeded[label] = transcript_entry

    if snapgene_errors:
        structured_goal["snapgene_resolution_errors"] = dict(snapgene_errors)
        if isinstance(final_payload, dict):
            final_payload["snapgene_resolution_errors"] = dict(snapgene_errors)
        raise ValueError("supplied_isoform_reference_unresolved: " + json.dumps(snapgene_errors, sort_keys=True))

    structured_goal.pop("snapgene_resolution_errors", None)
    if isinstance(final_payload, dict):
        final_payload.pop("snapgene_resolution_errors", None)

    if preseeded:
        structured_goal["preseeded_isoform_transcripts"] = deepcopy(preseeded)
        if isinstance(final_payload, dict):
            final_payload["preseeded_isoform_transcripts"] = deepcopy(preseeded)
        if isinstance(resolution_notes, dict):
            resolution_notes["preseeded_isoforms"] = sorted(preseeded.keys())

    if prepared_annotations:
        annotations_payload = deepcopy(prepared_annotations)
        structured_goal["snapgene_annotations"] = annotations_payload
        if isinstance(final_payload, dict):
            final_payload["snapgene_annotations"] = deepcopy(annotations_payload)
        if len(annotations_payload) == 1:
            only_label, only_annotation = next(iter(annotations_payload.items()))
            structured_goal["snapgene_annotation"] = deepcopy(only_annotation)
            structured_goal["snapgene_label"] = only_label
            if isinstance(final_payload, dict):
                final_payload["snapgene_annotation"] = deepcopy(only_annotation)
                final_payload["snapgene_label"] = only_label
        from aso_agents.supplied_reference_role import role_question, resolved_roles
        if _snapgene_patient_reference_requested(structured_goal):
            structured_goal["use_supplied_sequence_variants"] = True
        question = role_question(structured_goal, list(prepared_annotations.values()), user_request or "")
        roles = resolved_roles(structured_goal, list(prepared_annotations.values()), user_request or "")
        background_annotations = [annotation for annotation in prepared_annotations.values()
                                  if roles.get(str(Path(annotation["snapgene_path"]).resolve())) == "design_background"]
        if isinstance(final_payload, dict):
            final_payload["pending_supplied_reference_roles"] = deepcopy(structured_goal["pending_supplied_reference_roles"])
        if run_dir and background_annotations and not question:
            structured_goal["use_supplied_sequence_variants"] = True
            _apply_patient_reference_from_snapgene_annotations(
                structured_goal,
                final_payload,
                run_dir,
                background_annotations,
            )

    return {
        "snapgene_paths": snapgene_paths,
        "snapgene_labels": sorted(prepared_annotations.keys()),
        "preseeded_isoforms": sorted(preseeded.keys()),
        "errors": snapgene_errors,
        "clarification_request": question if prepared_annotations else None,
    }
