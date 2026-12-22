"""Apply requested inclusion or exclusion strategy and prepare regions."""

import json
import re
from copy import deepcopy
from pathlib import Path
from pyfaidx import Fasta
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    constraints as constraint_rules, services, snapgene, strategy_report,
    transcript_choice as reference_choice,
)
from .normalization import _coerce_positive_int, _normalize_splice_objective_scope
from aso_agents.goal_contract import canonical_gapmer_programs_exclude_splicing
from aso_agents.goal_values import (
    has_splice_objective_signal as _has_splice_objective_signal, parse_bool as _coerce_bool,
)
from aso_agents.llm_provider import get_provider_config
from aso_agents.preservation_context import preserved_catalog_labels
from aso_agents.ranking_contracts import gapmer_selection_key, gapmer_selection_order
from aso_agents.species_config import normalize_species
from aso_agents.transcript_choice import (
    automatic_choice_record, automatic_reference, choice_text, cross_reference_matches, default_basis,
    existing_choice, genomic_span, locked_accession, provisional_listing_match,
    RequestedTranscriptUnavailable, rule_choice, structure_matches_choice,
)
from aso_agents.transcript_chooser_agent import EnsemblServiceError, _transcript_reference_identity
from aso_agents.transcript_metadata import reference_annotation_flags, resolved_transcript_metadata


def _ensure_knockdown_splice_strategy(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    *,
    user_request: Optional[str] = None,
) -> Dict[str, Any]:
    """Ensure splice-routing metadata exists for steric splice-switching knockdown requests."""
    from . import splice_plan as splice_planning
    if not isinstance(structured_goal, dict) or not isinstance(final_payload, dict):
        return {}
    if (structured_goal.get("intent") or "").strip().lower() != "knockdown":
        return {}
    if not _coerce_bool(structured_goal.get("run_splice_router")):
        return {}

    result: Dict[str, Any] = {}

    gene_wide = structured_goal.get("gene_wide_exons")
    if not isinstance(gene_wide, dict) or not isinstance(gene_wide.get("exons"), list) or not gene_wide.get("exons"):
        try:
            gene_wide = splice_planning._compute_gene_wide_exon_rankings(structured_goal)
        except EnsemblServiceError:
            raise
        except Exception as exc:
            print(f"[warn] Failed to compute gene-wide exon rankings for knockdown splice strategy: {exc}")
            gene_wide = None
        if isinstance(gene_wide, dict) and gene_wide.get("exons"):
            structured_goal["gene_wide_exons"] = gene_wide
            final_payload["gene_wide_exons"] = gene_wide
            result["gene_wide_exons"] = gene_wide

    ptc_candidates = structured_goal.get("ptc_candidates")
    ptc_bed_rows = structured_goal.get("ptc_bed_rows")
    if not isinstance(ptc_candidates, list) or not ptc_candidates:
        canonical_ptc = None
        if isinstance(gene_wide, dict) and gene_wide.get("exons"):
            try:
                canonical_ptc = splice_planning._build_canonical_ptc_candidates(structured_goal, gene_wide)
            except EnsemblServiceError:
                raise
            except Exception as exc:
                print(f"[warn] Failed to build canonical PTC candidates: {exc}")
                canonical_ptc = None

        selected_ptc = None
        if isinstance(canonical_ptc, dict) and canonical_ptc.get("ptc_candidates"):
            selected_ptc = canonical_ptc
            structured_goal["ptc_candidate_source"] = "canonical"
            final_payload["ptc_candidate_source"] = "canonical"
            result["ptc_candidate_source"] = "canonical"
        elif isinstance(gene_wide, dict) and gene_wide.get("ptc_candidates"):
            selected_ptc = {
                "ptc_candidates": deepcopy(gene_wide.get("ptc_candidates") or []),
                "ptc_bed_rows": deepcopy(gene_wide.get("ptc_bed_rows") or []),
            }
            structured_goal["ptc_candidate_source"] = "gene_wide"
            final_payload["ptc_candidate_source"] = "gene_wide"
            result["ptc_candidate_source"] = "gene_wide"

        if isinstance(selected_ptc, dict):
            ptc_candidates = selected_ptc.get("ptc_candidates") or []
            ptc_bed_rows = selected_ptc.get("ptc_bed_rows") or []
            if ptc_candidates:
                structured_goal["ptc_candidates"] = deepcopy(ptc_candidates)
                final_payload["ptc_candidates"] = deepcopy(ptc_candidates)
                result["ptc_candidates"] = deepcopy(ptc_candidates)
            if ptc_bed_rows:
                structured_goal["ptc_bed_rows"] = deepcopy(ptc_bed_rows)
                final_payload["ptc_bed_rows"] = deepcopy(ptc_bed_rows)
                result["ptc_bed_rows"] = deepcopy(ptc_bed_rows)
            if canonical_ptc and selected_ptc is canonical_ptc:
                for key in ("chrom_hint", "strand_hint", "canonical_transcript_id"):
                    value = canonical_ptc.get(key)
                    if value is not None:
                        structured_goal[key] = value
                        final_payload[key] = value
                        result[key] = value

    ensured = splice_planning._ensure_ptc_splice_plan(structured_goal, final_payload, user_request=user_request)
    if not ensured:
        return result

    for key in (
        "splice_isoform_objectives",
        "site_direction_hints",
        "ptc_isoform_transcripts",
        "splice_site_plan",
        "splice_site_comparisons",
        "steric_regions",
        "splice_strategy_analysis",
        "splice_strategy_analysis_error",
    ):
        value = structured_goal.get(key)
        if value is not None:
            result[key] = deepcopy(value)
    return result


def _load_genome_fasta(species: str) -> Optional[Fasta]:
    try:
        fasta_path = services.get_species_config(species).genome_fasta
        return Fasta(fasta_path, rebuild=False, one_based_attributes=True)
    except Exception as exc:
        print(f"[warn] Failed to load genome FASTA: {exc}")
        return None


def _simulate_ptc_after_skipping(
    transcript: Dict[str, Any],
    genome: Optional[Fasta],
    *,
    exon_keys: Optional[Set[Tuple[str, str, int, int]]] = None,
) -> Dict[Tuple[str, str, int, int], Dict[str, Any]]:
    """Compute conditional sequence consequences with explicit reference coordinates."""
    from aso_agents.exon_skip_consequences import simulate_exon_skips
    return simulate_exon_skips(transcript, genome, exon_keys)


def _typed_splice_effect(value: Any) -> str:
    """Read the canonical outcome enum; biological prose is interpreted at intake."""
    return value if isinstance(value, str) and value in {"skipping", "inclusion"} else ""


def _splice_effect_from_objective(objective: Dict[str, Any]) -> str:
    if not isinstance(objective, dict):
        return ""
    return _typed_splice_effect(objective.get("desired_effect")) or _typed_splice_effect(objective.get("desired_splice_effect"))


def _splice_objective_has_concrete_isoform_scope(objective: Dict[str, Any]) -> bool:
    if not isinstance(objective, dict):
        return False
    scope = _normalize_splice_objective_scope(objective.get("objective_scope"))
    if scope in {"aggregate_class", "default_exon_context"}:
        return False
    for field in (
        "isoform_label",
        "transcript_label",
        "transcript_id",
        "target_transcript_id",
        "ensembl_transcript_id",
        "transcript",
        "reference_accession",
        "snapgene_path",
    ):
        if str(objective.get(field) or "").strip():
            return True
    return snapgene._objective_uses_snapgene(objective, {})


def _default_splice_effect_for_placeholder_check(structured_goal: Dict[str, Any]) -> str:
    if not isinstance(structured_goal, dict):
        return ""
    goal_effect = _typed_splice_effect(structured_goal.get("desired_effect"))
    if goal_effect:
        return goal_effect
    raw_programs = structured_goal.get("design_programs")
    if isinstance(raw_programs, list):
        for program in raw_programs:
            if not isinstance(program, dict):
                continue
            effect = _typed_splice_effect(program.get("desired_effect"))
            if effect:
                return effect
    return ""


def _splice_objective_is_exon_only_placeholder(
    objective: Dict[str, Any],
    *,
    default_effect: str = "",
) -> bool:
    if not isinstance(objective, dict):
        return False
    scope = _normalize_splice_objective_scope(objective.get("objective_scope"))
    if scope == "aggregate_class":
        return False
    if _splice_objective_has_concrete_isoform_scope(objective):
        return False
    exon_labels: List[int] = []
    for field in ("exon_labels", "exon_label"):
        exon_labels.extend(
            exon_label
            for exon_label in constraint_rules._normalize_exon_label_collection(objective.get(field))
            if exon_label not in exon_labels
        )
    if not exon_labels:
        return False
    if scope == "default_exon_context":
        return True
    return bool(_splice_effect_from_objective(objective) or default_effect)


def _splice_objectives_are_exon_only_placeholders(structured_goal: Dict[str, Any]) -> bool:
    objectives = structured_goal.get("splice_isoform_objectives") if isinstance(structured_goal, dict) else None
    if not isinstance(objectives, list) or not objectives:
        return False
    objective_dicts = [item for item in objectives if isinstance(item, dict)]
    if len(objective_dicts) != len(objectives):
        return False
    default_effect = _default_splice_effect_for_placeholder_check(structured_goal)
    return all(
        _splice_objective_is_exon_only_placeholder(item, default_effect=default_effect)
        for item in objective_dicts
    )


def _site_hints_have_concrete_isoform_scope(structured_goal: Dict[str, Any]) -> bool:
    hints = structured_goal.get("site_direction_hints") if isinstance(structured_goal, dict) else None
    if not isinstance(hints, list):
        return False
    for hint in hints:
        if not isinstance(hint, dict):
            continue
        if str(hint.get("isoform_label") or hint.get("transcript_id") or "").strip():
            return True
    return False


def _collect_splice_target_exon_effects(structured_goal: Dict[str, Any]) -> List[Tuple[int, str]]:
    if not isinstance(structured_goal, dict):
        return []

    ordered_exons: List[int] = []
    effect_by_exon: Dict[int, str] = {}
    goal_effect = _typed_splice_effect(structured_goal.get("desired_effect"))

    def _add_exon_target(exon_label: Optional[int], desired_effect: Optional[str]) -> None:
        if not isinstance(exon_label, int) or exon_label <= 0:
            return
        effect_norm = _typed_splice_effect(desired_effect)
        if effect_norm not in {"skipping", "inclusion"}:
            effect_norm = goal_effect if goal_effect in {"skipping", "inclusion"} else ""
        if exon_label not in effect_by_exon:
            ordered_exons.append(exon_label)
            effect_by_exon[exon_label] = effect_norm
        elif not effect_by_exon[exon_label] and effect_norm:
            effect_by_exon[exon_label] = effect_norm

    raw_programs = structured_goal.get("design_programs")
    intron_kinds = {"intron_retention", "intron_excision"}
    has_intron_program = isinstance(raw_programs, list) and any(
        isinstance(program, dict) and (program.get("splice_event") or {}).get("event_type") in intron_kinds
        for program in raw_programs
    )
    # When intron programs are present, aggregate exon ordinals can name their
    # flanking boundaries. They do not request exon-included/skipped isoforms.
    # Independent exon programs and explicitly supplied objectives below keep
    # their own context; ordinary legacy exon-only goals retain the fallback.
    if not has_intron_program:
        for exon_label in constraint_rules._normalize_exon_label_collection(structured_goal.get("exon_labels")):
            _add_exon_target(exon_label, structured_goal.get("desired_effect"))
        for exon_label in constraint_rules._normalize_exon_label_collection(structured_goal.get("exon_label")):
            _add_exon_target(exon_label, structured_goal.get("desired_effect"))

    if isinstance(raw_programs, list):
        for program in raw_programs:
            if not isinstance(program, dict):
                continue
            if (program.get("splice_event") or {}).get("event_type") in intron_kinds:
                continue
            intent = str(program.get("intent") or structured_goal.get("intent") or "").strip().lower()
            if intent != "splice_modulation" and not any(
                _coerce_bool(program.get(flag)) is True for flag in ("run_splice_eval", "run_splice_router")
            ):
                continue
            program_effect = program.get("desired_effect")
            for exon_label in constraint_rules._normalize_exon_label_collection(program.get("exon_labels")):
                _add_exon_target(exon_label, program_effect)
            for exon_label in constraint_rules._normalize_exon_label_collection(program.get("exon_label")):
                _add_exon_target(exon_label, program_effect)

    raw_objectives = structured_goal.get("splice_isoform_objectives")
    if isinstance(raw_objectives, list):
        for objective in raw_objectives:
            if not isinstance(objective, dict):
                continue
            objective_effect = _splice_effect_from_objective(objective)
            for exon_label in constraint_rules._normalize_exon_label_collection(objective.get("exon_labels")):
                _add_exon_target(exon_label, objective_effect)
            for exon_label in constraint_rules._normalize_exon_label_collection(objective.get("exon_label")):
                _add_exon_target(exon_label, objective_effect)

    return [(exon_label, effect_by_exon.get(exon_label, "")) for exon_label in ordered_exons]


def _default_splice_objective_pair(
    gene: str,
    exon_label: int,
    desired_effect: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    inclusion_label = f"{gene} full-length (exon {exon_label} included)"
    skipped_label = f"{gene} Δ{exon_label} (exon {exon_label} skipped)"

    if desired_effect == "skipping":
        inclusion_abundance = "decrease"
        skipped_abundance = "increase"
        inclusion_role = "context"
        skipped_role = "context"
        inclusion_rationale = f"Reduce exon {exon_label} inclusion to enable skipping."
        skipped_rationale = f"Promote the exon {exon_label}-skipped isoform."
    elif desired_effect == "inclusion":
        inclusion_abundance = "increase"
        skipped_abundance = "decrease"
        inclusion_role = "context"
        skipped_role = "context"
        inclusion_rationale = f"Increase exon {exon_label} inclusion."
        skipped_rationale = f"Suppress the exon {exon_label}-skipped isoform."
    else:
        inclusion_abundance = "increase"
        skipped_abundance = "decrease"
        inclusion_role = "context"
        skipped_role = "context"
        inclusion_rationale = f"Modulate exon {exon_label} inclusion."
        skipped_rationale = f"Limit the exon {exon_label}-skipped isoform."

    return (
        {
            "isoform_label": inclusion_label,
            "desired_abundance": inclusion_abundance,
            "role": inclusion_role,
            "rationale": inclusion_rationale,
        },
        {
            "isoform_label": skipped_label,
            "desired_abundance": skipped_abundance,
            "role": skipped_role,
            "rationale": skipped_rationale,
        },
    )


def _supplement_splice_context_from_exon_targets(structured_goal: Dict[str, Any]) -> None:
    if not isinstance(structured_goal, dict):
        return
    if (structured_goal.get("intent") or "").strip().lower() != "splice_modulation":
        return

    gene = str(structured_goal.get("gene_symbol") or "").strip()
    if not gene:
        return

    exon_targets = _collect_splice_target_exon_effects(structured_goal)
    if not exon_targets:
        return

    objectives = (
        [deepcopy(item) for item in structured_goal.get("splice_isoform_objectives") if isinstance(item, dict)]
        if isinstance(structured_goal.get("splice_isoform_objectives"), list)
        else []
    )
    existing_objective_labels = {
        str(item.get("isoform_label") or "").strip()
        for item in objectives
        if str(item.get("isoform_label") or "").strip()
    }
    default_objective_pairs = [
        _default_splice_objective_pair(gene, exon_label, desired_effect)
        for exon_label, desired_effect in exon_targets
    ]
    default_objective_labels = {
        str(obj.get("isoform_label") or "").strip()
        for pair in default_objective_pairs
        for obj in pair
        if str(obj.get("isoform_label") or "").strip()
    }
    placeholder_only_objectives = _splice_objectives_are_exon_only_placeholders(structured_goal)
    if objectives and placeholder_only_objectives:
        structured_goal.setdefault("isoform_scope_source", "default_exon_splice_context")
        structured_goal.setdefault("focus_exons_only", True)
        return
    if objectives and not placeholder_only_objectives and not (existing_objective_labels & default_objective_labels):
        return

    hints = (
        [deepcopy(item) for item in structured_goal.get("site_direction_hints") if isinstance(item, dict)]
        if isinstance(structured_goal.get("site_direction_hints"), list)
        else []
    )
    existing_hint_keys: Set[Tuple[str, int, str]] = set()
    for hint in hints:
        isoform_label = str(hint.get("isoform_label") or "").strip()
        exon_label = hint.get("exon_label")
        desired_delta = str(hint.get("desired_delta") or "").strip().lower()
        if isoform_label and isinstance(exon_label, int) and desired_delta in {"increase", "decrease"}:
            existing_hint_keys.add((isoform_label, int(exon_label), desired_delta))

    added_objective = False
    added_hint = False
    for (exon_label, desired_effect), (inclusion_objective, skipped_objective) in zip(exon_targets, default_objective_pairs):
        inclusion_label = str(inclusion_objective["isoform_label"])

        for objective in (inclusion_objective, skipped_objective):
            objective_label = str(objective.get("isoform_label") or "").strip()
            if not objective_label or objective_label in existing_objective_labels:
                continue
            objectives.append(objective)
            existing_objective_labels.add(objective_label)
            added_objective = True

        desired_delta = ""
        if desired_effect == "skipping":
            desired_delta = "decrease"
        elif desired_effect == "inclusion":
            desired_delta = "increase"
        if desired_delta:
            hint_key = (inclusion_label, int(exon_label), desired_delta)
            if hint_key not in existing_hint_keys:
                hints.append(
                    {
                        "isoform_label": inclusion_label,
                        "site_hint": f"Exon {int(exon_label)} splice junctions ({gene} canonical transcript)",
                        "desired_delta": desired_delta,
                        "exon_label": int(exon_label),
                        "notes": "Synthesized from exon-targeted splice-modulation design context.",
                    }
                )
                existing_hint_keys.add(hint_key)
                added_hint = True

    if added_objective:
        structured_goal["splice_isoform_objectives"] = objectives
    if added_hint:
        structured_goal["site_direction_hints"] = hints
    if (added_objective or added_hint) and not str(structured_goal.get("isoform_scope_source") or "").strip():
        structured_goal["isoform_scope_source"] = "resolver_inferred"


def _seed_default_isoform_objectives(structured_goal: Dict[str, Any]) -> None:
    """Populate splice_isoform_objectives when none were provided."""
    if not isinstance(structured_goal, dict):
        return
    if structured_goal.get("splice_isoform_objectives"):
        if (
            (structured_goal.get("intent") or "").strip().lower() == "splice_modulation"
            and _splice_objectives_are_exon_only_placeholders(structured_goal)
        ):
            structured_goal.setdefault("isoform_scope_source", "default_exon_splice_context")
        return
    if (
        (structured_goal.get("intent") or "").strip().lower() == "splice_modulation"
        and _coerce_bool(structured_goal.get("focus_exons_only")) is True
        and _collect_splice_target_exon_effects(structured_goal)
        and not structured_goal.get("requested_isoform_labels")
        and not structured_goal.get("explicit_splice_targets")
    ):
        structured_goal.setdefault("isoform_scope_source", "default_exon_splice_context")
        return
    _supplement_splice_context_from_exon_targets(structured_goal)


def _should_seed_default_splice_context(structured_goal: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    # The biological objective may be knockdown while the mechanism is exon
    # skipping. An exon-only splice objective still needs transcript context;
    # the downstream scope and splice-evaluation guards remain authoritative.
    if ((structured_goal.get("intent") or "").strip().lower() != "splice_modulation"
            and not _splice_objectives_are_exon_only_placeholders(structured_goal)):
        return False
    if structured_goal.get("splice_isoform_objectives") and not _splice_objectives_are_exon_only_placeholders(structured_goal):
        return False
    if structured_goal.get("site_direction_hints") and _site_hints_have_concrete_isoform_scope(structured_goal):
        return False
    if structured_goal.get("splice_site_plan"):
        return False
    explicit_targets = structured_goal.get("explicit_splice_targets")
    if isinstance(explicit_targets, list) and explicit_targets:
        return False
    # Transcript geometry is required to locate splice targets even when the
    # user excludes model-based effect prediction. The objective/scope guards
    # here select reference context; prediction has its own execution gate.
    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start"}:
        return False
    # A broad coding-region classification may coexist with a concrete
    # numbered-exon splice objective after clarification. The exon still
    # needs transcript geometry; do not let that broad label suppress it.
    if target_region == "cds" and not (
        _splice_objectives_are_exon_only_placeholders(structured_goal)
        and _collect_splice_target_exon_effects(structured_goal)
    ):
        return False
    if not str(structured_goal.get("gene_symbol") or "").strip():
        return False
    return True


def _summarize_isoform_transcripts(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    match_records: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}
    for label, data in isoform_transcripts.items():
        if not isinstance(data, dict):
            continue
        entry: Dict[str, Any] = {
            "transcript_id": data.get("transcript_id"),
            "metadata": data.get("metadata"),
            "chrom": data.get("chrom"),
            "strand": data.get("strand"),
            "exon_count": len(data.get("exons_tx") or []),
        }
        if data.get("versioned_id"):
            entry["versioned_id"] = data["versioned_id"]
        if data.get("exons_tx"):
            entry["exons_tx"] = data.get("exons_tx")
        if data.get("sites"):
            entry["sites"] = data.get("sites")
        if "snapgene_terminal_info" in data:
            entry["snapgene_terminal_info"] = data.get("snapgene_terminal_info")
        if isinstance(match_records, dict) and isinstance(match_records.get(label), dict):
            entry["match_info"] = match_records[label]
        summary[str(label)] = entry
    return summary


def _is_default_splice_context_transcript_candidate(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    tx_id = str(entry.get("id") or entry.get("transcript_id") or "").strip()
    if not tx_id:
        return False
    object_type = str(entry.get("object_type") or entry.get("biotype_object_type") or "").strip().lower()
    if object_type and object_type not in {"transcript", "mrna", "lncrna"}:
        return False
    if re.fullmatch(r"ENS[A-Z]*G\d+(?:\.\d+)?", tx_id, flags=re.IGNORECASE):
        return False
    return True


def _select_default_splice_context_transcript(
    transcripts: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(transcripts, list) or not transcripts:
        return None
    eligible = [entry for entry in transcripts if _is_default_splice_context_transcript_candidate(entry)]
    for priority in ("mane_select", "canonical"):
        for entry in eligible:
            if default_basis(entry) == priority:
                return entry
    return max(eligible, key=genomic_span, default=None)


def _default_splice_context_candidate_order(
    transcripts: List[Dict[str, Any]],
    selected_tx: Optional[Dict[str, Any]],
    *,
    max_candidates: int = 8,
) -> List[Dict[str, Any]]:
    if not isinstance(transcripts, list):
        return []
    ordered: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    def _add(entry: Optional[Dict[str, Any]]) -> None:
        if not _is_default_splice_context_transcript_candidate(entry):
            return
        tx_id = str(entry.get("id") or "").strip()
        if not tx_id or tx_id in seen_ids:
            return
        seen_ids.add(tx_id)
        ordered.append(entry)

    _add(selected_tx)
    _add(_select_default_splice_context_transcript(transcripts))

    remaining = [
        entry
        for entry in transcripts
        if _is_default_splice_context_transcript_candidate(entry)
        and str(entry.get("id") or "").strip()
        and str(entry.get("id") or "").strip() not in seen_ids
    ]

    def _int_value(entry: Dict[str, Any], *keys: str) -> int:
        for key in keys:
            try:
                value = int(entry.get(key) or 0)
            except Exception:
                value = 0
            if value:
                return value
        return 0

    remaining.sort(
        key=lambda entry: (
            int(reference_annotation_flags(entry)["is_mane_select"] is True),
            int(reference_annotation_flags(entry)["is_canonical"] is True),
            int(reference_annotation_flags(entry)["is_mane_plus_clinical"] is True),
            _int_value(entry, "protein_length_aa"),
            _int_value(entry, "cdna_length", "length"),
            _int_value(entry, "exon_count"),
            str(entry.get("id") or ""),
        ),
        reverse=True,
    )
    for entry in remaining:
        _add(entry)
        if len(ordered) >= max_candidates:
            break
    return ordered[:max_candidates]


def _default_splice_context_transcript_listing(
    gene: str,
    *,
    species: str,
    gene_id: Any = None,
) -> Dict[str, Any]:
    use_expanded_listing = (
        getattr(services.list_transcripts, "__module__", "") == "aso_agents.transcript_chooser_agent"
        and callable(services.get_gene_transcript_structures)
    )
    errors: List[str] = []

    if use_expanded_listing:
        try:
            listing = services.get_gene_transcript_structures(symbol=gene, species=species, gene_id=gene_id)
            if isinstance(listing, dict) and not listing.get("error") and isinstance(listing.get("transcripts"), list):
                return listing
            if isinstance(listing, dict) and listing.get("error"):
                errors.append(str(listing.get("error")))
        except EnsemblServiceError as exc:
            errors.append(str(exc))
            if gene_id:
                try:
                    listing = services.get_gene_transcript_structures(symbol=gene, species=species, gene_id=None)
                    if isinstance(listing, dict) and not listing.get("error") and isinstance(listing.get("transcripts"), list):
                        print(
                            "[warn] Gene-ID transcript-structure listing failed for default splice context; "
                            "retried by gene symbol."
                        )
                        return listing
                    if isinstance(listing, dict) and listing.get("error"):
                        errors.append(str(listing.get("error")))
                except EnsemblServiceError as retry_exc:
                    errors.append(str(retry_exc))
        except Exception as exc:
            errors.append(str(exc))

    try:
        return services.list_transcripts(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError as exc:
        if gene_id:
            try:
                listing = services.list_transcripts(symbol=gene, species=species, gene_id=None)
                print(
                    "[warn] Gene-ID transcript listing failed for default splice context; "
                    "retried by gene symbol."
                )
                return listing
            except EnsemblServiceError:
                raise
        raise
    except Exception:
        if errors:
            raise RuntimeError("; ".join(errors[:3]))
        raise


def _looks_like_ensembl_transcript_accession(value: Any) -> bool:
    return bool(re.fullmatch(r"ENS[A-Z]*T\d+(?:\.\d+)?", str(value or "").strip(), flags=re.IGNORECASE))


def _looks_like_refseq_transcript_accession(value: Any) -> bool:
    return bool(re.fullmatch(r"(?:N[MR]|X[MR])_\d+(?:\.\d+)?", str(value or "").strip(), flags=re.IGNORECASE))


def _select_locked_default_splice_context_transcript(
    structured_goal: Dict[str, Any],
    transcripts: List[Dict[str, Any]],
    *,
    species: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    lock_value = locked_accession(structured_goal)
    if not lock_value:
        return None, None

    if _looks_like_ensembl_transcript_accession(lock_value):
        selected = reference_choice._find_transcript_by_id(transcripts, lock_value)
        if selected is None:
            selected = provisional_listing_match(transcripts, lock_value)
        if selected:
            if automatic_reference(structured_goal):
                return selected, automatic_choice_record(structured_goal)
            return selected, rule_choice(structured_goal, selected.get("versioned_id") or lock_value) or {
                "method": "transcript_lock",
                "confidence": "user_locked",
                "selection_basis": "supplied_id",
                "requested_accession": lock_value,
                "rationale": f"The request specified transcript {lock_value}.",
            }

    if _looks_like_refseq_transcript_accession(lock_value):
        external_match = services.resolve_external_transcript_accession(
            lock_value,
            species=species,
            candidate_transcripts=transcripts,
        )
        if not cross_reference_matches(external_match, lock_value):
            return None, None
        match_tid = external_match.get("transcript_id") or external_match.get("ensembl_transcript_id")
        selected = reference_choice._find_transcript_by_id(transcripts, str(match_tid or ""))
        if selected:
            method = str(external_match.get("method") or "external_accession_xref")
            confidence = str(external_match.get("confidence") or "high")
            rationale = str(external_match.get("rationale") or "").strip()
            automatic = automatic_reference(structured_goal)
            if automatic:
                rationale = choice_text(selected.get("id"), {
                    "selection_basis": "automatic_cross_reference",
                    "requested_accession": automatic,
                })
            elif not rationale:
                rationale = (
                    f"Resolved the user-locked reference accession {lock_value} "
                    f"to Ensembl transcript {selected.get('id')}."
                )
            return selected, {
                "method": method,
                "confidence": confidence,
                "rationale": rationale,
                "reference_accession": lock_value,
                "selection_basis": "automatic_cross_reference" if automatic else "supplied_cross_reference",
                "requested_accession": lock_value,
                "exact_accession_verified": (
                    external_match.get("exact_accession_verified") is True
                    or method == "local_gencode_refseq_xref" and external_match.get("requested_accession") == lock_value
                    or str(external_match.get("matched_accession") or "").upper() == lock_value
                ),
            }

    return None, None


def _seed_default_splice_context_direction(
    structured_goal: Dict[str, Any],
    isoform_label: str,
) -> None:
    if not isinstance(structured_goal, dict) or not isoform_label:
        return

    exon_targets = _collect_splice_target_exon_effects(structured_goal)
    if not exon_targets:
        return

    objectives = (
        [deepcopy(item) for item in structured_goal.get("splice_isoform_objectives") if isinstance(item, dict)]
        if isinstance(structured_goal.get("splice_isoform_objectives"), list)
        else []
    )
    objective_keys = {
        (
            str(item.get("isoform_label") or "").strip(),
            item.get("exon_label"),
            str(item.get("desired_abundance") or "").strip().lower(),
        )
        for item in objectives
        if str(item.get("isoform_label") or "").strip()
    }
    hints = (
        [deepcopy(item) for item in structured_goal.get("site_direction_hints") if isinstance(item, dict)]
        if isinstance(structured_goal.get("site_direction_hints"), list)
        else []
    )
    hint_keys: Set[Tuple[str, int, str]] = set()
    for hint in hints:
        label = str(hint.get("isoform_label") or "").strip()
        exon_label = hint.get("exon_label")
        delta = str(hint.get("desired_delta") or "").strip().lower()
        if label and isinstance(exon_label, int) and delta in {"increase", "decrease"}:
            hint_keys.add((label, int(exon_label), delta))

    added_objective = False
    added_hint = False
    observed_effects: Set[str] = set()
    gene = str(structured_goal.get("gene_symbol") or "").strip() or "gene"
    for exon_label, desired_effect in exon_targets:
        if desired_effect in {"inclusion", "skipping"}:
            observed_effects.add(desired_effect)
        desired_delta = (
            "increase"
            if desired_effect == "inclusion"
            else "decrease"
            if desired_effect == "skipping"
            else ""
        )
        if not desired_delta:
            continue
        role = "context"  # A requested splice direction does not establish disease status.
        objective_key = (isoform_label, int(exon_label), desired_delta)
        if objective_key not in objective_keys:
            objectives.append(
                {
                    "isoform_label": isoform_label,
                    "objective_scope": "specific_transcript",
                    "transcript_id": isoform_label,
                    "desired_abundance": desired_delta,
                    "role": role,
                    "exon_label": int(exon_label),
                    "objective_kind": "default_exon_splice_context",
                    "rationale": (
                        f"Default transcript context for {gene} exon {int(exon_label)} "
                        f"{'inclusion' if desired_effect == 'inclusion' else 'skipping'}."
                    ),
                }
            )
            objective_keys.add(objective_key)
            added_objective = True

        hint_key = (isoform_label, int(exon_label), desired_delta)
        if hint_key not in hint_keys:
            hints.append(
                {
                    "isoform_label": isoform_label,
                    "site_hint": f"Exon {int(exon_label)} splice junctions ({gene} default transcript)",
                    "desired_delta": desired_delta,
                    "exon_label": int(exon_label),
                    "notes": "Synthesized from exon-only splice-modulation context with default transcript resolution.",
                }
            )
            hint_keys.add(hint_key)
            added_hint = True

    if len(observed_effects) == 1 and not _typed_splice_effect(structured_goal.get("desired_effect")):
        structured_goal["desired_effect"] = next(iter(observed_effects))
    if added_objective:
        structured_goal["splice_isoform_objectives"] = objectives
    if added_hint:
        structured_goal["site_direction_hints"] = hints
    if added_objective or added_hint:
        structured_goal["isoform_scope_source"] = "default_exon_splice_context"


def _ensure_default_splice_context(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    *,
    user_request: Optional[str] = None,
) -> Dict[str, Any]:
    from . import splice_plan as splice_planning
    if not _should_seed_default_splice_context(structured_goal):
        return {}

    existing_isoforms = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    isoform_transcripts: Dict[str, Dict[str, Any]] = deepcopy(existing_isoforms) if existing_isoforms else {}
    match_records: Dict[str, Dict[str, Any]] = {}
    requested_id = locked_accession(structured_goal)
    locked_default = bool(requested_id)

    if not isoform_transcripts:
        species = normalize_species(structured_goal.get("species"))
        gene = str(structured_goal.get("gene_symbol") or "").strip()
        gene_id = structured_goal.get("gene_id")
        if not gene:
            return {}
        try:
            tx_listing = _default_splice_context_transcript_listing(gene, species=species, gene_id=gene_id)
        except EnsemblServiceError as exc:
            if locked_default or str(structured_goal.get("transcript_policy") or "").strip().lower() == "user_locked":
                raise
            print(f"[warn] Failed to list transcripts for default splice context: {exc}")
            return {}
        except Exception as exc:
            if requested_id:
                raise
            print(f"[warn] Failed to list transcripts for default splice context: {exc}")
            return {}
        if isinstance(tx_listing, dict) and tx_listing.get("error"):
            if requested_id:
                raise RuntimeError(f"Could not load the reference list for the requested transcript {requested_id}.")
            print(f"[warn] Transcript listing error for default splice context: {tx_listing.get('error')}")
            return {}
        transcripts = [
            {**entry, "id": entry.get("id") or entry.get("transcript_id")}
            for entry in tx_listing.get("transcripts") or [] if isinstance(entry, dict)
        ]
        structures_by_id = (
            tx_listing.get("structures")
            if isinstance(tx_listing, dict) and isinstance(tx_listing.get("structures"), dict)
            else {}
        )
        selected_tx, selection_record = _select_locked_default_splice_context_transcript(
            structured_goal,
            transcripts,
            species=species,
        )
        if selected_tx is None:
            if requested_id:
                raise RequestedTranscriptUnavailable(
                    f"The requested transcript {requested_id} could not be verified in the reference list for {gene}."
                )
            selected_tx = _select_default_splice_context_transcript(transcripts)
            if not selected_tx:
                return {}
            selection_record = {
                "method": "default_splice_context",
                "confidence": "resolver_inferred",
                "selection_basis": default_basis(selected_tx),
            }
        if not isinstance(selected_tx, dict) or not selected_tx.get("id"):
            return {}
        # A resolved external accession remains a user choice even when the
        # confidence field describes the mapping between two catalogs.
        candidate_txs = (
            [selected_tx]
            if locked_default
            else _default_splice_context_candidate_order(transcripts, selected_tx)
        )
        tx_id = ""
        structure: Dict[str, Any] = {}
        fetch_errors: List[str] = []
        for candidate_tx in candidate_txs:
            candidate_id = str(candidate_tx.get("id") or "").strip() if isinstance(candidate_tx, dict) else ""
            if not candidate_id:
                continue
            try:
                candidate_structure = structures_by_id.get(candidate_id)
                if not isinstance(candidate_structure, dict) and "." in candidate_id:
                    candidate_structure = structures_by_id.get(candidate_id.split(".", 1)[0])
                if not isinstance(candidate_structure, dict):
                    candidate_structure = reference_choice._fetch_transcript_structure(candidate_id)
            except EnsemblServiceError as exc:
                fetch_errors.append(f"{candidate_id}: {exc}")
                if locked_default:
                    raise
                continue
            except Exception as exc:
                if locked_default:
                    raise
                fetch_errors.append(f"{candidate_id}: {exc}")
                continue
            if not isinstance(candidate_structure, dict) or not candidate_structure.get("exons_tx"):
                fetch_errors.append(f"{candidate_id}: missing exons_tx")
                continue
            if not structure_matches_choice(candidate_structure, candidate_tx, requested_id):
                fetch_errors.append(f"{candidate_id}: transcript identifier or version mismatch")
                continue
            tx_id = candidate_id
            selected_tx = candidate_tx
            structure = candidate_structure
            if candidate_id != str((candidate_txs[0] or {}).get("id") or "").strip():
                selection_record = {
                    "method": "default_splice_context_fallback",
                    "confidence": "resolver_inferred",
                    "selection_basis": "available_alternative",
                    "initial_transcript": candidate_txs[0]["id"],
                    "failed_transcript_fetches": fetch_errors[:5],
                }
            break
        if not tx_id or not structure:
            if locked_default:
                raise RequestedTranscriptUnavailable(
                    f"Could not verify the identifier, version and exon structure of the requested transcript {requested_id}."
                )
            if fetch_errors:
                print(
                    "[warn] Failed to fetch any default splice-context transcript: "
                    + "; ".join(fetch_errors[:5])
                )
            return {}
        sites = reference_choice._extract_splice_sites(structure)
        strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
        isoform_transcripts[tx_id] = {
            "transcript_id": tx_id,
            **_transcript_reference_identity(structure),
            "metadata": resolved_transcript_metadata(structure, selected_tx),
            "sites": sites,
            "exons_tx": structure.get("exons_tx") or [],
            "chrom": structure.get("seq_region_name"),
            "strand": strand_char,
        }
        record = dict(selection_record or {})
        identifier = isoform_transcripts[tx_id].get("versioned_id") or tx_id
        if record.get("method") == "resolved_user_rule":
            record = rule_choice(structured_goal, identifier) or record
        reason = choice_text(identifier, record)
        if reason:
            record.setdefault("rationale", reason)
        match_records[tx_id] = record
        isoform_transcripts[tx_id]["match_info"] = deepcopy(record)
        if record.get("selection_basis") in {"supplied_cross_reference", "automatic_cross_reference"}:
            isoform_transcripts[tx_id]["metadata"]["reference_accession_resolution"] = {
                "requested_accession": requested_id, "method": record["method"], "transcript_id": tx_id,
                "exact_accession_verified": record["exact_accession_verified"],
            }

    if not isoform_transcripts:
        return {}

    default_isoform_label = (
        existing_choice(isoform_transcripts, requested_id) if existing_isoforms and requested_id
        else next(iter(isoform_transcripts), "")
    )
    if existing_isoforms:
        match_records = {label: deepcopy(item["match_info"]) for label, item in isoform_transcripts.items()
                         if isinstance(item, dict) and isinstance(item.get("match_info"), dict)}
    _seed_default_splice_context_direction(structured_goal, default_isoform_label)

    structured_goal["isoform_transcripts"] = isoform_transcripts
    final_payload["isoform_transcripts"] = deepcopy(isoform_transcripts)
    for key in ("splice_isoform_objectives", "site_direction_hints", "desired_effect", "isoform_scope_source"):
        value = structured_goal.get(key)
        if value is not None:
            final_payload[key] = deepcopy(value)
    resolution_notes = final_payload.setdefault("isoform_resolution_notes", {})
    if isinstance(resolution_notes, dict):
        resolution_notes["default_splice_context"] = {
            "status": "seeded",
            "transcript_ids": sorted(
                str(entry.get("transcript_id") or label)
                for label, entry in isoform_transcripts.items()
                if isinstance(entry, dict)
            ),
        }

    splice_plan, splice_comparisons = splice_planning._compute_splice_site_plan(
        [],
        isoform_transcripts,
        structured_goal,
    )
    steric_regions = _compute_steric_regions(splice_plan, isoform_transcripts, structured_goal)
    strategy_analysis = None
    if splice_plan and (
        structured_goal.get("splice_isoform_objectives")
        or structured_goal.get("site_direction_hints")
        or structured_goal.get("desired_effect")
    ):
        strategy_analysis = strategy_report._generate_splice_strategy_analysis(
            structured_goal,
            isoform_transcripts,
            splice_plan,
            [],
            user_request=user_request,
        )

    result: Dict[str, Any] = {
        "isoform_transcripts": _summarize_isoform_transcripts(isoform_transcripts, match_records),
        "resolved_transcript_strategy": {
            "mode": "default_splice_context",
            "source": "user_locked" if locked_default and not automatic_reference(structured_goal) else "resolver_inferred",
            "transcript_ids": sorted(
                str(entry.get("transcript_id") or label)
                for label, entry in isoform_transcripts.items()
                if isinstance(entry, dict)
            ),
        },
    }
    if splice_plan:
        structured_goal["splice_site_plan"] = splice_plan
        final_payload["splice_site_plan"] = deepcopy(splice_plan)
        result["splice_site_plan"] = splice_plan
    if splice_comparisons:
        structured_goal["splice_site_comparisons"] = splice_comparisons
        final_payload["splice_site_comparisons"] = deepcopy(splice_comparisons)
        result["splice_site_comparisons"] = splice_comparisons
    if steric_regions:
        structured_goal["steric_regions"] = steric_regions
        final_payload["steric_regions"] = deepcopy(steric_regions)
        result["steric_regions"] = steric_regions
    if isinstance(strategy_analysis, dict):
        if strategy_analysis.get("error"):
            structured_goal["splice_strategy_analysis_error"] = strategy_analysis
            final_payload["splice_strategy_analysis_error"] = deepcopy(strategy_analysis)
            result["splice_strategy_analysis_error"] = strategy_analysis
        else:
            structured_goal["splice_strategy_analysis"] = strategy_analysis
            final_payload["splice_strategy_analysis"] = deepcopy(strategy_analysis)
            result["splice_strategy_analysis"] = strategy_analysis
    return result


def _normalize_target_region(value: Optional[Any]) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, dict):
        # Intake models sometimes wrap an otherwise valid feature enum together
        # with its relative window.  The wrapper is not an executable region.
        value = value.get("feature") or value.get("region") or value.get("target_region")
        if value is None or isinstance(value, (dict, list)):
            return None
    text = str(value).strip().lower()
    if not text:
        return None
    compact = (
        text.replace("'", "")
        .replace("-", "_")
        .replace(" ", "_")
        .replace("__", "_")
    )
    compact = compact.replace("3′", "3").replace("5′", "5").replace("utr_3", "utr3").replace("utr_5", "utr5")
    aliases = {
        "3utr": "utr3",
        "3_utr": "utr3",
        "three_prime_utr": "utr3",
        "utr3": "utr3",
        "utr_3_prime": "utr3",
        "3prime_utr": "utr3",
        "3_prime_utr": "utr3",
        "5utr": "utr5",
        "5_utr": "utr5",
        "five_prime_utr": "utr5",
        "utr5": "utr5",
        "utr_5_prime": "utr5",
        "5prime_utr": "utr5",
        "5_prime_utr": "utr5",
        "both_utrs": "utrs",
        "utr": "utrs",
        "utrs": "utrs",
        "utr_regions": "utrs",
        "translation_start_site": "translation_start",
        "start_codon": "translation_start",
        "start_codon_region": "translation_start",
        "translation_initiation_site": "translation_start",
        "coding_sequence": "cds",
        "coding_region": "cds",
        "coding": "cds",
    }
    text = aliases.get(compact, text)
    allowed = {"utr3", "utr5", "utrs", "translation_start", "cds"}
    return text if text in allowed else None


def _canonicalize_relative_flanks(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    normalized = dict(value)
    for canonical, aliases in (
        ("up", ("up", "upstream_nt", "upstream")),
        ("down", ("down", "downstream_nt", "downstream")),
    ):
        if canonical in normalized:
            continue
        for alias in aliases[1:]:
            numeric = _coerce_nonnegative_int(value.get(alias))
            if numeric is not None:
                normalized[canonical] = numeric
                break
    return normalized


def _coerce_nonnegative_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _summarize_steric_program_modes(structured_goal: Dict[str, Any]) -> Dict[str, bool]:
    from . import programs as program_rules
    programs = program_rules._iter_design_programs(structured_goal, "steric")
    has_splice_objective = _has_splice_objective_signal(structured_goal)
    intent = str(structured_goal.get("intent") or "").strip().lower()
    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if intent == "binding" and target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return {
            "has_steric_programs": bool(programs),
            "run_splice_eval": False,
            "run_splice_router": False,
        }
    if not programs:
        return {
            "has_steric_programs": False,
            "run_splice_eval": has_splice_objective,
            "run_splice_router": has_splice_objective,
        }
    return {
        "has_steric_programs": True,
        "run_splice_eval": any(
            program_rules._design_program_requires_splice_eval(program)
            or (has_splice_objective and _coerce_bool(program.get("run_splice_eval")) is None)
            for program in programs
        ),
        "run_splice_router": has_splice_objective or any(program_rules._design_program_requires_splice_router(program) for program in programs),
    }


def _resolve_run_splice_router(
    structured_goal: Dict[str, Any],
    user_request: str,
) -> bool:
    if canonical_gapmer_programs_exclude_splicing(structured_goal):
        return False
    program_modes = _summarize_steric_program_modes(structured_goal)
    if program_modes["has_steric_programs"]:
        return bool(program_modes["run_splice_router"] or program_modes["run_splice_eval"])

    if _resolve_run_splice_eval(structured_goal):
        return True

    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False

    run_flag = _coerce_bool(structured_goal.get("run_splice_router"))
    if run_flag is not None:
        return run_flag

    intent = (structured_goal.get("intent") or "").lower()
    if intent == "splice_modulation":
        return True
    if intent == "binding":
        return False

    if structured_goal.get("site_direction_hints") or structured_goal.get("splice_site_plan"):
        return True

    return True


def _resolve_run_splice_eval(structured_goal: Dict[str, Any]) -> bool:
    if canonical_gapmer_programs_exclude_splicing(structured_goal):
        return False
    program_modes = _summarize_steric_program_modes(structured_goal)
    if program_modes["has_steric_programs"]:
        return bool(program_modes["run_splice_eval"])

    explicit = _coerce_bool(structured_goal.get("run_splice_eval"))
    if explicit is not None:
        return explicit

    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False

    intent = (structured_goal.get("intent") or "").lower()
    if intent == "binding":
        return False
    if intent in {"knockdown", "splice_modulation"}:
        return True

    run_router = _coerce_bool(structured_goal.get("run_splice_router"))
    if run_router is True:
        return True

    if structured_goal.get("site_direction_hints") or structured_goal.get("splice_site_plan"):
        return True

    return True


def _should_skip_splice_strategy(structured_goal: Dict[str, Any]) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    if canonical_gapmer_programs_exclude_splicing(structured_goal):
        return True
    if _coerce_bool(structured_goal.get("run_splice_router")) is True:
        return False

    intent = (structured_goal.get("intent") or "").lower()
    if intent == "binding":
        return True

    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return True

    if structured_goal.get("patient_variant"):
        return True
    if structured_goal.get("explicit_splice_targets"):
        if _coerce_bool(structured_goal.get("run_splice_router")) is True:
            return False
        transcript_lock = structured_goal.get("transcript_lock")
        if isinstance(transcript_lock, dict) and transcript_lock.get("value"):
            return False
        isoform_transcripts = structured_goal.get("isoform_transcripts")
        if isinstance(isoform_transcripts, dict) and isoform_transcripts:
            return False
        return True
    if (
        structured_goal.get("rbp_binding")
        or structured_goal.get("rbp_bed_rows")
        or structured_goal.get("mirna_binding")
        or structured_goal.get("mirna_bed_rows")
    ):
        return True

    constraints = structured_goal.get("constraints")
    if isinstance(constraints, dict):
        # Gapmer chemistry does not necessarily mean "gapmer-only".
        # Keep splice/PTC planning enabled whenever splice evaluation is on.
        if _coerce_bool(constraints.get("gapmer")) is True:
            if not _resolve_run_splice_eval(structured_goal):
                return True
        chem = constraints.get("chemistry")
        if isinstance(chem, str) and "gapmer" in chem.lower():
            if not _resolve_run_splice_eval(structured_goal):
                return True

    junction = structured_goal.get("junction_gapmers")
    if isinstance(junction, dict) and _coerce_bool(junction.get("enabled")) is True:
        if not _resolve_run_splice_eval(structured_goal):
            return True

    return False


def _translation_start_needs_isoform(structured_goal: Dict[str, Any]) -> bool:
    target_region = _normalize_target_region(structured_goal.get("target_region"))
    if target_region != "translation_start":
        return False
    transcript_policy = (structured_goal.get("transcript_policy") or "").strip().lower()
    if transcript_policy in {"user_locked", "agent_choice"}:
        return False
    transcript_lock = structured_goal.get("transcript_lock")
    if isinstance(transcript_lock, dict) and transcript_lock.get("value"):
        return False
    requested_isoforms = structured_goal.get("requested_isoform_labels")
    if isinstance(requested_isoforms, list) and requested_isoforms:
        return False
    return True


def _resolve_uniqueness_target_label(
    structured_goal: Dict[str, Any],
    iso_label_primary: Optional[str],
) -> Optional[str]:
    scope = structured_goal.get("target_scope") or structured_goal.get("isoform_scope")
    if isinstance(scope, str):
        scope_norm = scope.strip().lower()
        if scope_norm in {"isoform_specific", "isoform", "specific"}:
            return iso_label_primary
        if scope_norm in {"gene_wide", "all_isoforms", "all"}:
            return None

    # A coordinate-reference lock identifies the sequence/exon numbering, not
    # a biological selectivity objective. Typed whole-gene outcomes take
    # precedence over the legacy lock fallback; explicit isoform outcomes and
    # preservation objectives retain their established selective treatment.
    gene = str(structured_goal.get("gene_symbol") or "").casefold()
    outcomes = [item for item in structured_goal.get("evaluation_targets") or []
                if isinstance(item, dict)
                and item.get("objective_type") in {"primary_outcome", "route_target"}
                and not (gene and item.get("gene_symbol")
                         and str(item["gene_symbol"]).casefold() != gene)]
    gene_decrease = any(item.get("target_type") == "gene" and item.get("desired_delta") == "decrease"
                        for item in outcomes)
    isoform_outcome = any(item.get("target_type") in {"transcript", "isoform"} for item in outcomes)
    isoform_objectives = structured_goal.get("splice_isoform_objectives") or []
    from aso_agents.preservation_context import preservation_resolution_objectives
    protected_objectives = preservation_resolution_objectives(structured_goal)
    if gene_decrease and not isoform_outcome and not isoform_objectives and not protected_objectives:
        return None

    lock_requested = bool(structured_goal.get("transcript_lock"))
    requested_labels = structured_goal.get("requested_isoform_labels")
    single_requested = isinstance(requested_labels, list) and len(requested_labels) == 1
    if lock_requested or single_requested:
        return iso_label_primary

    return None


def _resolve_gapmer_uniqueness_context(
    structured_goal: Dict[str, Any],
    iso_label_primary: Optional[str],
) -> Dict[str, Any]:
    from aso_agents.gapmer_target_groups import group_objectives, objective_roles
    aggregate_objectives = group_objectives(structured_goal)
    has_target_group = any('target' in objective_roles(obj) for _, obj in aggregate_objectives)
    target_label = _resolve_uniqueness_target_label(structured_goal, iso_label_primary)
    if has_target_group:
        target_label = None
    beneficial_labels: List[str] = []
    pathogenic_labels: List[str] = []
    objectives = structured_goal.get("splice_isoform_objectives")
    if isinstance(objectives, list):
        for objective in objectives:
            if not isinstance(objective, dict):
                continue
            if objective.get('objective_scope') == 'aggregate_class' or objective.get('aggregate_class'):
                continue
            isoform_label = str(
                objective.get("isoform_label")
                or objective.get("transcript_label")
                or objective.get("transcript_id")
                or ""
            ).strip()
            if not isoform_label:
                continue
            direction = str(
                objective.get("desired_abundance")
                or objective.get("direction")
                or objective.get("goal")
                or ""
            ).strip().lower()
            role = str(objective.get("role") or "").strip().lower()
            if direction == "increase" or role == "beneficial":
                beneficial_labels.append(isoform_label)
            if direction == "decrease" or role == "pathogenic":
                pathogenic_labels.append(isoform_label)

    if not has_target_group and not target_label and iso_label_primary and iso_label_primary in pathogenic_labels:
        target_label = iso_label_primary

    beneficial_labels.extend(preserved_catalog_labels(structured_goal, structured_goal.get("isoform_transcripts") or structured_goal.get("all_transcripts_full") or {}))
    beneficial_labels = list(dict.fromkeys(label for label in beneficial_labels if label))
    pathogenic_labels = list(dict.fromkeys(label for label in pathogenic_labels if label))
    target_labels = [target_label] if target_label else []
    mode = "gene_wide"
    if target_labels and beneficial_labels:
        mode = "pathogenic_preferred"
    elif target_labels:
        mode = "target_isoform_specific"
    if has_target_group:
        mode = "target_group_specific"
    return {
        "mode": mode,
        "target_labels": target_labels,
        "beneficial_labels": beneficial_labels,
        "pathogenic_labels": pathogenic_labels,
        "target_label": target_label,
        "has_target_group": has_target_group,
    }


def _gapmer_uniqueness_sort_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    class_rank_map = {
        "target_only": 0,
        "target_without_beneficial": 1,
        "target_shared_with_beneficial": 2,
        "non_target": 3,
        "gene_wide": 4,
    }
    uniqueness_class = str(row.get("isoform_uniqueness_class") or "").strip().lower()
    class_rank = class_rank_map.get(uniqueness_class, 4)
    score = row.get("isoform_uniqueness_score")
    beneficial_hits = row.get("beneficial_isoform_match_count")
    other_hits = row.get("other_isoform_match_count")
    total_hits = row.get("isoform_uniqueness_count")
    gc = row.get("GC")
    if gc is None:
        gc = row.get("gc_fraction")
    if gc is None:
        gc = row.get("gc")
    try:
        score_val = float(score) if score is not None else -1.0
    except Exception:
        score_val = -1.0
    try:
        beneficial_val = int(beneficial_hits) if beneficial_hits is not None else 9999
    except Exception:
        beneficial_val = 9999
    try:
        other_val = int(other_hits) if other_hits is not None else 9999
    except Exception:
        other_val = 9999
    try:
        total_val = int(total_hits) if total_hits is not None else 9999
    except Exception:
        total_val = 9999
    if row.get('isoform_ranking_status') == 'unresolved_group_sequence_and_risk_only':
        total_val = 0
    try:
        gc_val = float(gc) if gc is not None else 0.0
    except Exception:
        gc_val = 0.0
    try:
        risk_val = float(row.get("Off_target_weighted_risk_score") or row.get("off_target_weighted_risk_score") or 0.0)
    except Exception:
        risk_val = 0.0
    expression_risk_raw = None
    for expression_field in (
        "Off_target_expression_weighted_risk",
        "off_target_expression_weighted_risk",
        "Off_target_expression_ratio",
        "off_target_expression_ratio",
        "Off_target_expression_sum",
        "off_target_expression_sum",
    ):
        candidate_risk = row.get(expression_field)
        if candidate_risk not in (None, ""):
            expression_risk_raw = candidate_risk
            break
    try:
        expression_risk_val = float(expression_risk_raw) if expression_risk_raw not in (None, "") else float("inf")
    except Exception:
        expression_risk_val = float("inf")
    cross_species_value = _coerce_bool(row.get("cross_species_pass"))
    cross_species_rank = 0 if cross_species_value is True else 1 if cross_species_value is None else 2
    try:
        worst_species_offtargets = int(row.get("worst_species_off_target_gene_count") or 0)
    except Exception:
        worst_species_offtargets = 9999
    expression_incomplete = _coerce_bool(row.get("worst_species_off_target_expression_incomplete"))
    expression_incomplete_rank = 1 if expression_incomplete is True else 0
    worst_expression_raw = row.get("worst_species_off_target_expression_risk")
    try:
        worst_species_expression = (
            float(worst_expression_raw)
            if worst_expression_raw not in (None, "")
            else (0.0 if worst_species_offtargets == 0 else float("inf"))
        )
    except Exception:
        worst_species_expression = float("inf")
    no_structure = _coerce_bool(row.get("No_secondary_structure"))
    structure_rank = 0 if no_structure is True else 1 if no_structure is None else 2
    def conservation_value(*keys):
        import math
        for key in keys:
            if row.get(key) is not None:
                try:
                    value = float(row[key])
                    if math.isfinite(value):
                        return value
                except (ValueError, TypeError, OverflowError):
                    pass
        # Unknown conservation is ordered after measured values only at this
        # final tie-break; it is never represented as an observed zero.
        return float('-inf')
    phastcons = conservation_value('Phastcon', 'phastcons')
    phylop = conservation_value('PhyloP', 'phylop')
    allele_specific = _coerce_bool(row.get("allele_specific")) is True
    allele_evidence_rank = 0
    allele_gap_rank = 0
    allele_central_distance = 0.0
    wildtype_mismatch_rank = 0
    if allele_specific:
        try:
            wildtype_mismatches = int(row.get("wildtype_mismatch_count"))
        except Exception:
            wildtype_mismatches = 0
        try:
            variant_position = int(row.get("variant_position_in_aso"))
        except Exception:
            variant_position = 0
        aso_sequence = str(row.get("mutant_aso_sequence") or row.get("Synthesis") or "").strip()
        aso_length = len(aso_sequence)
        valid_position = bool(aso_length and 1 <= variant_position <= aso_length)
        allele_evidence_rank = 0 if wildtype_mismatches > 0 and valid_position else 1
        allele_gap_rank = 0 if _coerce_bool(row.get("variant_in_gap")) is True else 1
        allele_central_distance = (
            abs(float(variant_position) - ((float(aso_length) + 1.0) / 2.0))
            if valid_position
            else float("inf")
        )
        wildtype_mismatch_rank = -wildtype_mismatches
    gc_distance = abs(gc_val - 0.5)
    return gapmer_selection_key({
        "allele_evidence": allele_evidence_rank,
        "allele_gap": allele_gap_rank,
        "allele_center_distance": allele_central_distance,
        "wildtype_mismatch": wildtype_mismatch_rank,
        "cross_species_status": cross_species_rank,
        "worst_species_offtargets": worst_species_offtargets,
        "expression_incomplete": expression_incomplete_rank,
        "worst_species_expression": worst_species_expression,
        "target_accessibility": -float(row.get("target_accessibility_min_probability") or 0),
        "structure_status": structure_rank,
        "isoform_class": class_rank,
        "isoform_score": -score_val,
        "target_group_coverage": -float(row.get("target_group_coverage_fraction") or 0),
        "beneficial_hits": beneficial_val,
        "other_isoform_hits": other_val,
        "total_isoform_hits": total_val,
        "weighted_offtarget_risk": risk_val,
        "expression_risk": expression_risk_val,
        "gc_distance": gc_distance,
        "phastcons": -phastcons,
        "phylop": -phylop,
    })


def _annotate_gapmer_selection_ranks(tiles_json_path: str) -> Dict[str, Any]:
    """Persist transparent lexicographic selection ranks on eligible gapmer rows."""
    path = Path(str(tiles_json_path or ""))
    if not path.exists():
        return {"error": "rank_input_missing", "path": str(path)}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"rank_input_invalid:{exc}", "path": str(path)}
    rows = payload.get("rows") if isinstance(payload, dict) else []
    if not isinstance(rows, list):
        return {"error": "rank_rows_invalid", "path": str(path)}
    ranked = sorted([row for row in rows if isinstance(row, dict)], key=_gapmer_uniqueness_sort_key)
    for rank, row in enumerate(ranked, start=1):
        row["selection_rank"] = rank
        row["selection_score_components"] = {
            "target_accessibility_min_probability": row.get("target_accessibility_min_probability"),
            "allele_specific": _coerce_bool(row.get("allele_specific")),
            "wildtype_mismatch_count": row.get("wildtype_mismatch_count"),
            "variant_position_in_aso": row.get("variant_position_in_aso"),
            "variant_in_gap": _coerce_bool(row.get("variant_in_gap")),
            "cross_species_pass": _coerce_bool(row.get("cross_species_pass")),
            "worst_species_off_target_gene_count": row.get("worst_species_off_target_gene_count"),
            "worst_species_off_target_expression_risk": row.get("worst_species_off_target_expression_risk"),
            "worst_species_off_target_expression_incomplete": row.get(
                "worst_species_off_target_expression_incomplete"
            ),
            "no_secondary_structure": _coerce_bool(row.get("No_secondary_structure")),
            "isoform_uniqueness_class": row.get("isoform_uniqueness_class"),
            "isoform_uniqueness_score": row.get("isoform_uniqueness_score"),
            "isoform_hit_count": row.get("isoform_hit_count"),
            "isoform_catalog_size": row.get("isoform_catalog_size"),
            "isoform_coverage_fraction": row.get("isoform_coverage_fraction"),
            "target_group_coverage_fraction": row.get("target_group_coverage_fraction"),
            "target_isoform_catalog_size": row.get("target_isoform_catalog_size"),
            "unclassified_isoform_match_count": row.get("unclassified_isoform_match_count"),
            "isoform_group_definitions": row.get("isoform_group_definitions"),
            "isoform_ranking_status": row.get("isoform_ranking_status"),
            "gc_fraction": row.get("GC") if row.get("GC") is not None else row.get("gc_fraction"),
            "phastcons": row.get("Phastcon"),
            "phylop": row.get("PhyloP"),
        }
    payload["rows"] = ranked
    schema = payload.get("schema") if isinstance(payload.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns["selection_rank"] = "number"
    columns["selection_score_components"] = "object"
    schema["columns"] = columns
    payload["schema"] = schema
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "status": "complete",
        "row_count": len(ranked),
        "path": str(path),
        "method": "lexicographic_required_target_evidence_then_worst_species_risk_then_sequence_proxies",
        "ordering": gapmer_selection_order(),
        "rank_field": "selection_rank",
        "scope": "final_eligible_candidates",
        "tie_policy": "Preserve input order when every recorded criterion ties.",
    }


def _compute_steric_regions(
    splice_plan: List[Dict[str, Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Derive genomic spans that cover all unique exon junctions for tiling."""
    from . import splice_plan as splice_planning, splice_sites as site_mapping
    PADDING_BP = 200  # extend into flanking introns when available

    if structured_goal and not splice_plan:
        explicit_targets = site_mapping._normalize_explicit_splice_targets(structured_goal, isoform_transcripts)
        if explicit_targets:
            flanks = structured_goal.get("flanks") if isinstance(structured_goal.get("flanks"), dict) else {}
            flank_up = _coerce_positive_int(flanks.get("up"))
            flank_down = _coerce_positive_int(flanks.get("down"))
            pad_default = 200
            if flank_up is None and flank_down is None:
                flank_up = pad_default
                flank_down = pad_default

            chrom_values = {target.get("chrom") for target in explicit_targets if target.get("chrom")}
            chrom = next(iter(chrom_values)) if len(chrom_values) == 1 else None
            strand_values = {target.get("strand") for target in explicit_targets if target.get("strand")}
            strand = next(iter(strand_values)) if len(strand_values) == 1 else None
            global_start = min(target.get("start") for target in explicit_targets if isinstance(target.get("start"), int))
            global_end = max(target.get("end") for target in explicit_targets if isinstance(target.get("end"), int))
            if isinstance(global_start, int) and isinstance(global_end, int):
                global_start = max(1, global_start - (flank_up or 0))
                global_end = global_end + (flank_down or 0)

            isoform_regions: Dict[str, Dict[str, Any]] = {}
            for idx, target in enumerate(explicit_targets, start=1):
                label = target.get("isoform_label") or f"explicit_{idx}"
                start, end = site_mapping._explicit_target_effective_span(target)
                if not isinstance(start, int) or not isinstance(end, int):
                    continue
                strand_val = target.get("strand") or strand or "+"
                span_start = max(1, start - (flank_up or 0))
                span_end = end + (flank_down or 0)
                if strand_val == "-":
                    acceptor_pos = end
                    donor_pos = start
                else:
                    acceptor_pos = start
                    donor_pos = end
                isoform_regions[label] = {
                    "chrom": target.get("chrom") or chrom,
                    "strand": strand_val,
                    "start": span_start,
                    "end": span_end,
                    "start0": span_start - 1,
                    "site_count": 2,
                    "unique_sites": [
                        {"site": "acceptor", "position": acceptor_pos, "exon_index": target.get("exon_label")},
                        {"site": "donor", "position": donor_pos, "exon_index": target.get("exon_label")},
                    ],
                    "min_exon_index": target.get("exon_label"),
                    "max_exon_index": target.get("exon_label"),
                    "span_basis": "explicit_target",
                }

            return {
                "global_region": {
                    "chrom": chrom,
                    "strand": strand,
                    "start": global_start,
                    "end": global_end,
                    "start0": (global_start - 1) if isinstance(global_start, int) else None,
                    "junction_start": global_start,
                    "junction_end": global_end,
                    "site_count": len(explicit_targets) * 2,
                    "isoforms": sorted(isoform_regions.keys()),
                    "notes": "Explicit user-provided genomic span(s).",
                },
                "isoform_regions": isoform_regions,
            }

    def _intron_bounds(prev_exon: Dict[str, Any], curr_exon: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
        try:
            prev_start = int(prev_exon.get("start"))
            prev_end = int(prev_exon.get("end"))
            curr_start = int(curr_exon.get("start"))
            curr_end = int(curr_exon.get("end"))
        except Exception:
            return None, None

        if prev_end < curr_start:
            intron_start = prev_end + 1
            intron_end = curr_start - 1
        elif curr_end < prev_start:
            intron_start = curr_end + 1
            intron_end = prev_start - 1
        else:
            intron_start = min(prev_start, prev_end, curr_start, curr_end)
            intron_end = max(prev_start, prev_end, curr_start, curr_end)

        if intron_start is not None and intron_end is not None and intron_start <= intron_end:
            return intron_start, intron_end
        return None, None

    unique_entries: List[Tuple[str, Dict[str, Any], str]] = []
    focus_exon_idx: Optional[int] = None
    single_iso_focus = len(isoform_transcripts) == 1
    if structured_goal and isinstance(structured_goal.get("exon_label"), int):
        focus_exon_idx = int(structured_goal["exon_label"])
        if single_iso_focus:
            focus_exon_idx = splice_planning._resolve_authoritative_transcript_exon_ordinal(
                next(iter(isoform_transcripts.values())), focus_exon_idx, structured_goal)

    for entry in splice_plan:
        added_isoforms: Set[str] = set()
        delta_per_isoform = entry.get("delta_per_isoform")
        if isinstance(delta_per_isoform, dict):
            for iso_label, iso_delta in delta_per_isoform.items():
                iso_delta_norm = (iso_delta or "").strip().lower()
                if iso_delta_norm in {"increase", "decrease"}:
                    unique_entries.append((iso_label, entry, iso_delta_norm))
                    added_isoforms.add(iso_label)
        if entry.get("uniqueness") == "unique":
            present_in = entry.get("present_in") or []
            if len(present_in) == 1:
                iso_label = present_in[0]
                if iso_label not in added_isoforms:
                    delta_value = (entry.get("delta_direction") or "").strip().lower()
                    unique_entries.append((iso_label, entry, delta_value))

    if not unique_entries:
        return None

    # Collect per-isoform data and shared chromosome/strand context
    isoform_sites: Dict[str, List[Tuple[Dict[str, Any], str]]] = {}
    chrom: Optional[str] = None
    strand: Optional[str] = None
    for iso_label, entry, iso_delta in unique_entries:
        isoform_sites.setdefault(iso_label, []).append((entry, iso_delta))
        chrom = chrom or entry.get("chrom")
        strand = strand or entry.get("strand")

    if not chrom or not strand:
        for iso_data in isoform_transcripts.values():
            chrom = chrom or iso_data.get("chrom")
            strand = strand or iso_data.get("strand")
            if chrom and strand:
                break

    isoform_regions: Dict[str, Dict[str, Any]] = {}
    per_isoform_positions: List[int] = []
    per_isoform_span_starts: List[int] = []
    per_isoform_span_ends: List[int] = []

    for iso_label, entries in isoform_sites.items():
        iso_data = isoform_transcripts.get(iso_label, {})
        exons_tx = iso_data.get("exons_tx") or []

        exon_indices: List[int] = []
        junction_positions: List[int] = []
        for entry, _iso_delta in entries:
            idx = entry.get("exon_indices", {}).get(iso_label)
            if isinstance(idx, int):
                exon_indices.append(idx)
            pos = entry.get("position")
            if isinstance(pos, (int, float)):
                junction_positions.append(int(pos))
                per_isoform_positions.append(int(pos))

        span_start: Optional[int] = None
        span_end: Optional[int] = None
        span_basis = ""
        exon_index_lookup: Dict[int, Tuple[int, Dict[str, Any]]] = {}
        for order_idx, exon in enumerate(exons_tx):
            idx_val = exon.get("index")
            if isinstance(idx_val, int) and idx_val not in exon_index_lookup:
                exon_index_lookup[idx_val] = (order_idx, exon)

        if exon_indices and exons_tx:
            min_idx = min(exon_indices)
            max_idx = max(exon_indices)
            coords: List[int] = []
            for exon in exons_tx:
                ex_idx = exon.get("index")
                if not isinstance(ex_idx, int):
                    continue
                if min_idx <= ex_idx <= max_idx:
                    start_bp = exon.get("start")
                    end_bp = exon.get("end")
                    if isinstance(start_bp, int):
                        coords.append(start_bp)
                    if isinstance(end_bp, int):
                        coords.append(end_bp)
            if coords:
                span_start = min(coords)
                span_end = max(coords)
                span_basis = "exons"

            if exons_tx and min_idx in exon_index_lookup:
                order_idx, curr_exon = exon_index_lookup[min_idx]
                prev_idx = order_idx - 1
                if prev_idx >= 0:
                    prev_exon = exons_tx[prev_idx]
                    intron_start, intron_end = _intron_bounds(prev_exon, curr_exon)
                    if intron_start is not None:
                        span_start = intron_start if span_start is None else min(span_start, intron_start)
                    if intron_end is not None:
                        span_end = intron_end if span_end is None else max(span_end, intron_end)
            if exons_tx and max_idx in exon_index_lookup:
                order_idx, curr_exon = exon_index_lookup[max_idx]
                next_idx = order_idx + 1
                if next_idx < len(exons_tx):
                    next_exon = exons_tx[next_idx]
                    intron_start, intron_end = _intron_bounds(curr_exon, next_exon)
                    if intron_start is not None:
                        span_start = intron_start if span_start is None else min(span_start, intron_start)
                    if intron_end is not None:
                        span_end = intron_end if span_end is None else max(span_end, intron_end)

        if (span_start is None or span_end is None) and junction_positions:
            span_start = min(junction_positions)
            span_end = max(junction_positions)
            span_basis = span_basis or "junctions"

        if (
            single_iso_focus
            and isinstance(focus_exon_idx, int)
            and exons_tx
            and focus_exon_idx in exon_index_lookup
        ):
            order_idx, target_exon = exon_index_lookup[focus_exon_idx]
            exon_start = target_exon.get("start")
            exon_end = target_exon.get("end")
            if isinstance(exon_start, int) and isinstance(exon_end, int):
                exon_low = min(exon_start, exon_end)
                exon_high = max(exon_start, exon_end)
                left_limit = max(1, exon_low - PADDING_BP)
                right_limit = exon_high + PADDING_BP

                def _classify_intron(bounds: Tuple[Optional[int], Optional[int]]) -> Optional[Tuple[int, int, str]]:
                    if not bounds or bounds[0] is None or bounds[1] is None:
                        return None
                    intr_low = min(bounds[0], bounds[1])
                    intr_high = max(bounds[0], bounds[1])
                    if intr_high <= exon_low:
                        return intr_low, intr_high, "left"
                    if intr_low >= exon_high:
                        return intr_low, intr_high, "right"
                    return None

                prev_idx = order_idx - 1
                next_idx = order_idx + 1
                if prev_idx >= 0:
                    intron = _classify_intron(_intron_bounds(exons_tx[prev_idx], target_exon))
                    if intron:
                        intr_low, intr_high, side = intron
                        if side == "left":
                            left_limit = max(intr_low, exon_low - PADDING_BP)
                        elif side == "right":
                            right_limit = min(intr_high, exon_high + PADDING_BP)
                if next_idx < len(exons_tx):
                    intron = _classify_intron(_intron_bounds(target_exon, exons_tx[next_idx]))
                    if intron:
                        intr_low, intr_high, side = intron
                        if side == "left":
                            left_limit = max(intr_low, exon_low - PADDING_BP)
                        elif side == "right":
                            right_limit = min(intr_high, exon_high + PADDING_BP)

                span_start = left_limit
                span_end = max(span_start + 1, right_limit)
                span_basis = "targeted_exon±200"

        # Always extend padding into flanking introns when exon context is available
        if exon_indices and exons_tx and span_start is not None and span_end is not None:
            min_idx = min(exon_indices)
            max_idx = max(exon_indices)
            low_exon = min(coords) if coords else span_start
            high_exon = max(coords) if coords else span_end
            left_limit = None
            right_limit = None
            if min_idx in exon_index_lookup:
                order_idx, curr_exon = exon_index_lookup[min_idx]
                prev_idx = order_idx - 1
                if prev_idx >= 0:
                    intron = _intron_bounds(exons_tx[prev_idx], curr_exon)
                    if intron[0] is not None:
                        left_limit = intron[0]
            if max_idx in exon_index_lookup:
                order_idx, curr_exon = exon_index_lookup[max_idx]
                next_idx = order_idx + 1
                if next_idx < len(exons_tx):
                    intron = _intron_bounds(curr_exon, exons_tx[next_idx])
                    if intron[1] is not None:
                        right_limit = intron[1]

            padded_start = low_exon - PADDING_BP
            padded_end = high_exon + PADDING_BP
            if left_limit is not None:
                padded_start = max(padded_start, left_limit)
            if right_limit is not None:
                padded_end = min(padded_end, right_limit)
            padded_start = max(1, padded_start)
            if padded_end <= padded_start:
                padded_end = padded_start + 1
            span_start = min(span_start, padded_start)
            span_end = max(span_end, padded_end)

        if span_start is not None:
            per_isoform_span_starts.append(span_start)
        if span_end is not None:
            per_isoform_span_ends.append(span_end)

        isoform_regions[iso_label] = {
            "chrom": iso_data.get("chrom") or chrom,
            "strand": iso_data.get("strand") or strand,
            "start": span_start,
            "end": span_end,
            "start0": (span_start - 1) if isinstance(span_start, int) else None,
            "site_count": len(entries),
            "unique_sites": [
                {
                    "site": entry.get("site"),
                    "position": entry.get("position"),
                    "exon_index": entry.get("exon_indices", {}).get(iso_label),
                    "delta_direction": iso_delta or entry.get("delta_direction"),
                }
                for entry, iso_delta in entries
            ],
            "min_exon_index": min(exon_indices) if exon_indices else None,
            "max_exon_index": max(exon_indices) if exon_indices else None,
            "span_basis": span_basis or None,
        }

    if not isoform_regions:
        return None

    global_start: Optional[int] = None
    global_end: Optional[int] = None

    if per_isoform_span_starts and per_isoform_span_ends:
        global_start = min(per_isoform_span_starts)
        global_end = max(per_isoform_span_ends)
    elif per_isoform_positions:
        global_start = min(per_isoform_positions)
        global_end = max(per_isoform_positions)

    junction_positions = per_isoform_positions[:]
    junction_start = min(junction_positions) if junction_positions else None
    junction_end = max(junction_positions) if junction_positions else None

    target_isoforms: Set[str] = set(isoform_sites.keys())

    return {
        "global_region": {
            "chrom": chrom,
            "strand": strand,
            "start": global_start,
            "end": global_end,
            "start0": (global_start - 1) if isinstance(global_start, int) else None,
            "junction_start": junction_start,
            "junction_end": junction_end,
            "site_count": len(unique_entries),
            "isoforms": sorted(target_isoforms),
            "notes": "Span from first to last targeted splice junction across isoforms.",
        },
        "isoform_regions": isoform_regions,
    }


def _is_terminal_donor(iso_entry: Optional[Dict[str, Any]], exon_idx: Optional[Any]) -> bool:
    if not isinstance(iso_entry, dict):
        return False
    if exon_idx is None:
        return False
    try:
        exon_idx_int = int(exon_idx)
    except Exception:
        return False

    terminal_info = iso_entry.get("snapgene_terminal_info")
    if isinstance(terminal_info, dict):
        if not terminal_info.get("has_utrs"):
            return False
        terminal_idx_set: Set[int] = set()
        for key in ("three_prime_exon_order",):
            value = terminal_info.get(key)
            try:
                if value is not None:
                    terminal_idx_set.add(int(value))
            except Exception:
                continue
        if terminal_idx_set:
            return exon_idx_int in terminal_idx_set

    exons = iso_entry.get("exons_tx") or []
    exon_indices: List[int] = []
    for exon in exons:
        if not isinstance(exon, dict):
            continue
        idx = exon.get("index")
        try:
            exon_indices.append(int(idx))
        except Exception:
            continue
    if not exon_indices:
        return False

    # exons_tx indices follow transcript order on BOTH genomic strands.
    terminal_idx = max(exon_indices)
    return exon_idx_int == terminal_idx


def _model_attribution_from_trace(
    logical_model: str,
    trace: List[Dict[str, Any]],
) -> str:
    attributed_model = get_provider_config(require_credentials=False).resolve_model(logical_model)
    for trace_entry in reversed(trace):
        if not isinstance(trace_entry, dict):
            continue
        responses = trace_entry.get("responses")
        if not isinstance(responses, list):
            continue
        for history_entry in reversed(responses):
            if not isinstance(history_entry, dict):
                continue
            response_meta = history_entry.get("response")
            if not isinstance(response_meta, dict):
                continue
            trace_model = (
                response_meta.get("resolved_model")
                or response_meta.get("model")
                or response_meta.get("requested_model")
            )
            if isinstance(trace_model, str) and trace_model.strip():
                return trace_model.strip()
    return attributed_model
