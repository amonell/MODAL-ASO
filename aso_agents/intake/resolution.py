"""Resolve isoform references and retain the basis for each choice."""

import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    services, splice_plan as splice_planning, strategy as strategy_rules, strategy_report,
    transcript_choice as reference_choice,
)
from .constraints import _normalize_exon_label_collection
from .explicit_targets import _ensure_explicit_splice_target_context
from .normalization import (
    _normalize_splice_aggregate_class, _normalize_splice_objective_scope, _splice_aggregate_class_key,
    _splice_objective_has_transcript_or_artifact_reference,
)
from .programs import _extract_explicit_transcript_accessions_from_text
from .snapgene import _objective_uses_snapgene
from .splice_sites import _apply_explicit_exon_overrides
from .strategy import (
    _default_splice_effect_for_placeholder_check, _is_default_splice_context_transcript_candidate,
    _looks_like_ensembl_transcript_accession, _select_default_splice_context_transcript,
    _splice_objective_has_concrete_isoform_scope, _splice_objective_is_exon_only_placeholder,
    _splice_objectives_are_exon_only_placeholders, _summarize_isoform_transcripts,
)
from .terminal import _prompt_yes_no
from .transcript_choice import (
    _extract_splice_sites, _find_transcript_by_id, _harmonize_snapgene_transcript,
    _prompt_transcript_choice,
)
from .variants import _confidence_requires_confirmation, _transcript_match_requires_confirmation
from aso_agents.annotation_catalog import AnnotationCatalogError, catalog_path, verify_catalogs
from aso_agents.goal_values import (
    normalize_isoform_transcript_confirmation_items as _normalize_isoform_transcript_confirmation_items,
)
from aso_agents.preservation_context import (
    preservation_reference_context, preservation_resolution_objectives, product_goals,
    shared_accession_labels,
)
from aso_agents.species_config import normalize_species
from aso_agents.transcript_choice import rule_choice
from aso_agents.transcript_chooser_agent import (
    delegated_transcript_candidate, EnsemblServiceError, FrozenDependencyUnavailableError,
    local_reference_gene_transcripts, product_catalog, product_comparison, _source_identifier_matches,
    _transcript_reference_identity,
)
from aso_agents.transcript_metadata import resolved_transcript_metadata


def _reconcile_inferred_mane_reference(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    user_evidence_text: str,
) -> bool:
    """Bind an unaccessioned MANE request to the installed annotation.

    Transcript IDs written by intake are model inferences unless the original
    user or an external clarification actually supplied them.  This applies
    to design and evaluation programs as well as splice objectives.
    """
    evidence = str(user_evidence_text or "")
    if "mane select" not in evidence.casefold():
        return False
    if _extract_explicit_transcript_accessions_from_text(evidence):
        return False
    gene = str(structured_goal.get("gene_symbol") or "").strip()
    gene_id = str(structured_goal.get("gene_id") or "").strip()
    species = str(structured_goal.get("species") or "").strip()
    if not gene or not species:
        return False
    transcripts = local_reference_gene_transcripts(
        species, gene_id=gene_id, gene_symbol=gene,
    )
    selected = [
        item for item in transcripts
        if item.get("is_mane_select") and item.get("versioned_id")
    ]
    if len(selected) != 1:
        return False
    selected_id = str(selected[0]["versioned_id"])
    transcript_fields = {
        "transcript_id", "target_transcript_id", "reference_transcript_id",
        "ensembl_transcript_id", "reference_accession",
    }
    inferred: Set[str] = set()

    def _collect(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in transcript_fields and isinstance(item, str):
                    candidate = item.strip()
                    if candidate and candidate != selected_id and (
                        _looks_like_ensembl_transcript_accession(candidate)
                        or candidate.upper().startswith(("NM_", "NR_", "XM_", "XR_"))
                    ):
                        inferred.add(candidate)
                elif isinstance(item, (dict, list)):
                    _collect(item)
        elif isinstance(value, list):
            for item in value:
                _collect(item)

    for field in (
        "transcript_id", "design_programs", "evaluation_targets",
        "splice_isoform_objectives", "steric_design_jobs",
    ):
        if field in structured_goal:
            _collect({field: structured_goal[field]})
    if len({item.split(".", 1)[0].casefold() for item in inferred}) > 1:
        # Distinct inferred IDs may encode distinct biological objectives in
        # any task family; do not collapse them into one MANE reference.
        return False
    old_ids = sorted(inferred)
    if old_ids:
        old_ids_folded = {item.casefold() for item in old_ids}
        def _replace(value: Any) -> Any:
            if isinstance(value, dict):
                for key, item in value.items():
                    value[key] = _replace(item)
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    value[index] = _replace(item)
            elif isinstance(value, str) and value.casefold() in old_ids_folded:
                return selected_id
            return value
        _replace(structured_goal)
        _replace(final_payload)
    for container in (structured_goal, final_payload):
        primary_targets = [
            item for item in container.get("evaluation_targets") or []
            if isinstance(item, dict) and item.get("objective_type") == "primary_outcome"
        ]
        if len(primary_targets) == 1:
            primary = primary_targets[0]
            current = str(primary.get("transcript_id") or "").strip()
            if current and not _looks_like_ensembl_transcript_accession(current) and not current.upper().startswith(("NM_", "NR_", "XM_", "XR_")):
                primary["transcript_id"] = selected_id
        container["transcript_id"] = selected_id
        if str(container.get("isoform_scope_source") or "") == "user_specified":
            container["isoform_scope_source"] = "reference_annotation"
        lock = container.get("transcript_lock")
        lock_value = str(lock.get("value") or "").strip() if isinstance(lock, dict) else ""
        if isinstance(lock, dict) and (
            str(lock.get("source") or "") in {"user_request", "explicit_request_text"}
            or (lock_value and not _looks_like_ensembl_transcript_accession(lock_value)
                and not lock_value.upper().startswith(("NM_", "NR_", "XM_", "XR_")))
        ):
            container.pop("transcript_lock", None)
            if container.get("transcript_policy") == "user_locked":
                container.pop("transcript_policy", None)
    final_payload.setdefault("isoform_resolution_notes", {})["mane_reference_attested"] = {
        "discarded_model_accessions": old_ids,
        "selected_transcript_id": selected_id,
        "source": str(selected[0].get("reference_annotation") or "local_gtf"),
    }
    if isinstance(final_payload.get("structured_goal"), dict):
        final_payload["structured_goal"] = deepcopy(structured_goal)
    return True


def _reconcile_inferred_splice_reference(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    transcripts: List[Dict[str, Any]],
    user_evidence_text: str,
) -> None:
    """Keep model-selected splice references within the resolved gene catalog.

    The intake model may populate a concrete accession while the user names
    only a transcript policy (for example MANE Select). An accession absent
    from the same-gene catalog is not user supplied merely because the model
    wrote ``isoform_scope_source=user_specified``. Reconcile only the safe
    single-reference case; multiple distinct invalid IDs require clarification.
    """
    objectives = structured_goal.get("splice_isoform_objectives")
    if not isinstance(objectives, list):
        return
    fields = (
        "ensembl_transcript_id", "transcript_id", "target_transcript_id",
        "reference_transcript_id", "reference_accession", "isoform_label",
    )
    inferred: Set[str] = set()
    for objective in objectives:
        if not isinstance(objective, dict):
            continue
        for field in fields:
            value = str(objective.get(field) or "").strip()
            if _looks_like_ensembl_transcript_accession(value):
                if _find_transcript_by_id(transcripts, value) is None:
                    inferred.add(value)
    if not inferred:
        return

    # Live catalogs can advance a transcript version while the configured
    # annotation still contains the exact requested version. Resolve against
    # that same-gene annotation before declaring a user identity invalid. This
    # is the reference source used by get_transcript_structure downstream.
    species = str(structured_goal.get('species') or '').strip()
    gene = str(structured_goal.get('gene_symbol') or '').strip()
    if species and gene:
        local = local_reference_gene_transcripts(
            species, gene_id=str(structured_goal.get('gene_id') or ''), gene_symbol=gene)
        restored = []
        for value in sorted(inferred):
            match = _find_transcript_by_id(local, value)
            if match is not None:
                transcripts.append(deepcopy(match))
                restored.append({'requested_transcript_id':value,
                                 'reference_annotation':match.get('reference_annotation'),
                                 'versioned_id':match.get('versioned_id')})
        if restored:
            final_payload.setdefault('isoform_resolution_notes', {})['exact_local_references'] = restored
            inferred -= {item['requested_transcript_id'] for item in restored}
        if not inferred:
            return

    if any(isinstance(obj, dict) and catalog_path(obj, structured_goal)
           and str(obj.get("transcript_id") or "").strip() in inferred for obj in objectives):
        raise AnnotationCatalogError("names a transcript absent from the resolved gene. Check the gene and transcript version.")

    user_accessions = {
        value.split(".", 1)[0].casefold()
        for value in _extract_explicit_transcript_accessions_from_text(user_evidence_text)
    }
    if any(value.split(".", 1)[0].casefold() in user_accessions for value in inferred):
        raise RuntimeError(
            "isoform_resolution_failed: user-supplied transcript accession conflicts with the resolved gene transcript catalog"
        )
    if len(inferred) != 1:
        raise RuntimeError(
            "isoform_resolution_failed: multiple model-inferred transcript references are absent from the resolved gene catalog"
        )
    if len(objectives) != 1:
        # A mixed set can intentionally name one concrete reference beside a
        # separate default exon objective. Rewriting that concrete scope would
        # collapse distinct biological objectives, so retain existing behavior.
        return

    selected = _select_default_splice_context_transcript(transcripts)
    requested_mane = "mane select" in str(user_evidence_text or "").casefold()
    if requested_mane:
        selected = next(
            (entry for entry in transcripts if _is_default_splice_context_transcript_candidate(entry)
             and (entry.get("is_mane_select") or entry.get("mane_select"))),
            None,
        )
    selected_id = str((selected or {}).get("id") or "").strip()
    if not selected_id:
        raise RuntimeError(
            "isoform_resolution_failed: no annotated transcript satisfies the requested reference policy"
        )
    old_id = next(iter(inferred))

    def _replace(value: Any) -> Any:
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = _replace(item)
            return value
        if isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = _replace(item)
            return value
        if isinstance(value, str) and value.casefold() == old_id.casefold():
            return selected_id
        return value

    _replace(structured_goal)
    _replace(final_payload)
    for container in (structured_goal, final_payload):
        if str(container.get("isoform_scope_source") or "") == "user_specified":
            container["isoform_scope_source"] = "reference_annotation"
        lock = container.get("transcript_lock")
        if isinstance(lock, dict) and str(lock.get("source") or "") in {
            "user_request", "explicit_request_text",
        } and str(lock.get("value") or "").casefold() == selected_id.casefold():
            container.pop("transcript_lock", None)
            if container.get("transcript_policy") == "user_locked":
                container.pop("transcript_policy", None)
    final_payload.setdefault("isoform_resolution_notes", {})["inferred_reference_reconciled"] = {
        "discarded_model_accession": old_id,
        "selected_transcript_id": selected_id,
        "source": "resolved_gene_transcript_catalog",
    }


def _resolve_isoform_transcripts(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    allow_interactive: bool = True,
    *,
    user_request: Optional[str] = None,
    user_evidence_text: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    # A confirmed selection takes precedence over any cached inferred reference.
    # Apply before testing the resolution lock or reusing existing entries.
    from aso_agents.clarification_identity import (
        apply_confirmed_transcript_identities, declared_product_scope, unclaimed_products,
    )
    confirmations = _normalize_isoform_transcript_confirmation_items(
        structured_goal.get("isoform_transcript_confirmations")
        or final_payload.get("isoform_transcript_confirmations"))
    for container in (structured_goal, final_payload):
        apply_confirmed_transcript_identities(container, confirmations)
    explicit_context = _ensure_explicit_splice_target_context(structured_goal, final_payload)
    isoform_objectives = structured_goal.get("splice_isoform_objectives") or final_payload.get("splice_isoform_objectives") or []
    preservation_objectives = preservation_resolution_objectives(structured_goal)
    resolution_objectives = [*isoform_objectives, *preservation_objectives]
    product_scope = declared_product_scope(user_request or user_evidence_text, isoform_objectives)
    has_explicit_targets = bool(explicit_context) or bool(structured_goal.get("explicit_splice_targets"))
    if not resolution_objectives and not has_explicit_targets:
        return {}

    existing_isoforms = structured_goal.get("isoform_transcripts")
    if (
        structured_goal.get("isoform_resolution_locked")
        and not product_scope
        and isinstance(existing_isoforms, dict)
        and existing_isoforms
        and all(ref["resolution_status"] == "resolved" for ref in preservation_reference_context(structured_goal, existing_isoforms))
    ):
        verify_catalogs(structured_goal, resolution_objectives, existing_isoforms)
        from aso_agents.exon_nomenclature_context import prepare_goal_exon_nomenclature
        prepare_goal_exon_nomenclature(structured_goal)
        from aso_agents.exon_identity_clarification import require_resolved_exon_identities
        require_resolved_exon_identities(structured_goal)
        splice_plan, splice_comparisons = splice_planning._compute_splice_site_plan(
            isoform_objectives,
            existing_isoforms,
            structured_goal,
        )
        steric_regions = strategy_rules._compute_steric_regions(splice_plan, existing_isoforms, structured_goal)
        strategy_analysis = strategy_report._generate_splice_strategy_analysis(
            structured_goal,
            existing_isoforms,
            splice_plan,
            isoform_objectives,
            user_request=user_request,
        )
        result: Dict[str, Any] = {
            "isoform_transcripts": existing_isoforms,
            "splice_site_plan": splice_plan,
        }
        if splice_comparisons:
            result["splice_site_comparisons"] = splice_comparisons
        if steric_regions:
            result["steric_regions"] = steric_regions
        if isinstance(strategy_analysis, dict):
            if strategy_analysis.get("error"):
                result["splice_strategy_analysis_error"] = strategy_analysis
            else:
                result["splice_strategy_analysis"] = strategy_analysis
        final_payload["isoform_resolution"] = result
        return result

    if not resolution_objectives:
        if isinstance(existing_isoforms, dict) and existing_isoforms:
            _apply_explicit_exon_overrides(structured_goal, existing_isoforms)
            from aso_agents.exon_nomenclature_context import prepare_goal_exon_nomenclature
            prepare_goal_exon_nomenclature(structured_goal)
            from aso_agents.exon_identity_clarification import require_resolved_exon_identities
            require_resolved_exon_identities(structured_goal)
            skip_splice_strategy = strategy_rules._should_skip_splice_strategy(structured_goal)
            splice_plan: List[Dict[str, Any]] = []
            splice_comparisons: List[Dict[str, Any]] = []
            steric_regions: Optional[Dict[str, Any]] = None
            strategy_analysis: Optional[Dict[str, Any]] = None
            if not skip_splice_strategy:
                splice_plan, splice_comparisons = splice_planning._compute_splice_site_plan(
                    [],
                    existing_isoforms,
                    structured_goal,
                )
                steric_regions = strategy_rules._compute_steric_regions(splice_plan, existing_isoforms, structured_goal)
                strategy_analysis = strategy_report._generate_splice_strategy_analysis(
                    structured_goal,
                    existing_isoforms,
                    splice_plan,
                    [],
                    user_request=user_request,
                )

            result = {
                "isoform_transcripts": _summarize_isoform_transcripts(existing_isoforms),
                "splice_site_plan": splice_plan,
            }
            if splice_comparisons:
                result["splice_site_comparisons"] = splice_comparisons
            if steric_regions:
                result["steric_regions"] = steric_regions
            if isinstance(strategy_analysis, dict):
                if strategy_analysis.get("error"):
                    result["splice_strategy_analysis_error"] = strategy_analysis
                else:
                    result["splice_strategy_analysis"] = strategy_analysis
            final_payload["isoform_resolution"] = result
            return result
        return {}

    if (
        _splice_objectives_are_exon_only_placeholders(structured_goal)
        and not has_explicit_targets
        and not preservation_objectives
        and not (isinstance(existing_isoforms, dict) and existing_isoforms)
    ):
        structured_goal.setdefault("isoform_scope_source", "default_exon_splice_context")
        final_payload["isoform_scope_source"] = structured_goal["isoform_scope_source"]
        return {}

    species = normalize_species(structured_goal.get("species"))
    structured_goal["species"] = species
    gene = structured_goal.get("gene_symbol")
    if not gene:
        print("Gene symbol missing; skipping isoform resolution.")
        return None
    gene_id = structured_goal.get("gene_id")

    try:
        tx_listing = services.list_transcripts(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception as exc:  # pragma: no cover - network
        print(f"Failed to list transcripts for {gene}: {exc}")
        return None

    if isinstance(tx_listing, dict) and tx_listing.get("error"):
        print(f"Transcript listing error: {tx_listing.get('error')}")
        return None

    transcripts = tx_listing.get("transcripts") or []
    if not transcripts:
        print("No transcripts returned; skipping isoform resolution.")
        return None

    _reconcile_inferred_splice_reference(
        structured_goal,
        final_payload,
        transcripts,
        str(user_evidence_text if user_evidence_text is not None else user_request or ""),
    )
    # The reconciliation can replace an inferred objective identifier. Continue
    # with the updated objective tree rather than the pre-reconciliation alias.
    isoform_objectives = structured_goal.get("splice_isoform_objectives") or []
    resolution_objectives = [*isoform_objectives, *preservation_objectives]

    isoform_transcripts: Dict[str, Dict[str, Any]] = {}
    match_records: Dict[str, Dict[str, Any]] = {}
    recognized_isoforms: Set[str] = set()
    unresolved_details: Dict[str, str] = {}
    resolution_notes = final_payload.setdefault("isoform_resolution_notes", {})
    pending_confirmations: List[Dict[str, Any]] = []
    confirmation_items = _normalize_isoform_transcript_confirmation_items(
        structured_goal.get("isoform_transcript_confirmations")
        or final_payload.get("isoform_transcript_confirmations")
    )
    confirmation_by_isoform = {
        item["isoform_label"]: item for item in confirmation_items if item.get("isoform_label")
    }
    if product_scope:
        ids = next(iter(product_scope.values()))
        catalog = product_catalog(transcripts, ids)
        if not catalog:
            raise RuntimeError("isoform_resolution_failed: each declared product must match exactly "
                               "one transcript in the gene catalog, including any requested version")
        resolution_notes["declared_product_ids"] = list(ids)

    preseeded = structured_goal.get("preseeded_isoform_transcripts") or final_payload.get("preseeded_isoform_transcripts") or {}
    if isinstance(preseeded, dict):
        for iso_label, entry in preseeded.items():
            isoform_transcripts[iso_label] = entry
            recognized_isoforms.add(iso_label)
            match_records[iso_label] = {
                "method": entry.get("metadata", {}).get("source", "preseeded"),
                "confidence": "user_provided",
                "rationale": (
                    f"Derived from SnapGene file {entry.get('metadata', {}).get('snapgene_path')}"
                    if entry.get("metadata", {}).get("snapgene_path")
                    else "Provided via pre-seeded isoform transcript"
                ),
            }
        if preseeded:
            resolution_notes["preseeded_isoforms"] = list(preseeded.keys())

    objective_labels = {
        str(obj.get("isoform_label") or "").strip()
        for obj in resolution_objectives
        if isinstance(obj, dict) and str(obj.get("isoform_label") or "").strip()
    }
    if isinstance(existing_isoforms, dict):
        for iso_label, entry in existing_isoforms.items():
            iso_label_str = str(iso_label).strip()
            if not iso_label_str or iso_label_str not in objective_labels or iso_label_str in isoform_transcripts:
                continue
            if iso_label_str in product_scope:
                # Recheck both membership and delegation against the current
                # request and catalog, including after a resumed clarification.
                continue
            if not isinstance(entry, dict):
                continue
            isoform_transcripts[iso_label_str] = deepcopy(entry)
            metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
            match_records[iso_label_str] = {
                "method": str(metadata.get("source") or "existing_context"),
                "confidence": "resolver_inferred",
                "rationale": "Reused pre-materialized isoform transcript from existing structured goal context.",
            }
            recognized_isoforms.add(iso_label_str)

    def _find_transcript(candidate_id: str) -> Optional[Dict[str, Any]]:
        return _find_transcript_by_id(transcripts, candidate_id)

    def _extract_stable_transcript_id(text: Any) -> Optional[str]:
        if not text:
            return None
        if isinstance(text, str):
            match = re.search(r"(ENS[A-Z]*T\d+(?:\.\d+)?)", text, re.IGNORECASE)
            if match:
                return match.group(1)
            return text.strip() or None
        return None

    def _is_ensembl_transcript_id(text: Any) -> bool:
        return bool(re.fullmatch(r"ENS[A-Z]*T\d+(?:\.\d+)?", str(text or "").strip(), flags=re.IGNORECASE))

    def _looks_like_external_accession(text: Any) -> bool:
        return bool(re.fullmatch(r"(?:N[MR]|X[MR])_\d+(?:\.\d+)?", str(text or "").strip(), flags=re.IGNORECASE))

    def _external_accession_values(objective: Dict[str, Any], isoform_label: Any) -> List[str]:
        values: List[str] = []
        for raw in (
            isoform_label,
            objective.get("transcript_id"),
            objective.get("target_transcript_id"),
            objective.get("transcript"),
            objective.get("reference_accession"),
        ):
            text = str(raw or "").strip()
            if text and text not in values and _looks_like_external_accession(text):
                values.append(text)
        return values

    def _aggregate_isoform_class_reason(objective: Dict[str, Any], isoform_label: Any) -> str:
        if not isinstance(objective, dict):
            return ""
        scope = _normalize_splice_objective_scope(objective.get("objective_scope"))
        aggregate_class = _normalize_splice_aggregate_class(objective.get("aggregate_class"), objective)
        if scope != "aggregate_class" and not aggregate_class:
            return ""
        return (
            "Objective is an aggregate isoform class. Its reference identifies the exon context; "
            "membership remains a qualitative class."
        )

    def _resolution_interval_context() -> List[Dict[str, Any]]:
        intervals: List[Dict[str, Any]] = []

        def _add_interval(raw: Any, *, source: str) -> None:
            if not isinstance(raw, dict):
                return
            chrom = str(raw.get("chrom") or raw.get("seq_region_name") or "").strip()
            strand = str(raw.get("strand") or "").strip()
            try:
                start0 = int(raw.get("start"))
                end0 = int(raw.get("end"))
            except Exception:
                return
            if not chrom or end0 <= start0:
                return
            intervals.append(
                {
                    "chrom": chrom.removeprefix("chr"),
                    "start1": start0 + 1,
                    "end1": end0,
                    "strand": strand,
                    "source": source,
                    "name": raw.get("name") or raw.get("label"),
                }
            )

        for target in final_payload.get("evaluation_targets") or structured_goal.get("evaluation_targets") or []:
            _add_interval(target, source="evaluation_targets")
        for target in structured_goal.get("explicit_splice_targets") or final_payload.get("explicit_splice_targets") or []:
            _add_interval(target, source="explicit_splice_targets")
        for constraint in structured_goal.get("region_constraints") or final_payload.get("region_constraints") or []:
            if not isinstance(constraint, dict):
                continue
            for interval in constraint.get("intervals_bed0_half_open") or []:
                if isinstance(interval, dict):
                    interval_with_strand = dict(interval)
                    interval_with_strand.setdefault("strand", constraint.get("strand"))
                    _add_interval(interval_with_strand, source=str(constraint.get("constraint_id") or "region_constraints"))
        deduped: List[Dict[str, Any]] = []
        seen: Set[Tuple[str, int, int, str]] = set()
        for interval in intervals:
            key = (
                str(interval["chrom"]),
                int(interval["start1"]),
                int(interval["end1"]),
                str(interval.get("strand") or ""),
            )
            if key not in seen:
                seen.add(key)
                deduped.append(interval)
        return deduped

    def _match_external_accession_by_interval_context(accession: str) -> Optional[Dict[str, Any]]:
        if not _looks_like_external_accession(accession):
            return None
        intervals = _resolution_interval_context()
        if not intervals:
            return None
        prefer_terminal = "utr3" in str(structured_goal.get("target_region") or final_payload.get("target_region") or "").lower()
        scored: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
        for tx in transcripts:
            if not isinstance(tx, dict):
                continue
            tx_chrom = str(tx.get("seq_region_name") or "").strip().removeprefix("chr")
            tx_strand = "+" if int(tx.get("strand") or 1) == 1 else "-"
            try:
                tx_start = int(tx.get("start"))
                tx_end = int(tx.get("end"))
            except Exception:
                continue
            terminal_start = tx.get("three_prime_terminal_exon_start")
            terminal_end = tx.get("three_prime_terminal_exon_end")
            try:
                terminal_start_i = int(terminal_start) if terminal_start is not None else None
                terminal_end_i = int(terminal_end) if terminal_end is not None else None
            except Exception:
                terminal_start_i = None
                terminal_end_i = None

            locus_contains = 0
            terminal_contains = 0
            locus_overlaps = 0
            terminal_overlaps = 0
            for interval in intervals:
                if str(interval["chrom"]) != tx_chrom:
                    continue
                interval_strand = str(interval.get("strand") or "").strip()
                if interval_strand in {"+", "-"} and interval_strand != tx_strand:
                    continue
                start1 = int(interval["start1"])
                end1 = int(interval["end1"])
                if tx_start <= start1 and end1 <= tx_end:
                    locus_contains += 1
                if max(tx_start, start1) <= min(tx_end, end1):
                    locus_overlaps += 1
                if terminal_start_i is not None and terminal_end_i is not None:
                    if terminal_start_i <= start1 and end1 <= terminal_end_i:
                        terminal_contains += 1
                    if max(terminal_start_i, start1) <= min(terminal_end_i, end1):
                        terminal_overlaps += 1
            if locus_overlaps <= 0 and terminal_overlaps <= 0:
                continue
            score = (
                terminal_contains * (1000 if prefer_terminal else 300)
                + terminal_overlaps * (100 if prefer_terminal else 30)
                + locus_contains * 40
                + locus_overlaps * 5
                + (50 if bool(tx.get("is_mane_select")) else 0)
                + (25 if bool(tx.get("is_canonical")) else 0)
                + (10 if str(tx.get("biotype") or "") == "protein_coding" else 0)
            )
            evidence = {
                "interval_count": len(intervals),
                "locus_contains": locus_contains,
                "locus_overlaps": locus_overlaps,
                "terminal_contains": terminal_contains,
                "terminal_overlaps": terminal_overlaps,
                "prefer_terminal": prefer_terminal,
            }
            scored.append((score, tx, evidence))
        if not scored:
            return None
        scored.sort(
            key=lambda item: (
                -item[0],
                -int(bool(item[1].get("is_mane_select"))),
                -int(bool(item[1].get("is_canonical"))),
                str(item[1].get("id") or ""),
            )
        )
        _score, tx_record, evidence = scored[0]
        confidence = (
            "high"
            if evidence["terminal_contains"] == evidence["interval_count"]
            else "medium"
            if evidence["locus_contains"] == evidence["interval_count"]
            else "low"
        )
        return {
            "transcript_id": tx_record.get("id"),
            "method": "external_accession_interval_context",
            "confidence": confidence,
            "rationale": (
                f"External accession {accession} did not resolve to an Ensembl transcript ID via xrefs; "
                f"selected {tx_record.get('id')} because the same-gene transcript context covers "
                f"{evidence['terminal_contains']}/{evidence['interval_count']} intervals in the 3' terminal exon "
                f"and {evidence['locus_contains']}/{evidence['interval_count']} intervals in the transcript locus."
            ),
            "interval_context": evidence,
        }

    def _ingest_selection(
        isoform_label: str,
        tx_record: Dict[str, Any],
        *,
        method: str,
        confidence: Optional[str],
        rationale: Optional[str],
        note: Optional[str] = None,
        required_exon_labels: Optional[Set[int]] = None,
        requested_reference_id: Optional[str] = None,
    ) -> bool:
        tx_id = tx_record.get("id") or tx_record.get("transcript_id")
        if not tx_id:
            print(f"Transcript record missing ID for isoform '{isoform_label}'.")
            return False
        try:
            structure = reference_choice._fetch_transcript_structure(requested_reference_id or tx_id)
        except EnsemblServiceError:
            raise
        except Exception as exc:
            print(f"Error retrieving transcript {tx_id} for '{isoform_label}': {exc}")
            return False

        if requested_reference_id and not _source_identifier_matches(structure, requested_reference_id):
            return False
        if required_exon_labels:
            observed_exons = {
                label
                for exon in structure.get("exons_tx") or []
                if isinstance(exon, dict)
                for label in _normalize_exon_label_collection(exon.get("index"))
            }
            if not required_exon_labels.issubset(observed_exons):
                print(f"Transcript {tx_id} does not contain every requested reference exon.")
                return False
        sites = _extract_splice_sites(structure)
        strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
        isoform_transcripts[isoform_label] = {
            "transcript_id": tx_id,
            **_transcript_reference_identity(structure),
            "metadata": resolved_transcript_metadata(structure, tx_record),
            "sites": sites,
            "exons_tx": structure.get("exons_tx") or [],
            "chrom": structure.get("seq_region_name"),
            "strand": strand_char,
        }
        match_info: Dict[str, Any] = {
            "method": method,
            "confidence": confidence,
            "rationale": rationale,
            "requested_label": isoform_label,
        }
        if note:
            match_info["note"] = note
        if method == "user_provided_transcript_id":
            identifier = isoform_transcripts[isoform_label].get("versioned_id") or tx_id
            resolved = rule_choice(structured_goal, identifier)
            if resolved:
                match_info = {**resolved, "requested_label": isoform_label}
        match_records[isoform_label] = match_info
        recognized_isoforms.add(isoform_label)
        return True

    def _build_isoform_summary(
        isoforms: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        isoform_summary: Dict[str, Dict[str, Any]] = {}
        for label, data in isoforms.items():
            summary = {
                "transcript_id": data["transcript_id"],
                "metadata": data.get("metadata"),
                "chrom": data.get("chrom"),
                "strand": data.get("strand"),
                "exon_count": len(data.get("exons_tx") or []),
            }
            if data.get("exons_tx"):
                summary["exons_tx"] = data.get("exons_tx")
            if data.get("sites"):
                summary["sites"] = data.get("sites")
            if "snapgene_terminal_info" in data:
                summary["snapgene_terminal_info"] = data.get("snapgene_terminal_info")
            if match_records.get(label):
                summary["match_info"] = match_records[label]
            isoform_summary[label] = summary
        return isoform_summary

    def _queue_pending_confirmation(
        isoform_label: str,
        tx_record: Dict[str, Any],
        *,
        method: Optional[str],
        confidence: Optional[str],
        rationale: Optional[str],
        evidence_summary: Optional[str] = None,
        evidence_refs: Optional[List[str]] = None,
        requires_confirmation: Optional[bool] = None,
        error: Optional[str] = None,
    ) -> None:
        tx_id = str(tx_record.get("id") or tx_record.get("transcript_id") or "").strip()
        if not tx_id:
            return
        item: Dict[str, Any] = {
            "isoform_label": isoform_label,
            "suggested_transcript_id": tx_id,
            "method": str(method or "auto").strip() or "auto",
            "confidence": str(confidence or "unknown").strip() or "unknown",
        }
        display_name = str(tx_record.get("display_name") or "").strip()
        description = str(tx_record.get("description") or "").strip()
        if display_name:
            item["display_name"] = display_name
        # Carry lookup provenance with this candidate, without exposing a local path.
        if not error and tx_record in transcripts:
            source = "Ensembl"
            if tx_record.get("reference_source") == "local_gtf" or tx_record.get("reference_annotation"):
                release = re.search(r"gencode[._-](vM?\d+)\b",
                                    str(tx_record.get("reference_annotation") or ""), re.I)
                source = f"GENCODE {release[1]}" if release else "the local transcript annotation"
            item["lookup_source"] = source
            item["versioned_id"] = _transcript_reference_identity(tx_record).get("versioned_id") or tx_id
            # Only annotate an explicit match to the requested feature. Neither
            # MANE nor canonical status by itself establishes a default.
            for flag, feature in (("is_mane_select", "MANE Select"), ("is_canonical", "canonical")):
                if tx_record.get(flag) is True and re.search(rf"\b{feature}\b", isoform_label, re.I):
                    item["feature"] = f"the {feature} transcript"
                    item["selection_reason"] = f"its {feature} label matches the feature you named"
                    item["equal_matches"] = sum(t.get(flag) is True for t in transcripts) > 1
                    break
        if description:
            item["description"] = description
        if rationale:
            item["rationale"] = str(rationale).strip()
        if evidence_summary:
            item["evidence_summary"] = str(evidence_summary).strip()
        normalized_evidence_refs = list(
            dict.fromkeys(
                str(value).strip()
                for value in (evidence_refs or [])
                if str(value).strip()
            )
        )
        if normalized_evidence_refs:
            item["evidence_refs"] = normalized_evidence_refs
        if requires_confirmation is not None:
            item["requires_confirmation"] = bool(requires_confirmation)
        if error:
            item["error"] = str(error).strip()
        pending_confirmations.append(item)

    def _prompt_low_confidence_decision(
        isoform_label: str,
        current_record: Dict[str, Any],
        method: str,
        confidence: Optional[str],
        rationale: Optional[str],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str], Optional[str], Optional[str]]:
        tx_id = current_record.get("id") or current_record.get("transcript_id")
        display_name = current_record.get("display_name") or ""
        description = current_record.get("description") or ""
        if tx_id:
            print(f"\nSuggested transcript for '{isoform_label}': {tx_id}")
            if display_name:
                print(f"  Name: {display_name}")
            if description:
                print(f"  Description: {description}")
        print(
            f"\nAuto-match confidence for isoform '{isoform_label}' is {confidence or 'unknown'}."
        )
        if rationale:
            print(f"  Rationale: {rationale}")
        print(
            "Press Enter to accept the auto-match, type 'other' to browse transcripts,"
            " paste a transcript ID to override, or type 'skip' to omit this isoform."
        )

        while True:
            response = input(f"Selection for '{isoform_label}': ").strip()
            if not response:
                print(
                    f"Keeping auto-matched transcript {current_record.get('id')} for '{isoform_label}'."
                )
                return current_record, method, confidence, rationale, "User accepted low-confidence auto match."

            lowered = response.lower()
            if lowered in {"skip", "omit"}:
                return None, None, None, None, "User skipped low-confidence auto match."

            if lowered in {"list", "choose", "pick"}:
                candidate, action = _prompt_transcript_choice(isoform_label, transcripts)
                if action == "back":
                    continue
            else:
                candidate = _find_transcript(response)
                if not candidate:
                    print(
                        "Transcript not recognized. Enter an Ensembl ID, type 'other' to browse,"
                        " or 'skip' to omit."
                    )
                    continue

            if candidate:
                print(f"Selected transcript {candidate.get('id')} for '{isoform_label}'.")
                return (
                    candidate,
                    "interactive",
                    "user_selected",
                    "User selected transcript after low-confidence warning.",
                    None,
                )

    def _prompt_manual_selection(
        isoform_label: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str], Optional[str], Optional[str]]:
        print(
            f"\nProvide a transcript for isoform '{isoform_label}' or choose from the suggestions."
        )
        print("Type 'other' to browse candidates, paste an Ensembl transcript ID, or type 'skip' to omit.")

        while True:
            choice = input(f"Transcript for '{isoform_label}': ").strip()
            if not choice or choice.lower() in {"other", "list", "choose", "pick"}:
                candidate, action = _prompt_transcript_choice(isoform_label, transcripts)
                if action == "back":
                    continue
            elif choice.lower() in {"skip", "omit"}:
                return None, None, None, None, "User skipped manual transcript selection."
            else:
                candidate = _find_transcript(choice)
                if not candidate:
                    print(
                        f"Transcript '{choice}' not found; type 'other' to browse or 'skip' to omit."
                    )
                    continue

            if candidate:
                print(f"Selected transcript {candidate.get('id')} for '{isoform_label}'.")
                return (
                    candidate,
                    "interactive",
                    "user_selected",
                    "User selected transcript manually.",
                    None,
                )

    def _prompt_auto_match_confirmation(
        isoform_label: str,
        tx_record: Dict[str, Any],
        method: str,
        rationale: Optional[str],
        evidence_summary: Optional[str] = None,
    ) -> str:
        tx_id = tx_record.get("id") or tx_record.get("transcript_id") or "unknown"
        display_name = tx_record.get("display_name") or ""
        description = tx_record.get("description") or ""
        print(
            f"\nAuto-matched isoform '{isoform_label}' to transcript {tx_id}"
            f" (method={method})."
        )
        if display_name:
            print(f"  Name: {display_name}")
        if description:
            print(f"  Description: {description}")
        if rationale:
            print(f"  Rationale: {rationale}")
        if evidence_summary:
            print(f"  Evidence: {evidence_summary}")
        print(
            "Use this transcript? Enter 'y' to accept, 'other' to choose another transcript,"
            " 'skip' to omit this isoform for now, or type 'upload' if you'd rather supply a SnapGene file for this isoform."
        )
        while True:
            response = input("Accept this auto-match? [Y/other/upload/skip]: ").strip().lower()
            if not response or response in {"y", "yes"}:
                return "accept"
            if response in {"other", "list", "choose", "pick"}:
                return "list"
            if response in {"upload", "snapgene"}:
                print(
                    "To use a SnapGene reference, rerun goal intake with the .dna/.gb path in your request"
                    " (or set snapgene_path) so it can be ingested automatically."
                )
                return "upload"
            if response in {"skip", "omit"}:
                return "skip"
            print("Please answer 'y' to accept, 'other' to choose manually, 'upload' to supply a SnapGene file, or 'skip' to omit this isoform.")

    transcript_lock = (
        structured_goal.get("transcript_lock")
        if isinstance(structured_goal.get("transcript_lock"), dict)
        else {}
    )
    locked_transcript = str(transcript_lock.get("value") or "").strip()
    locked_transcript_kind = str(transcript_lock.get("kind") or "").strip().lower()
    if (
        str(structured_goal.get("transcript_policy") or "").strip().lower()
        == "user_locked"
        and locked_transcript_kind == "explicit_id"
        and locked_transcript
        # RefSeq accessions use the external mapping and verification path.
        # Comparing them directly with Ensembl IDs creates spurious missing records.
        and not _looks_like_external_accession(locked_transcript)
    ):
        locked_base = locked_transcript.partition(".")[0]
        resolution_label = locked_transcript
        for objective in isoform_objectives:
            if not isinstance(objective, dict):
                continue
            objective_label = str(objective.get("isoform_label") or "").strip()
            objective_identifiers = [
                objective.get("ensembl_transcript_id"),
                objective.get("transcript_id"),
                objective.get("target_transcript_id"),
                objective.get("transcript"),
                objective_label,
            ]
            if any(
                str(value or "").strip().partition(".")[0] == locked_base
                for value in objective_identifiers
                if str(value or "").strip()
            ):
                resolution_label = objective_label or locked_transcript
                break
        locked_candidate = _find_transcript(locked_transcript)
        if locked_candidate:
            if not _ingest_selection(
                resolution_label,
                locked_candidate,
                method="user_provided_transcript_id",
                confidence="user_locked",
                requested_reference_id=locked_transcript,
                rationale=(
                    "The user explicitly locked this transcript as the structural reference "
                    "for splice-site and exon-number resolution."
                ),
                note=(
                    "Resolved by stable transcript ID while retaining the exact user-supplied "
                    "identifier in transcript_lock metadata."
                ),
            ):
                unresolved_details[resolution_label] = (
                    "The user-locked transcript structure could not be retrieved."
                )
        else:
            unresolved_details[resolution_label] = (
                "The user-locked transcript was not present in the resolved gene transcript catalog."
            )

    # Exon-only objectives use the annotated default structural reference when
    # no transcript policy is specified. This also applies to aggregate exon
    # classes: anchoring their coordinates does not assign a representative
    # transcript to either qualitative biological class.
    reference_exons: Set[int] = set()
    reference_exon_only = bool(isoform_objectives)
    for objective in isoform_objectives:
        if not isinstance(objective, dict) or any(
            str(objective.get(key) or "").strip()
            for key in ("transcript_id", "target_transcript_id", "ensembl_transcript_id",
                        "transcript", "reference_accession", "snapgene_path")
        ) or _objective_uses_snapgene(objective, structured_goal):
            reference_exon_only = False
            break
        if _splice_objective_is_exon_only_placeholder(
            objective, default_effect=_default_splice_effect_for_placeholder_check(structured_goal)
        ):
            labels = _normalize_exon_label_collection(objective.get("exon_labels"))
            labels += _normalize_exon_label_collection(objective.get("exon_label"))
        elif _aggregate_isoform_class_reason(objective, objective.get("isoform_label")):
            aggregate = _normalize_splice_aggregate_class(objective.get("aggregate_class"), objective)
            labels = _normalize_exon_label_collection(aggregate.get("exon_label"))
            if aggregate.get("basis") != "exon_presence":
                labels = []
        else:
            labels = []
        if not labels:
            reference_exon_only = False
            break
        reference_exons.update(labels)
    reference_policy = str(structured_goal.get("transcript_policy") or "").strip().lower()
    reference_selection_allowed = reference_policy in {"", "agent_choice", "canonical_transcript"}
    if (
        not isoform_transcripts
        and reference_exon_only
        and not transcript_lock
        and reference_selection_allowed
    ):
        reference = _select_default_splice_context_transcript(transcripts)
        if isinstance(reference, dict) and (
            reference.get("is_mane_select") or reference.get("mane_select") or reference.get("is_canonical")
        ):
            reference_id = str(reference.get("id") or "").strip()
            if _ingest_selection(
                reference_id, reference,
                method="agent_selected_exon_reference",
                confidence="reference_annotation",
                rationale=(
                    "Used the catalog-annotated MANE/Ensembl canonical transcript as the "
                    "structural reference for exon numbering and splice-site coordinates; "
                    "aggregate isoform-class membership remains qualitative."
                ),
                required_exon_labels=reference_exons,
            ):
                resolution_notes["aggregate_exon_reference"] = {
                    "transcript_id": reference_id,
                    "exon_labels": sorted(reference_exons),
                    "source": "ensembl_transcript_catalog",
                    "class_membership_resolved": False,
                }

    for objective in resolution_objectives:
        if not isinstance(objective, dict):
            continue
        isoform_label = str(objective.get("isoform_label") or "").strip()

        aggregate_reason = _aggregate_isoform_class_reason(objective, isoform_label)
        if aggregate_reason:
            aggregate_key = _splice_aggregate_class_key(objective, isoform_label)
            for container in (resolution_notes, structured_goal, final_payload):
                aggregate_classes = container.get("aggregate_isoform_classes")
                if not isinstance(aggregate_classes, dict):
                    aggregate_classes = {}
                    container["aggregate_isoform_classes"] = aggregate_classes
                aggregate_classes[aggregate_key] = aggregate_reason
            continue

        if objective.get("junction_changes"):
            # This product is constructed from its typed changes after its
            # parent reference has been verified. A public accession cannot
            # stand in for the altered exon chain.
            continue

        if not isoform_label:
            continue

        if isoform_label in isoform_transcripts:
            continue
        if _objective_uses_snapgene(objective, structured_goal):
            continue

        candidate = None
        requested_reference_id = None
        method = None
        confidence = None
        rationale = None
        evidence_summary = None
        evidence_refs: List[str] = []
        requires_confirmation = None
        note = None
        skip_isoform = False
        user_confirmed_auto = False
        confirmation = confirmation_by_isoform.get(str(isoform_label))
        declared_ids = product_scope.get(isoform_label, ())
        choices = transcripts
        matching_objective = objective
        if declared_ids:
            choices = unclaimed_products(catalog, product_scope, isoform_label, isoform_transcripts,
                                         pending_confirmations, confirmation_by_isoform)
            matching_objective = {**objective, "product_comparison": product_comparison(catalog, product_scope)}
        if confirmation:
            decision = str(confirmation.get("decision") or "").strip().lower()
            selected_tid = _extract_stable_transcript_id(
                confirmation.get("transcript_id") or confirmation.get("suggested_transcript_id")
            )
            confirmation_note = str(
                confirmation.get("note") or confirmation.get("raw_answer") or ""
            ).strip()
            if decision in {"skip", "omit"}:
                unresolved_details[isoform_label] = "User skipped transcript selection for this isoform."
                continue
            if decision == "upload":
                unresolved_details[isoform_label] = (
                    "User opted to upload SnapGene reference after transcript confirmation."
                )
                continue
            if decision == "delegate":
                candidate = delegated_transcript_candidate(confirmation, transcripts, declared_ids=declared_ids)
                pinned = [_extract_stable_transcript_id(value) for value in (
                    objective.get("ensembl_transcript_id"), objective.get("transcript_id"),
                    objective.get("transcript"), isoform_label)]
                if not candidate or any(_is_ensembl_transcript_id(tid) and not _source_identifier_matches(candidate, tid)
                                        for tid in pinned):
                    _queue_pending_confirmation(
                        isoform_label, {"id": confirmation.get("suggested_transcript_id") or selected_tid},
                        method=confirmation.get("method"), confidence=confirmation.get("confidence"),
                        rationale=confirmation.get("rationale"),
                        error="The delegated choice could not be verified against the current references and request. "
                              "Please specify the reference to use.",
                    )
                    continue
                method = "delegated"
                confidence = confirmation.get("confidence") or "unknown"
                rationale = confirmation.get("rationale") or "Proposed from the current transcript list."
                note = "Provisional choice delegated by the user. Original method: " + str(confirmation.get("method") or "auto")
                requested_reference_id = next((tid for tid in pinned if _is_ensembl_transcript_id(tid) and "." in tid),
                                              confirmation["transcript_id"])
                requires_confirmation = False
            if decision in {"accept", "user_selected"} and selected_tid:
                requested_reference_id = str(selected_tid)
                candidate = _find_transcript(str(selected_tid))
                if candidate:
                    method = "interactive"
                    confidence = "user_selected"
                    rationale = "User confirmed transcript after agent clarification."
                    note = confirmation_note or "Applied from transcript confirmation."
                    user_confirmed_auto = True
                else:
                    fallback_candidate = {
                        "id": selected_tid,
                        "display_name": confirmation.get("display_name"),
                        "description": confirmation.get("description"),
                    }
                    _queue_pending_confirmation(
                        isoform_label,
                        fallback_candidate,
                        method=confirmation.get("method"),
                        confidence=confirmation.get("confidence"),
                        rationale=confirmation.get("rationale"),
                        evidence_summary=confirmation.get("evidence_summary"),
                        evidence_refs=confirmation.get("evidence_refs"),
                        requires_confirmation=confirmation.get("requires_confirmation"),
                        error=(
                            f"Transcript {selected_tid} from the prior clarification was not found in the current transcript list."
                        ),
                    )
                    continue

        if candidate is None:
            explicit_raw = (
                objective.get("ensembl_transcript_id")
                or objective.get("transcript_id")
                or objective.get("transcript")
                or isoform_label
            )
            explicit_tid = _extract_stable_transcript_id(explicit_raw)
            if explicit_tid and _is_ensembl_transcript_id(explicit_tid):
                requested_reference_id = str(explicit_tid)
                candidate = _find_transcript(str(explicit_tid)) or {"id": explicit_tid}
                method = "user_provided_transcript_id"
                confidence = "user_locked"
                rationale = (
                    "The user/request envelope provided an explicit Ensembl transcript ID "
                    f"for isoform '{isoform_label}'."
                )

        if candidate is None:
            external_match = None
            for accession_value in _external_accession_values(objective, isoform_label):
                try:
                    external_match = services.resolve_external_transcript_accession(
                        accession_value,
                        species=species,
                        candidate_transcripts=transcripts,
                    )
                except (EnsemblServiceError, FrozenDependencyUnavailableError):
                    raise
                except Exception:
                    external_match = None
                if not isinstance(external_match, dict) or not external_match.get("transcript_id"):
                    external_match = _match_external_accession_by_interval_context(accession_value)
                if isinstance(external_match, dict) and external_match.get("transcript_id"):
                    break
            if isinstance(external_match, dict) and external_match.get("transcript_id"):
                match_tid = _extract_stable_transcript_id(external_match.get("transcript_id"))
                if match_tid:
                    candidate = _find_transcript(str(match_tid))
                    if candidate:
                        method = str(external_match.get("method") or "external_accession_xref")
                        confidence = str(external_match.get("confidence") or "high")
                        rationale = str(external_match.get("rationale") or "").strip()
                        requires_confirmation = _transcript_match_requires_confirmation(
                            method=method,
                            confidence=confidence,
                            explicit_flag=False,
                        )
                        print(
                            f"Resolved isoform label '{isoform_label}' to transcript {candidate['id']}"
                            f" via {method} lookup (confidence={confidence})."
                        )
            if candidate is None:
                contrast = product_goals(
                    resolution_objectives, isoform_label, isoform_transcripts, pending_confirmations,
                )
                if contrast:
                    matching_objective = {**matching_objective, "product_goals": contrast}
                match = services.auto_match_isoform_transcript(
                    gene,
                    isoform_label,
                    choices,
                    objective=matching_objective,
                    species=species,
                )
                if isinstance(match, dict):
                    confidence = match.get("confidence")
                    rationale = match.get("rationale")
                    evidence_summary = match.get("evidence_summary")
                    evidence_refs = (
                        list(match.get("evidence_refs"))
                        if isinstance(match.get("evidence_refs"), list)
                        else []
                    )
                    method = match.get("method") or "auto"
                    requires_confirmation = _transcript_match_requires_confirmation(
                        method=method,
                        confidence=confidence,
                        explicit_flag=match.get("requires_confirmation"),
                    )
                    match_tid_raw = match.get("transcript_id")
                    match_tid = _extract_stable_transcript_id(match_tid_raw)
                    if match_tid:
                        candidate = _find_transcript_by_id(choices, str(match_tid))
                        if candidate:
                            shared = shared_accession_labels(contrast, isoform_label, candidate["id"])
                            if shared and method not in {"direct_id", "user_provided", "interactive", "delegated"}:
                                requires_confirmation = True
                                confidence = "unverified"
                                rationale = (
                                    f"The same transcript accession also appears for {', '.join(shared)}. "
                                    "That accession alone cannot distinguish the requested products. "
                                    "Check the feature that distinguishes them before relying on this choice. "
                                    + str(rationale or "")
                                ).strip()
                            print(
                                f"Auto-matched isoform '{isoform_label}' to transcript {candidate['id']}"
                                f" via {method} lookup (confidence={confidence})."
                            )
                        else:
                            print(
                                f"Auto-matcher suggested transcript {match_tid} for '{isoform_label}',"
                                " but it was not found in the transcript listing."
                            )
        if declared_ids:
            if not candidate or candidate not in choices:
                raise RuntimeError("isoform_resolution_failed: the declared products need a distinct "
                                   f"reference per label. Check the mapping for {isoform_label}.")
            requested_reference_id = next(tid for tid, row in catalog.items() if row == candidate)
            if (method not in {"interactive", "delegated"}
                    and isoform_label.upper() != requested_reference_id):
                # Membership is not evidence that the user assigned this label.
                requires_confirmation = True
                if method == "user_provided_transcript_id":
                    method, confidence = "proposed_mapping", "unverified"
                    rationale = "The request names this transcript but does not assign its product label."
        if candidate and not allow_interactive and method != "interactive" and bool(requires_confirmation):
            _queue_pending_confirmation(
                isoform_label,
                {**candidate, "id": requested_reference_id} if declared_ids else candidate,
                method=method,
                confidence=confidence,
                rationale=rationale,
                evidence_summary=evidence_summary,
                evidence_refs=evidence_refs,
                requires_confirmation=requires_confirmation,
            )
            continue
        if candidate and allow_interactive and method != "interactive" and bool(requires_confirmation):
            decision = _prompt_auto_match_confirmation(
                isoform_label,
                candidate,
                method or "auto",
                rationale,
                evidence_summary=evidence_summary,
            )
            if decision == "accept":
                user_confirmed_auto = True
            elif decision == "upload":
                unresolved_details[isoform_label] = "User opted to upload SnapGene reference after auto-match."
                skip_isoform = True
            elif decision == "skip":
                unresolved_details[isoform_label] = "User skipped transcript selection for this isoform."
                skip_isoform = True
            else:
                candidate = None

        if skip_isoform:
            continue

        if (candidate and allow_interactive and not user_confirmed_auto and method != "delegated"
                and _confidence_requires_confirmation(confidence)):
            candidate, method, confidence, rationale, note = _prompt_low_confidence_decision(
                isoform_label,
                candidate,
                method or "auto",
                confidence,
                rationale,
            )
            if not candidate:
                unresolved_details[isoform_label] = note or "User skipped low-confidence auto match."
                continue

        if not candidate and not allow_interactive:
            unresolved_details[isoform_label] = "Auto-matching failed and interactive prompts are disabled."
            continue

        selection_committed = False
        while not selection_committed:
            if not candidate:
                if not allow_interactive:
                    unresolved_details[isoform_label] = "Transcript resolution unavailable."
                    break
                candidate, method, confidence, rationale, skip_reason = _prompt_manual_selection(
                    isoform_label
                )
                note = None
                if not candidate:
                    if skip_reason:
                        unresolved_details[isoform_label] = skip_reason
                    else:
                        unresolved_details[isoform_label] = "Manual transcript selection aborted."
                    break

            success = _ingest_selection(
                isoform_label,
                candidate,
                method=method or "auto",
                confidence=confidence,
                rationale=rationale,
                note=note,
                requested_reference_id=requested_reference_id,
            )
            if success:
                selection_committed = True
            else:
                if not allow_interactive:
                    unresolved_details[isoform_label] = (
                        "Transcript retrieval failed and interactive prompts are disabled."
                    )
                    break
                print(
                    f"Retrying transcript resolution for isoform '{isoform_label}' after a fetch error."
                )
                candidate = None
                method = "interactive"
                confidence = "user_selected"
                rationale = "Retry after fetch failure."
                note = None

    unresolved_labels = list(unresolved_details.keys())
    if unresolved_labels:
        structured_goal["unresolved_isoforms"] = unresolved_labels
        structured_goal["unresolved_isoform_details"] = unresolved_details
        resolution_notes["unresolved_isoforms"] = unresolved_details
    else:
        structured_goal.pop("unresolved_isoforms", None)
        structured_goal.pop("unresolved_isoform_details", None)
        resolution_notes.pop("unresolved_isoforms", None)

    if pending_confirmations:
        structured_goal["pending_isoform_transcript_confirmations"] = deepcopy(pending_confirmations)
        final_payload["pending_isoform_transcript_confirmations"] = deepcopy(pending_confirmations)
        structured_goal.pop("isoform_resolution_locked", None)
        final_payload.pop("isoform_resolution_locked", None)
        resolution_notes["pending_isoform_transcript_confirmations"] = [
            item.get("isoform_label")
            for item in pending_confirmations
            if isinstance(item, dict) and item.get("isoform_label")
        ]
        result: Dict[str, Any] = {
            "pending_isoform_transcript_confirmations": deepcopy(pending_confirmations),
        }
        isoform_summary = _build_isoform_summary(isoform_transcripts)
        if isoform_summary:
            result["isoform_transcripts"] = isoform_summary
        if unresolved_details:
            result["unresolved_isoforms"] = unresolved_details
        return result

    structured_goal.pop("pending_isoform_transcript_confirmations", None)
    final_payload.pop("pending_isoform_transcript_confirmations", None)
    resolution_notes.pop("pending_isoform_transcript_confirmations", None)

    # A default exon objective still needs its structural reference when a
    # neighboring objective names a particular isoform. Otherwise the unlabeled
    # default is dropped and exon numbering silently follows that other isoform.
    default_objectives = [
        objective for objective in isoform_objectives
        if isinstance(objective, dict)
        and _splice_objective_is_exon_only_placeholder(
            objective, default_effect=_default_splice_effect_for_placeholder_check(structured_goal)
        )
        and not _splice_objective_has_transcript_or_artifact_reference(objective)
    ]
    if (
        default_objectives
        and any(_splice_objective_has_concrete_isoform_scope(obj) for obj in isoform_objectives)
        and not transcript_lock
        and reference_policy in {"", "agent_choice", "canonical_transcript"}
    ):
        reference = _select_default_splice_context_transcript(transcripts)
        if isinstance(reference, dict) and (
            reference.get("is_mane_select") or reference.get("mane_select") or reference.get("is_canonical")
        ):
            reference_id = str(reference.get("id") or "").strip()
            reference_label = next((label for label, entry in isoform_transcripts.items()
                                    if entry.get("transcript_id") == reference_id), reference_id)
            default_exons = {
                exon for objective in default_objectives
                for field in ("exon_labels", "exon_label")
                for exon in _normalize_exon_label_collection(objective.get(field))
            }
            if reference_label in isoform_transcripts or _ingest_selection(
                reference_label, reference,
                method="default_exon_context_reference", confidence="reference_annotation",
                rationale="Resolved the default exon objective against the catalog-annotated structural reference while retaining the separately named isoform objectives.",
                required_exon_labels=default_exons,
            ):
                context_reference = {
                    "isoform_label": reference_label, "transcript_id": reference_id,
                    "exon_labels": sorted(default_exons), "source": "ensembl_transcript_catalog",
                }
                structured_goal["default_exon_context_reference"] = deepcopy(context_reference)
                final_payload["default_exon_context_reference"] = deepcopy(context_reference)
                resolution_notes["default_exon_context_reference"] = context_reference

    if any(isinstance(obj, dict) and obj.get("junction_changes") for obj in isoform_objectives):
        from . import runtime as reference_runtime
        from aso_agents.junction_products import materialize_junction_products
        structured_goal["isoform_transcripts"] = isoform_transcripts
        materialize_junction_products(reference_runtime, structured_goal, final_payload)
        isoform_transcripts = structured_goal["isoform_transcripts"]

    verify_catalogs(structured_goal, resolution_objectives, isoform_transcripts)
    if not isoform_transcripts:
        print("[error] Isoform transcript resolution failed for all objectives; rerun with transcript IDs or SnapGene references.")
        raise RuntimeError("isoform_resolution_failed")

    if unresolved_labels and allow_interactive:
        focus_only = _prompt_yes_no(
            "Some isoforms lack confident transcript matches. Focus only on resolved transcripts?",
            default=True,
        )
        if focus_only:
            filtered_objectives = [
                obj for obj in isoform_objectives if obj.get("isoform_label") in recognized_isoforms
            ]
            if not filtered_objectives:
                print("No isoforms remain after filtering to recognized transcripts.")
                return None
            structured_goal["splice_isoform_objectives"] = filtered_objectives
            final_payload["splice_isoform_objectives"] = filtered_objectives
            isoform_objectives = filtered_objectives
            structured_goal["focus_on_recognized_isoforms"] = True
            print(
                f"[info] Proceeding with {len(filtered_objectives)} isoform(s) that have transcript coverage."
            )
        else:
            print(
                "[warn] Proceeding with all isoforms, including those without resolved transcripts."
            )

    structured_goal["isoform_transcripts"] = isoform_transcripts
    _harmonize_snapgene_transcript(structured_goal)
    harmonized_isoforms = structured_goal.get("isoform_transcripts")
    if isinstance(harmonized_isoforms, dict) and harmonized_isoforms:
        isoform_transcripts = harmonized_isoforms

    _ensure_explicit_splice_target_context(structured_goal, final_payload)
    _apply_explicit_exon_overrides(structured_goal, isoform_transcripts)
    from aso_agents.exon_nomenclature_context import prepare_goal_exon_nomenclature
    prepare_goal_exon_nomenclature(structured_goal)
    from aso_agents.exon_identity_clarification import require_resolved_exon_identities
    require_resolved_exon_identities(structured_goal)
    skip_splice_strategy = strategy_rules._should_skip_splice_strategy(structured_goal)
    splice_plan: List[Dict[str, Any]] = []
    splice_comparisons: List[Dict[str, Any]] = []
    steric_regions: Optional[Dict[str, Any]] = None
    strategy_analysis: Optional[Dict[str, Any]] = None
    if not skip_splice_strategy:
        splice_plan, splice_comparisons = splice_planning._compute_splice_site_plan(
            isoform_objectives,
            isoform_transcripts,
            structured_goal,
        )
        steric_regions = strategy_rules._compute_steric_regions(splice_plan, isoform_transcripts, structured_goal)
        strategy_analysis = strategy_report._generate_splice_strategy_analysis(
            structured_goal,
            isoform_transcripts,
            splice_plan,
            isoform_objectives,
            user_request=user_request,
        )

    isoform_summary = _build_isoform_summary(isoform_transcripts)

    result: Dict[str, Any] = {
        "isoform_transcripts": isoform_summary,
        "splice_site_plan": splice_plan,
    }
    if splice_comparisons:
        result["splice_site_comparisons"] = splice_comparisons
    if steric_regions:
        result["steric_regions"] = steric_regions
    if isinstance(strategy_analysis, dict):
        if strategy_analysis.get("error"):
            result["splice_strategy_analysis_error"] = strategy_analysis
        else:
            result["splice_strategy_analysis"] = strategy_analysis
    if unresolved_details:
        result["unresolved_isoforms"] = unresolved_details

    return result
