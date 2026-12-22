"""Construct the splice plan and its declared objectives."""

import json
import os
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    constraints as constraint_rules, motifs as motif_rules, region_rows as row_geometry, services,
    splice_sites as site_mapping, strategy as strategy_rules, strategy_report,
    transcript_choice as reference_choice,
)
from .normalization import _splice_objective_has_transcript_or_artifact_reference
from aso_agents.exon_nomenclature import resolve_transcript_exon_nomenclature_sync
from aso_agents.goal_values import parse_bool as _coerce_bool
from aso_agents.species_config import normalize_species
from aso_agents.transcript_chooser_agent import (
    EnsemblServiceError, FrozenDependencyUnavailableError, gtex_transcript_expression,
)


def _cached_authoritative_exon_nomenclature_mapping(
    transcript_entry: Dict[str, Any],
    requested_exon_label: int,
) -> Dict[str, Any]:
    from aso_agents.curated_exon_nomenclature import ensure_entry_nomenclature, resolve_curated_label
    mappings = transcript_entry.get("exon_nomenclature_resolutions")
    if not isinstance(mappings, dict):
        metadata = transcript_entry.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            transcript_entry["metadata"] = metadata
        mappings = metadata.get("exon_nomenclature_resolutions")
        if not isinstance(mappings, dict):
            mappings = {}
            metadata["exon_nomenclature_resolutions"] = mappings
    cache_key = str(int(requested_exon_label))
    curated = ensure_entry_nomenclature(transcript_entry)
    if curated.get('status') != 'not_attempted':
        resolution = resolve_curated_label(curated, requested_exon_label)
        mappings[cache_key] = resolution
        return resolution
    cached = mappings.get(cache_key)
    if isinstance(cached, dict):
        return cached

    transcript_id = str(
        transcript_entry.get("transcript_id")
        or transcript_entry.get("id")
        or (transcript_entry.get("metadata") or {}).get("id")
        or ""
    ).strip()
    stable_transcript_id = transcript_id.split(".", 1)[0]
    # This resolver's authoritative relation begins at an Ensembl transcript.
    # Other namespaces require their own exact relation and retain ordinal
    # handling rather than being guessed here.
    if not stable_transcript_id.upper().startswith("ENS"):
        resolution = {
            "status": "not_attempted",
            "source": "transcript_exon_index",
            "requested_exon_label": int(requested_exon_label),
            "reason": "no Ensembl transcript identifier was available",
        }
        mappings[cache_key] = resolution
        return resolution

    exons_tx = [
        exon
        for exon in transcript_entry.get("exons_tx") or []
        if isinstance(exon, dict)
    ]
    try:
        source_metadata = transcript_entry.get("metadata") or {}
        versioned_id = source_metadata.get("versioned_id") or transcript_id
        if "." not in versioned_id and source_metadata.get("version") is not None:
            versioned_id = f"{stable_transcript_id}.{source_metadata['version']}"
        resolution = resolve_transcript_exon_nomenclature_sync(
            transcript_id=versioned_id,
            requested_exon_label=int(requested_exon_label),
            transcript_exons=exons_tx,
            reference_annotation=source_metadata.get("reference_annotation") or transcript_entry.get("reference_annotation"),
        )
    except Exception as exc:
        resolution = {
            "status": "unresolved",
            "source": "authoritative_exon_nomenclature_mapping",
            "requested_exon_label": int(requested_exon_label),
            "reason": "authoritative exon nomenclature resolution failed",
            "exception_type": type(exc).__name__,
        }
    if not isinstance(resolution, dict):
        resolution = {
            "status": "unresolved",
            "source": "authoritative_exon_nomenclature_mapping",
            "requested_exon_label": int(requested_exon_label),
            "reason": "authoritative resolver returned no structured result",
        }
    mappings[cache_key] = resolution
    return resolution


def _resolve_authoritative_transcript_exon_ordinal(
    transcript_entry: Dict[str, Any],
    requested_exon_label: int,
    structured_goal: Optional[Dict[str, Any]] = None,
) -> int:
    from aso_agents.curated_exon_nomenclature import VERIFIED_NOMENCLATURE_STATUSES, verified_mapping_for_entry
    from aso_agents.design_event_consistency import (
        ExonConversionConflict, record_event_binding, structural_exon_resolution,
    )
    from aso_agents.exon_identity_clarification import execution_exon_identity

    identity = execution_exon_identity(transcript_entry, requested_exon_label)
    event = structural_exon_resolution(transcript_entry, requested_exon_label, structured_goal)
    # The execution identity covers one reference. A conversion also depends on
    # the other transcripts and the current request, so recheck it on every plan.
    if event:
        if event["status"] == "verified_structural_event":
            resolved = event["resolved_transcript_ordinal"]
        else:
            resolution = _cached_authoritative_exon_nomenclature_mapping(transcript_entry, requested_exon_label)
            resolved = resolution.get("resolved_transcript_ordinal")
            if (event["status"] != "ambiguous_structural_events"
                    or not verified_mapping_for_entry(resolution, transcript_entry)
                    or type(resolved) is not int
                    or resolved not in {row["resolved_transcript_ordinal"] for row in event["candidates"]}):
                raise ExonConversionConflict(event["reference_transcript_id"], requested_exon_label,
                    event["candidates"], "more than one internal cassette event fits the transcript conversion")
            event = {**event, "status": "verified_nomenclature_disambiguated_event",
                     "resolved_transcript_ordinal": resolved}
        if identity and (type(identity.get("resolved_transcript_ordinal")) is not int
                         or identity["resolved_transcript_ordinal"] != resolved):
            raise ExonConversionConflict(event["reference_transcript_id"], requested_exon_label,
                event["candidates"], "cached exon identity disagrees with the requested structural conversion")
        if event["explicit_transcript_ordinals"] and event["explicit_transcript_ordinals"] != [resolved]:
            raise ExonConversionConflict(event["reference_transcript_id"], requested_exon_label,
                event["candidates"], "explicit transcript ordinal disagrees with the requested structural conversion")
        for source in (transcript_entry, transcript_entry.get("metadata") or {}):
            known = (source.get("exon_nomenclature_resolutions") or {}).get(str(requested_exon_label))
            if (verified_mapping_for_entry(known, transcript_entry)
                    and known.get("resolved_transcript_ordinal") != resolved):
                raise ExonConversionConflict(event["reference_transcript_id"], requested_exon_label,
                    event["candidates"], "verified exon naming disagrees with the requested structural conversion")
        record_event_binding(structured_goal, event)
        return resolved
    if identity:
        return identity['resolved_transcript_ordinal']
    resolution = _cached_authoritative_exon_nomenclature_mapping(
        transcript_entry,
        requested_exon_label,
    )
    if resolution.get("status") not in VERIFIED_NOMENCLATURE_STATUSES:
        return int(requested_exon_label)
    resolved = resolution.get("resolved_transcript_ordinal")
    if isinstance(resolved, int) and not isinstance(resolved, bool) and resolved > 0:
        return int(resolved)
    return int(requested_exon_label)


def _declared_reference_isoform_labels(
    isoform_transcripts: Dict[str, Dict[str, Any]], *references: Any,
) -> Set[str]:
    """Match declared reference aliases without guessing or stripping versions."""
    requested = {str(value).strip().casefold() for value in references if str(value or "").strip()}
    if not requested:
        return set()
    matches: Set[str] = set()
    for label, entry in isoform_transcripts.items():
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        aliases = {str(value).strip().casefold() for value in (
            label, entry.get("transcript_id"), entry.get("id"), entry.get("versioned_id"),
            metadata.get("id"), metadata.get("versioned_id"),
        ) if value}
        if requested.issubset(aliases):
            matches.add(label)
    return matches


def _compute_splice_site_plan(
    isoform_objectives: List[Dict[str, Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from aso_agents.design_event_consistency import validate_reference_sites
    validate_reference_sites(isoform_transcripts)
    planning_goal = structured_goal
    previous_bindings = []
    if isinstance(structured_goal, dict):
        previous_bindings = structured_goal.get("exon_conversion_bindings") or []
        structured_goal["exon_conversion_bindings"] = []
        # A later scope can conflict with an earlier one. Publish only bindings
        # from a complete plan, never a partially resolved or superseded set.
        planning_goal = {**structured_goal, "isoform_transcripts": isoform_transcripts,
                         "_prior_exon_conversion_bindings": previous_bindings, "exon_conversion_bindings": []}
    plan, comparisons = _compute_native_splice_site_plan(isoform_objectives, isoform_transcripts, planning_goal)
    # A subsequent plan may already contain explicit windows, so it need not
    # look up ordinals again. Revalidate any prior event against the current
    # objectives and structures before carrying its evidence into that plan.
    from aso_agents.design_event_consistency import structural_exon_resolution
    from aso_agents.gapmer_selectivity import resolve_catalog_label
    for binding in previous_bindings:
        label = resolve_catalog_label(binding.get("reference_transcript_id"), isoform_transcripts, isoform_transcripts)
        requested = binding.get("requested_exon_label")
        if label is not None and structural_exon_resolution(isoform_transcripts[label], requested, planning_goal):
            _resolve_authoritative_transcript_exon_ordinal(isoform_transcripts[label], requested, planning_goal)
    from aso_agents.intron_events import bind_intron_events
    result = bind_intron_events(plan, comparisons, structured_goal or {}, isoform_transcripts)
    if isinstance(structured_goal, dict):
        structured_goal["exon_conversion_bindings"] = planning_goal["exon_conversion_bindings"]
    return result


def _compute_native_splice_site_plan(
    isoform_objectives: List[Dict[str, Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if isinstance(structured_goal, dict):
        strategy_rules._supplement_splice_context_from_exon_targets(structured_goal)
        refreshed_objectives = structured_goal.get("splice_isoform_objectives")
        if isinstance(refreshed_objectives, list) and refreshed_objectives:
            isoform_objectives = [item for item in refreshed_objectives if isinstance(item, dict)]
        default_reference = structured_goal.get("default_exon_context_reference") or {}
        reference_label = default_reference.get("isoform_label") if isinstance(default_reference, dict) else None
        reference_entry = isoform_transcripts.get(reference_label) if reference_label else None
        if (
            isinstance(reference_entry, dict)
            and reference_entry.get("transcript_id") == default_reference.get("transcript_id")
        ):
            # Bind only the computation's copy. The declared default objective
            # remains a default context, alongside separately named isoforms.
            isoform_objectives = [
                {**objective, "isoform_label": reference_label}
                if strategy_rules._splice_objective_is_exon_only_placeholder(
                    objective, default_effect=strategy_rules._default_splice_effect_for_placeholder_check(structured_goal)
                ) and not _splice_objective_has_transcript_or_artifact_reference(objective)
                else objective
                for objective in isoform_objectives
            ]
    if isinstance(structured_goal, dict):
        from aso_agents.design_event_consistency import bind_requested_exon_events
        bind_requested_exon_events(structured_goal, _resolve_authoritative_transcript_exon_ordinal)
    # Objective labels may retain an exact reference version while the native
    # catalog is keyed by stable ID. Resolve only aliases supplied by the
    # reference metadata; never equate two different versions by stripping them.
    alias_labels: Dict[str, Set[str]] = {}
    for label, entry in isoform_transcripts.items():
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        for alias in (label, entry.get("transcript_id"), metadata.get("id"),
                      entry.get("versioned_id"), metadata.get("versioned_id")):
            if alias:
                alias_labels.setdefault(str(alias).casefold(), set()).add(label)

    def resolved_label(value: Any) -> Any:
        matches = alias_labels.get(str(value or "").casefold(), set())
        return next(iter(matches)) if len(matches) == 1 else value

    # Resolve the user's exon name on its stated reference even when route
    # discovery primarily uses a pair of isoform-abundance objectives.
    for target in (structured_goal or {}).get("evaluation_targets") or []:
        label = resolved_label(target.get("transcript_id") or target.get("isoform_label"))
        exon = target.get("requested_exon_label", target.get("exon_label"))
        if label in isoform_transcripts and isinstance(exon, int):
            _resolve_authoritative_transcript_exon_ordinal(isoform_transcripts[label], exon, structured_goal)

    def objective_label(objective: Dict[str, Any]) -> Optional[str]:
        # An explicit reference can be the only supplied identity. Leaving it
        # under None silently detaches the intended direction from its sites.
        # Keep the user's original record and only bind a unique catalog alias.
        label = objective.get("isoform_label")
        if str(label or "").strip():
            return resolved_label(label)
        identifiers = [objective.get("transcript_id")]
        if (objective.get("objective_scope") == "default_exon_context"
                and not _splice_objective_has_transcript_or_artifact_reference(objective)
                and isinstance(structured_goal, dict)
                and not structured_goal.get("default_exon_context_reference")):
            # A resolved task lock may carry the entire identity of an unnamed
            # exon objective. Require the lock and materialized reference to
            # identify the same unique entry, including any requested version.
            lock = structured_goal.get("transcript_lock")
            selected = structured_goal.get("transcript_id")
            if (isinstance(lock, dict) and lock.get("kind") == "explicit_id"
                    and lock.get("value") and selected):
                identifiers = [lock["value"], selected]
        matches = _declared_reference_isoform_labels(isoform_transcripts, *identifiers)
        return next(iter(matches)) if len(matches) == 1 else None

    isoform_objectives = [{**obj, "isoform_label": objective_label(obj)}
                         for obj in isoform_objectives if isinstance(obj, dict)]
    if isinstance(structured_goal, dict):
        structured_goal = {**structured_goal, "site_direction_hints": [
            {**hint, "isoform_label": resolved_label(hint.get("isoform_label"))}
            for hint in structured_goal.get("site_direction_hints") or [] if isinstance(hint, dict)
        ]}
    targeted_exons: Dict[str, Set[int]] = {}
    desired_effect: str = ""
    focus_exon_idx: Optional[int] = None
    single_isoform_run = len(isoform_transcripts) == 1
    explicit_focus_requested = False
    primary_focus_exons: Set[int] = set()
    explicit_targets: List[Dict[str, Any]] = []

    def _register_target(iso_label: Optional[str], exon_idx: Optional[int]) -> None:
        if not iso_label or not isinstance(exon_idx, int):
            return
        # Collect request-facing labels here. The effective-target pass below
        # resolves them once; applying a label map to an already resolved index
        # would shift targets a second time in non-ordinal nomenclature.
        targeted_exons.setdefault(str(iso_label), set()).add(int(exon_idx))

    def _objective_direction(objective: Dict[str, Any]) -> str:
        if (objective.get("objective_scope") == "aggregate_class"
                or objective.get("aggregate_class")):
            return ""
        direction = str(objective.get("desired_abundance") or "").strip().lower()
        return direction if direction in {"increase", "decrease"} else ""

    if structured_goal:
        explicit_targets = site_mapping._normalize_explicit_splice_targets(structured_goal, isoform_transcripts)
        desired_effect = (structured_goal.get("desired_effect") or "").lower()
        goal_exons = constraint_rules._normalize_exon_label_collection(structured_goal.get("exon_labels"))
        goal_exons.extend(
            exon_label
            for exon_label in constraint_rules._normalize_exon_label_collection(structured_goal.get("exon_label"))
            if exon_label not in goal_exons
        )
        explicit_focus_requested = bool(_coerce_bool(structured_goal.get("focus_exons_only")))
        if goal_exons:
            explicit_focus_requested = True
            focus_exon_idx = int(goal_exons[0])
            primary_focus_exons.update(int(exon_label) for exon_label in goal_exons)
            lock = structured_goal.get("transcript_lock") or {}
            reference_labels = _declared_reference_isoform_labels(
                isoform_transcripts,
                lock.get("value") if lock.get("kind") == "explicit_id" else None,
            )
            if len(reference_labels) == 1:
                for goal_exon in goal_exons:
                    _register_target(next(iter(reference_labels)), goal_exon)
            elif len(isoform_objectives) <= 1 or len(isoform_transcripts) <= 1:
                for objective in isoform_objectives:
                    for goal_exon in goal_exons:
                        _register_target(objective.get("isoform_label"), goal_exon)

        for target in structured_goal.get("evaluation_targets") or []:
            if not isinstance(target, dict) or target.get("objective_type") not in {"primary_outcome", "route_target"}:
                continue
            if target.get("target_type") not in {"exon", "splice_junction", "splice_acceptor", "splice_donor", "splice_site", "splice_site_window"}:
                continue
            reference_labels = _declared_reference_isoform_labels(
                isoform_transcripts, target.get("transcript_id"), target.get("isoform_label"))
            requested_exon = target.get("requested_exon_label", target.get("exon_label"))
            if len(reference_labels) == 1 and isinstance(requested_exon, int) and not isinstance(requested_exon, bool):
                explicit_focus_requested = True
                _register_target(next(iter(reference_labels)), requested_exon)

        for hint in structured_goal.get("site_direction_hints") or []:
            if not isinstance(hint, dict):
                continue
            iso_hint = hint.get("isoform_label")
            hint_exon = hint.get("exon_label")
            if isinstance(hint_exon, int):
                explicit_focus_requested = True
                primary_focus_exons.add(int(hint_exon))
                _register_target(iso_hint, hint_exon)

    for objective in isoform_objectives:
        if not isinstance(objective, dict):
            continue
        iso_label = objective.get("isoform_label")
        for source in (objective.get("exon_labels"), objective.get("exon_label")):
            for objective_exon in constraint_rules._normalize_exon_label_collection(source):
                explicit_focus_requested = True
                primary_focus_exons.add(int(objective_exon))
                _register_target(iso_label, int(objective_exon))

    # The same conversion can be expressed globally, on a program, or on an
    # objective. Bind its physical reference before ordinal focus or default
    # coding filters can discard one of the requested cassette boundaries.
    event_ordinals = {}
    for binding in (structured_goal or {}).get("exon_conversion_bindings") or []:
        if not binding.get("request_scopes"):
            continue
        label = binding["catalog_label"]
        requested = binding["requested_exon_label"]
        event_ordinals[(label, requested)] = binding["resolved_transcript_ordinal"]
        _register_target(label, requested)
        explicit_focus_requested = True

    if not desired_effect:
        objective_effects = {
            str(objective.get("desired_effect") or "").strip().lower()
            for objective in isoform_objectives
            if isinstance(objective, dict)
            and str(objective.get("desired_effect") or "").strip().lower()
            in {"inclusion", "skipping"}
        }
        objective_effects.discard("")
        if len(objective_effects) == 1:
            desired_effect = next(iter(objective_effects))

    site_map: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}
    isoform_exon_counts: Dict[str, Optional[int]] = {}
    isoform_available_exon_indices: Dict[str, Set[int]] = {}
    isoform_coding_start_coords: Dict[str, Optional[int]] = {}
    isoform_coding_end_coords: Dict[str, Optional[int]] = {}
    for iso_label, payload in isoform_transcripts.items():
        exons_tx = payload.get("exons_tx") or []
        max_index: Optional[int] = None
        coding_start_candidates: List[int] = []
        coding_end_candidates: List[int] = []
        available_indices: Set[int] = set()
        for exon in exons_tx:
            idx = exon.get("index")
            if isinstance(idx, int):
                max_index = idx if max_index is None else max(max_index, idx)
                available_indices.add(idx)
            if not isinstance(exon, dict) or not exon.get("contains_coding"):
                continue
            coding_start_gen = exon.get("coding_start_genomic")
            coding_end_gen = exon.get("coding_end_genomic")
            if isinstance(coding_start_gen, int):
                coding_start_candidates.append(coding_start_gen)
            if isinstance(coding_end_gen, int):
                coding_end_candidates.append(coding_end_gen)
        if max_index is None and exons_tx:
            max_index = len(exons_tx)
        isoform_exon_counts[iso_label] = max_index
        if available_indices:
            isoform_available_exon_indices[iso_label] = available_indices

        strand_raw = payload.get("strand")
        if isinstance(strand_raw, str):
            strand_char = "-" if strand_raw.strip() == "-" else "+"
        elif isinstance(strand_raw, int):
            strand_char = "-" if strand_raw < 0 else "+"
        else:
            strand_char = "+"
        if strand_char == "-":
            start_coord = max(coding_end_candidates) if coding_end_candidates else None
            end_coord = min(coding_start_candidates) if coding_start_candidates else None
        else:
            start_coord = min(coding_start_candidates) if coding_start_candidates else None
            end_coord = max(coding_end_candidates) if coding_end_candidates else None
        start_coord = int(start_coord) if start_coord is not None else None
        end_coord = int(end_coord) if end_coord is not None else None
        isoform_coding_start_coords[iso_label] = start_coord
        isoform_coding_end_coords[iso_label] = end_coord

    effective_targeted_exons: Dict[str, Set[int]] = {}
    effective_primary_focus_exons: Set[int] = set(primary_focus_exons)
    effective_focus_exon_idx = focus_exon_idx
    requested_labels_by_isoform: Dict[str, Set[int]] = {
        str(iso_label): set(indices)
        for iso_label, indices in targeted_exons.items()
    }
    if single_isoform_run and isoform_transcripts:
        sole_isoform = next(iter(isoform_transcripts))
        requested_labels_by_isoform.setdefault(str(sole_isoform), set()).update(
            primary_focus_exons
        )

    resolved_focus_candidates: Set[int] = set()
    for iso_label, requested_labels in requested_labels_by_isoform.items():
        transcript_entry = isoform_transcripts.get(str(iso_label))
        if not isinstance(transcript_entry, dict):
            continue
        available = isoform_available_exon_indices.get(str(iso_label)) or set()
        resolved_labels: Set[int] = set()
        for requested_label in requested_labels:
            resolved_label = event_ordinals.get((iso_label, requested_label))
            if resolved_label is None:
                resolved_label = _resolve_authoritative_transcript_exon_ordinal(
                    transcript_entry,
                    requested_label,
                    structured_goal,
                )
            if resolved_label in available:
                resolved_labels.add(int(resolved_label))
                resolved_focus_candidates.add(int(resolved_label))
            elif requested_label in available:
                resolved_labels.add(int(requested_label))
                resolved_focus_candidates.add(int(requested_label))
        if resolved_labels:
            effective_targeted_exons[str(iso_label)] = resolved_labels

    if effective_targeted_exons:
        targeted_exons = effective_targeted_exons
    if resolved_focus_candidates:
        effective_primary_focus_exons = resolved_focus_candidates
        if len(resolved_focus_candidates) == 1:
            effective_focus_exon_idx = next(iter(resolved_focus_candidates))

    start_values = {val for val in isoform_coding_start_coords.values() if val is not None}
    divergent_start_isoforms: Set[str] = set()
    if len(start_values) > 1:
        divergent_start_isoforms.update(
            iso for iso, coord in isoform_coding_start_coords.items() if coord is not None
        )
    if any(coord is None for coord in isoform_coding_start_coords.values()):
        divergent_start_isoforms.update(
            iso for iso, coord in isoform_coding_start_coords.items() if coord is None
        )

    end_values = {val for val in isoform_coding_end_coords.values() if val is not None}
    divergent_end_isoforms: Set[str] = set()
    if len(end_values) > 1:
        divergent_end_isoforms.update(
            iso for iso, coord in isoform_coding_end_coords.items() if coord is not None
        )
    if any(coord is None for coord in isoform_coding_end_coords.values()):
        divergent_end_isoforms.update(
            iso for iso, coord in isoform_coding_end_coords.items() if coord is None
        )

    if isoform_available_exon_indices:
        cleaned_targets: Dict[str, Set[int]] = {}
        for iso_label, indices in targeted_exons.items():
            available = isoform_available_exon_indices.get(str(iso_label)) or set()
            keepers = {idx for idx in indices if idx in available}
            if keepers:
                cleaned_targets[str(iso_label)] = keepers
        targeted_exons = cleaned_targets

    for isoform_label, payload in isoform_transcripts.items():
        sites = deepcopy(payload.get("sites") or [])
        requested_indices = targeted_exons.get(isoform_label, set())
        if explicit_focus_requested and single_isoform_run:
            requested_indices = requested_indices | effective_primary_focus_exons
        # A requested internal exon still has splice junctions when its start
        # or end lies in UTR sequence. Coding-only default filters must not
        # discard an explicitly requested annotated boundary.
        for exon in payload.get("exons_tx") or []:
            if (exon.get("index") not in requested_indices
                    or not isinstance(exon.get("start"), int)
                    or not isinstance(exon.get("end"), int)):
                continue
            strand = row_geometry._strand_char(payload.get("strand"), default="+")
            site = next((s for s in sites if s.get("exon_index") == exon["index"]), None)
            if site is None:
                site = {"exon_index": exon["index"], "chrom": payload.get("chrom"),
                        "strand": strand, "coding": bool(exon.get("contains_coding")),
                        "acceptor": exon["start"] if strand == "+" else exon["end"],
                        "donor": exon["end"] if strand == "+" else exon["start"]}
                sites.append(site)
            site.update(acceptor_plan_ok=True, donor_plan_ok=True)
        for site in sites:
            chrom_raw = site.get("chrom")
            chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
            chrom = chrom_norm or chrom_short or chrom_raw
            strand = site.get("strand")
            exon_index = site.get("exon_index")
            acceptor_pos = site.get("acceptor")
            donor_pos = site.get("donor")
            acceptor_ok = bool(site.get("acceptor_plan_ok", True))
            donor_ok = bool(site.get("donor_plan_ok", True))
            for kind, pos in (("acceptor", acceptor_pos), ("donor", donor_pos)):
                if pos is None:
                    continue
                exon_count = isoform_exon_counts.get(isoform_label) or 0
                is_first_exon = bool(isinstance(exon_index, int) and exon_index == 1)
                is_last_exon = bool(
                    isinstance(exon_index, int) and exon_count and exon_index == exon_count
                )
                override_for_divergent = (
                    (kind == "acceptor" and is_first_exon and isoform_label in divergent_start_isoforms)
                    or (kind == "donor" and is_last_exon and isoform_label in divergent_end_isoforms)
                )
                if isinstance(exon_index, int) and exon_count:
                    if kind == "acceptor" and is_first_exon:
                        continue
                    if kind == "donor" and is_last_exon:
                        continue
                if kind == "acceptor" and not acceptor_ok and not override_for_divergent:
                    continue
                if kind == "donor" and not donor_ok and not override_for_divergent:
                    continue
                key = (str(chrom), int(pos), kind, row_geometry._strand_char(strand, default="+"))
                record = site_map.setdefault(
                    key,
                    {
                        "chrom": chrom,
                        "position": int(pos),
                        "site": kind,
                        "strand": strand,
                        "present_in": set(),
                        "exon_indices": {},
                        "coding_flags": {},
                    },
                )
                record["present_in"].add(isoform_label)
                record["exon_indices"][isoform_label] = exon_index
                record["coding_flags"][isoform_label] = bool(site.get("coding"))

    # Eligibility filters above select candidate junctions; they do not define
    # whether a junction exists in another transcript. Include UTR and partially
    # coding exons when establishing the anatomical identity of selected sites.
    for isoform_label, payload in isoform_transcripts.items():
        exons = payload.get("exons_tx") or []
        strand = row_geometry._strand_char(payload.get("strand"), default="+")
        metadata = payload.get("metadata") or {}
        chrom_raw = payload.get("chrom") or payload.get("seq_region_name") or metadata.get("seq_region_name")
        chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
        chrom = chrom_norm or chrom_short or chrom_raw
        count = isoform_exon_counts.get(isoform_label) or len(exons)
        for exon in exons:
            index = exon.get("index")
            start, end = exon.get("start"), exon.get("end")
            if not all(isinstance(value, int) for value in (index, start, end)):
                continue
            boundaries = (("acceptor", start if strand == "+" else end, index > 1),
                          ("donor", end if strand == "+" else start, index < count))
            for kind, position, internal in boundaries:
                record = site_map.get((str(chrom), position, kind, strand))
                if internal and record is not None:
                    record["present_in"].add(isoform_label)
                    record["exon_indices"][isoform_label] = index
                    record["coding_flags"][isoform_label] = bool(exon.get("contains_coding"))

    increase_set = {obj.get("isoform_label") for obj in isoform_objectives if _objective_direction(obj) == "increase"}
    decrease_set = {obj.get("isoform_label") for obj in isoform_objectives if _objective_direction(obj) == "decrease"}
    abundance_objective_labels = increase_set | decrease_set

    if structured_goal and structured_goal.get("site_direction_hints"):
        for hint in structured_goal.get("site_direction_hints") or []:
            if not isinstance(hint, dict):
                continue
            iso_label = hint.get("isoform_label")
            delta = (hint.get("desired_delta") or "").lower()
            if iso_label in isoform_transcripts and iso_label not in abundance_objective_labels:
                if delta == "increase":
                    increase_set.add(iso_label)
                elif delta == "decrease":
                    decrease_set.add(iso_label)

    if not increase_set and not decrease_set and structured_goal:
        if len(isoform_transcripts) == 1:
            sole_isoform = next(iter(isoform_transcripts.keys()))
            if desired_effect == "inclusion":
                increase_set.add(sole_isoform)
            elif desired_effect == "skipping":
                decrease_set.add(sole_isoform)

    all_isoforms = {obj.get("isoform_label") for obj in isoform_objectives}
    if not all_isoforms:
        all_isoforms = set(isoform_transcripts.keys())

    plan: List[Dict[str, Any]] = []
    comparisons: List[Dict[str, Any]] = []
    for key, info in site_map.items():
        present = {lab for lab in info["present_in"] if lab}
        has_increase = bool(present & increase_set)
        has_decrease = bool(present & decrease_set)
        if has_increase and not has_decrease:
            delta = "increase"
        elif has_decrease and not has_increase:
            delta = "decrease"
        elif has_increase and has_decrease:
            # Shared anatomy with opposing abundance objectives does not
            # establish a selective directional mechanism at this boundary.
            # A separately requested exon inclusion/skipping goal still defines
            # a valid optimization direction at that explicit physical feature.
            is_requested_feature = explicit_focus_requested and any(
                index in targeted_exons.get(label, set())
                or (not targeted_exons and index in effective_primary_focus_exons)
                for label, index in info["exon_indices"].items()
            )
            delta = "context"
            if is_requested_feature and desired_effect in {"inclusion", "skipping"}:
                delta = "increase" if desired_effect == "inclusion" else "decrease"
        elif len(present) == 1:
            single = next(iter(present))
            delta = "increase" if single in increase_set else "decrease" if single in decrease_set else "context"
        else:
            delta = "context"
        absent = sorted(str(x) for x in (all_isoforms - present) if x)
        present_sorted = sorted(str(x) for x in present)
        covers_all_isoforms = not absent
        coding_flags = info.get("coding_flags") or {}
        coding_consensus = bool(all(coding_flags.get(lab) for lab in present))
        delta_per_isoform: Dict[str, str] = {}
        for iso_label in present_sorted:
            if iso_label in increase_set and iso_label not in decrease_set:
                iso_delta = "increase"
            elif iso_label in decrease_set and iso_label not in increase_set:
                iso_delta = "decrease"
            elif iso_label in increase_set and iso_label in decrease_set:
                if desired_effect == "inclusion":
                    iso_delta = "increase"
                elif desired_effect == "skipping":
                    iso_delta = "decrease"
                else:
                    iso_delta = "context"
            else:
                iso_delta = "context"
            delta_per_isoform[iso_label] = iso_delta
        comparison_entry = {
            "chrom": info["chrom"],
            "position": info["position"],
            "site": info["site"],
            "strand": info["strand"],
            "present_in": present_sorted,
            "transcript_ids": present_sorted,
            "absent_in": absent,
            "exon_indices": {k: int(v) for k, v in info["exon_indices"].items()},
            "covers_all_isoforms": covers_all_isoforms,
        }
        plan_entry = {
            "chrom": info["chrom"],
            "position": info["position"],
            "site": info["site"],
            "strand": info["strand"],
            "delta_direction": delta,
            "present_in": present_sorted,
            "transcript_ids": present_sorted,
            "absent_in": absent,
            "exon_indices": {k: int(v) for k, v in info["exon_indices"].items()},
            "uniqueness": "unique" if len(present) == 1 else "shared",
            "all_coding": coding_consensus,
            "covers_all_isoforms": covers_all_isoforms,
            "delta_per_isoform": delta_per_isoform,
        }
        if has_increase and has_decrease:
            plan_entry["isoform_abundance_objectives"] = dict(delta_per_isoform)
            plan_entry["delta_per_isoform_scope"] = "desired_objectives_not_predicted_effects"
            plan_entry["directional_evidence_status"] = "shared_site_opposing_isoform_objectives"
            plan_entry["directional_evidence_note"] = (
                "This boundary is present in isoforms with opposing abundance objectives. "
                "Those desired outcomes are not predicted site-specific effects. An indirect "
                "selective mechanism requires separate evidence; shared-site anatomy alone does not establish it."
            )
        canonical_exon_labels = sorted(
            {
                int(value)
                for value in info["exon_indices"].values()
                if isinstance(value, int)
            }
        )
        if len(canonical_exon_labels) == 1:
            comparison_entry["exon_label"] = canonical_exon_labels[0]
            plan_entry["exon_label"] = canonical_exon_labels[0]
        plan.append(plan_entry)
        comparisons.append(comparison_entry)

    plan.sort(key=lambda item: (item["chrom"], item["position"], item["site"]))
    comparisons.sort(key=lambda item: (item["chrom"], item["position"], item["site"]))

    # Prune shared context sites only when the user explicitly focuses on exons.
    if explicit_focus_requested:
        focus_exons: Set[int] = {
            int(val)
            for val in effective_primary_focus_exons
            if isinstance(val, int)
        }
        for iso_targets in targeted_exons.values():
            for exon_idx in iso_targets:
                try:
                    focus_exons.add(int(exon_idx))
                except Exception:
                    continue

        for entry in plan:
            uniqueness_flag = (entry.get("uniqueness") or "").strip().lower()
            delta_flag = (entry.get("delta_direction") or "").strip().lower()
            if uniqueness_flag == "unique" or delta_flag != "context":
                for val in (entry.get("exon_indices") or {}).values():
                    try:
                        focus_exons.add(int(val))
                    except Exception:
                        continue

        if focus_exons:
            refined_plan: List[Dict[str, Any]] = []
            refined_comparisons: List[Dict[str, Any]] = []
            for entry, comp in zip(plan, comparisons):
                if (
                    (entry.get("delta_direction") or "").strip().lower() == "context"
                    and bool(entry.get("covers_all_isoforms"))
                ):
                    intersects_focus = False
                    for val in (entry.get("exon_indices") or {}).values():
                        try:
                            if int(val) in focus_exons:
                                intersects_focus = True
                                break
                        except Exception:
                            continue
                    if not intersects_focus:
                        continue
                refined_plan.append(entry)
                refined_comparisons.append(comp)
            plan = refined_plan
            comparisons = refined_comparisons
        else:
            refined_plan = []
            refined_comparisons = []
            for entry, comp in zip(plan, comparisons):
                if (
                    (entry.get("delta_direction") or "").strip().lower() == "context"
                    and bool(entry.get("covers_all_isoforms"))
                ):
                    continue
                refined_plan.append(entry)
                refined_comparisons.append(comp)
            plan = refined_plan
            comparisons = refined_comparisons

    def _entry_hits_focus(entry: Dict[str, Any]) -> bool:
        exon_idx_map = entry.get("exon_indices") or {}
        if targeted_exons:
            for iso_label, targets in targeted_exons.items():
                if not targets:
                    continue
                entry_idx = exon_idx_map.get(str(iso_label))
                if entry_idx is None:
                    continue
                try:
                    if int(entry_idx) in targets:
                        return True
                except Exception:
                    continue
            if not exon_idx_map:
                present_labels = {str(lbl) for lbl in entry.get("present_in") or [] if lbl}
                for iso_label, targets in targeted_exons.items():
                    if targets and iso_label in present_labels:
                        return True
            # Ordinal numbers on unrelated transcripts do not identify the
            # requested exon when a reference-specific target is available.
            if not (structured_goal or {}).get("default_exon_context_reference"):
                return False
            # A declared default exon context retains the existing global-focus
            # behavior for separate named objectives. Program-level selection
            # still binds each named route to its own reference.
        if isinstance(effective_focus_exon_idx, int):
            for idx_val in exon_idx_map.values():
                try:
                    if int(idx_val) == effective_focus_exon_idx:
                        return True
                except Exception:
                    continue
        if effective_primary_focus_exons:
            for idx_val in exon_idx_map.values():
                try:
                    if int(idx_val) in effective_primary_focus_exons:
                        return True
                except Exception:
                    continue
        return False

    def _preserve_discriminatory_unique_site(entry: Dict[str, Any]) -> bool:
        if single_isoform_run:
            return False
        uniqueness_flag = (entry.get("uniqueness") or "").strip().lower()
        if uniqueness_flag != "unique":
            return False
        delta_flag = (entry.get("delta_direction") or "").strip().lower()
        return delta_flag != "context"

    apply_focus_filter = explicit_focus_requested and (
        bool(targeted_exons)
        or bool(effective_primary_focus_exons)
        or isinstance(effective_focus_exon_idx, int)
    )
    if apply_focus_filter:
        filtered_plan: List[Dict[str, Any]] = []
        filtered_comparisons: List[Dict[str, Any]] = []
        for entry, comp in zip(plan, comparisons):
            # User-facing exon labels may not match transcript-local exon indices across
            # isoforms. Preserve isoform-discriminating unique junctions alongside the
            # exact focus hits so exon-skipping plans keep the relevant donor/acceptor pair.
            if _entry_hits_focus(entry) or _preserve_discriminatory_unique_site(entry):
                filtered_plan.append(entry)
                filtered_comparisons.append(comp)
        # Safety fallback: if strict focus leaves no sites, preserve prior unique-site behavior.
        if not filtered_plan:
            for entry, comp in zip(plan, comparisons):
                if _preserve_discriminatory_unique_site(entry):
                    filtered_plan.append(entry)
                    filtered_comparisons.append(comp)
                    continue
                if _entry_hits_focus(entry):
                    filtered_plan.append(entry)
                    filtered_comparisons.append(comp)
        plan = filtered_plan
        comparisons = filtered_comparisons

    def _co_skipping_exon_blocks() -> List[Tuple[int, int, Set[int]]]:
        if not isinstance(structured_goal, dict):
            return []
        raw_sources: List[Dict[str, Any]] = [
            objective
            for objective in isoform_objectives
            if isinstance(objective, dict)
        ]
        raw_sources.extend(
            program
            for program in structured_goal.get("design_programs") or []
            if isinstance(program, dict)
        )
        blocks: List[Tuple[int, int, Set[int]]] = []
        seen_blocks: Set[Tuple[int, ...]] = set()
        for source in raw_sources:
            exon_values = constraint_rules._normalize_exon_label_collection(source.get("exon_labels"))
            if len(exon_values) < 2:
                continue
            if str(source.get("desired_effect") or "").strip().lower() != "skipping":
                continue
            ordered = tuple(sorted({int(value) for value in exon_values}))
            if len(ordered) < 2 or ordered in seen_blocks:
                continue
            seen_blocks.add(ordered)
            blocks.append((ordered[0], ordered[-1], set(ordered)))
        return blocks

    def _entry_exon_index_values(entry: Dict[str, Any]) -> Set[int]:
        values: Set[int] = set()
        exon_idx_map = entry.get("exon_indices") or {}
        if isinstance(exon_idx_map, dict):
            for idx_val in exon_idx_map.values():
                try:
                    values.add(int(idx_val))
                except Exception:
                    continue
        try:
            if entry.get("exon_index") is not None:
                values.add(int(entry.get("exon_index")))
        except Exception:
            pass
        return values

    co_skip_blocks = _co_skipping_exon_blocks()
    if co_skip_blocks:
        outer_plan: List[Dict[str, Any]] = []
        outer_comparisons: List[Dict[str, Any]] = []
        for entry, comp in zip(plan, comparisons):
            site_kind = str(entry.get("site") or "").strip().lower()
            entry_indices = _entry_exon_index_values(entry)
            keep = False
            for first_exon, last_exon, _block in co_skip_blocks:
                if site_kind == "acceptor" and first_exon in entry_indices:
                    keep = True
                    break
                if site_kind == "donor" and last_exon in entry_indices:
                    keep = True
                    break
            if not keep:
                continue
            annotated = dict(entry)
            annotated["co_skipping_outer_site"] = True
            annotated["co_skipping_blocks"] = [
                sorted(block)
                for first_exon, last_exon, block in co_skip_blocks
                if (
                    (site_kind == "acceptor" and first_exon in entry_indices)
                    or (site_kind == "donor" and last_exon in entry_indices)
                )
            ]
            outer_plan.append(annotated)
            outer_comparisons.append(comp)
        if outer_plan:
            plan = outer_plan
            comparisons = outer_comparisons

    requested_focus_labels = []
    for owner in [structured_goal or {}, *isoform_objectives]:
        labels = owner.get("exon_labels")
        requested_focus_labels.extend(labels if isinstance(labels, list) else [labels])
        requested_focus_labels.append(owner.get("exon_label"))
    named_focus = any(isinstance(label, str) and label.strip()
                      and not constraint_rules._normalize_exon_label_collection(label)
                      for label in requested_focus_labels)
    if named_focus and explicit_focus_requested and not explicit_targets and not targeted_exons:
        # A named, unlocalized exon is not the ordinary exon sharing its digits,
        # nor permission to substitute the reference's other splice sites.
        return [], []

    if explicit_targets:
        explicit_plan_overrides_base = (
            _coerce_bool(structured_goal.get("focus_exons_only")) is True
            or named_focus
            or str(structured_goal.get("explicit_splice_targets_source") or "").strip().lower()
            in {"evaluation_targets", "clarification_answers", "clarification_answer"}
        )
        explicit_base_plan = [] if explicit_plan_overrides_base else plan
        explicit_plan = site_mapping._explicit_splice_plan_from_targets(
            explicit_targets,
            isoform_transcripts,
            existing_plan=explicit_base_plan,
            primary_focus_exons=primary_focus_exons,
        )
        if explicit_plan_overrides_base:
            plan, comparisons = site_mapping._merge_explicit_splice_plan_entries([], [], explicit_plan)
        else:
            plan, comparisons = site_mapping._merge_explicit_splice_plan_entries(plan, comparisons, explicit_plan)

    return plan, comparisons


def _compute_gene_wide_exon_rankings(structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Rank gene-wide exons by transcript coverage and GTEx-weighted abundance for knockdown."""
    gene = structured_goal.get("gene_symbol")
    if not gene:
        return None
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")

    try:
        tx_listing = services.list_transcripts(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception as exc:  # pragma: no cover - network
        print(f"[warn] Failed to list transcripts for gene-wide knockdown: {exc}")
        return None
    if isinstance(tx_listing, dict) and tx_listing.get("error"):
        status = tx_listing.get("status") or "error"
        print(f"[warn] Transcript listing error ({status}): {tx_listing.get('error')}")
        return None

    transcripts = tx_listing.get("transcripts") or []
    if not transcripts:
        print("[warn] No transcripts found for gene-wide knockdown ranking.")
        return None

    weights: Dict[str, float] = {}
    selected_tissues: List[Dict[str, Any]] = []
    if species != "human":
        expr_payload = {"error": "gtex_unsupported_species", "species": species}
    else:
        try:
            expr_payload = gtex_transcript_expression(json.dumps(structured_goal, ensure_ascii=False))
        except Exception as exc:  # pragma: no cover - network
            expr_payload = {"error": str(exc)}
    if isinstance(expr_payload, dict) and not expr_payload.get("error"):
        for entry in expr_payload.get("expressions") or []:
            tid = (entry.get("transcript_id") or "").split(".", 1)[0]
            med = entry.get("median")
            try:
                med_val = float(med)
            except Exception:
                continue
            if med_val > 0:
                weights[tid] = med_val
        for tissue in expr_payload.get("tissues") or []:
            if isinstance(tissue, dict):
                selected_tissues.append({"id": tissue.get("id"), "label": tissue.get("label")})

    span_map: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    total_transcripts = 0
    total_weight = 0.0
    chrom_counts: Dict[str, int] = {}
    strand_counts: Dict[str, int] = {}
    exon_order_hint: Dict[Tuple[str, str, int, int], int] = {}
    terminal_coding_spans: Set[Tuple[str, str, int, int]] = set()

    for tx in transcripts:
        tx_id = tx.get("id")
        if not tx_id:
            continue
        total_transcripts += 1
        base_tid = tx_id.split(".", 1)[0]
        weight = weights.get(base_tid, 1.0 if weights else 1.0)
        total_weight += weight
        try:
            structure = reference_choice._fetch_transcript_structure(tx_id)
        except (EnsemblServiceError, FrozenDependencyUnavailableError):
            raise
        except Exception as exc:  # pragma: no cover - network
            print(f"[warn] Skipping transcript {tx_id}: {exc}")
            continue
        chrom = structure.get("seq_region_name")
        strand_val = structure.get("strand")
        strand_char = "+" if int(strand_val or 1) == 1 else "-"
        if chrom:
            chrom_counts[str(chrom)] = chrom_counts.get(str(chrom), 0) + 1
        strand_counts[strand_char] = strand_counts.get(strand_char, 0) + 1
        exons_tx = structure.get("exons_tx") or []
        last_coding_idx = None
        coding_indices: List[int] = []
        for idx, exon in enumerate(exons_tx, 1):
            if exon.get("contains_coding"):
                last_coding_idx = idx
                coding_indices.append(idx)
        for idx, exon in enumerate(exons_tx, 1):
            try:
                start_bp = int(exon.get("start"))
                end_bp = int(exon.get("end"))
            except Exception:
                continue
            key = (str(chrom), strand_char, start_bp, end_bp)
            entry = span_map.setdefault(
                key,
                {
                    "chrom": str(chrom),
                    "strand": strand_char,
                    "start": start_bp,
                    "end": end_bp,
                    "count": 0,
                    "weight": 0.0,
                    "transcripts": set(),
                    "coding_count": 0,
                    "length": abs(end_bp - start_bp) + 1,
                    "phase": exon.get("phase"),
                    "end_phase": exon.get("end_phase"),
                },
            )
            entry["count"] += 1
            entry["weight"] += weight
            entry["transcripts"].add(tx_id)
            if exon.get("contains_coding"):
                entry["coding_count"] += 1
                # Treat first and last coding exons as terminal for PTC heuristic
                if coding_indices:
                    first_coding_idx = coding_indices[0]
                else:
                    first_coding_idx = None
                if (
                    (last_coding_idx is not None and idx == last_coding_idx)
                    or (first_coding_idx is not None and idx == first_coding_idx)
                ):
                    terminal_coding_spans.add(key)
            exon_order_hint.setdefault(key, idx)

    if not span_map:
        return None

    most_common_chrom = max(chrom_counts.items(), key=lambda kv: kv[1])[0] if chrom_counts else None
    most_common_strand = max(strand_counts.items(), key=lambda kv: kv[1])[0] if strand_counts else "+"
    if total_weight <= 0:
        total_weight = float(total_transcripts or 1)

    exons_ranked: List[Dict[str, Any]] = []
    for entry in span_map.values():
        count = entry["count"]
        weight_sum = entry["weight"]
        fraction = float(count) / float(total_transcripts) if total_transcripts else 0.0
        expr_fraction = float(weight_sum) / float(total_weight) if total_weight else None
        length = entry.get("length")
        coding_count = entry.get("coding_count", 0)
        is_terminal_coding = (entry["chrom"], entry["strand"], entry["start"], entry["end"]) in terminal_coding_spans
        length_mod3 = None
        try:
            length_mod3 = length % 3 if length is not None else None
        except Exception:
            length_mod3 = None
        ptc_likely = bool(
            coding_count > 0
            and not is_terminal_coding
            and length is not None
            and length_mod3 is not None
            and length_mod3 != 0
        )
        exons_ranked.append(
            {
                "chrom": entry["chrom"],
                "strand": entry["strand"],
                "start": entry["start"],
                "end": entry["end"],
                "frequency": count,
                "fraction": fraction,
                "expression_weight": weight_sum,
                "expression_fraction": expr_fraction,
                "transcripts": sorted(entry["transcripts"]),
                "coding_count": coding_count,
                "length": length,
                "length_mod3": length_mod3,
                "ptc_likely": ptc_likely,
                "terminal_coding": is_terminal_coding,
                "order_hint": exon_order_hint.get((entry["chrom"], entry["strand"], entry["start"], entry["end"])),
            }
        )

    exons_ranked.sort(
        key=lambda x: (
            -(x["expression_fraction"] if isinstance(x.get("expression_fraction"), (int, float)) else -1),
            -x["frequency"],
            x.get("order_hint") if x.get("order_hint") is not None else x["start"],
            x["end"],
        )
    )

    bed_rows: List[List[Any]] = []
    ptc_candidates: List[Dict[str, Any]] = []
    ptc_bed_rows: List[List[Any]] = []
    for idx, exon in enumerate(exons_ranked, 1):
        chrom = exon["chrom"] or most_common_chrom or "chr?"
        strand = exon["strand"] or most_common_strand or "+"
        start0 = max(0, int(exon["start"]) - 1)
        end_bp = int(exon["end"])
        label = f"exon_rank{idx}"
        bed_rows.append([chrom, start0, end_bp, label, 0, strand])
        if exon.get("ptc_likely"):
            ptc_entry = dict(exon)
            ptc_entry["label"] = label
            ptc_candidates.append(ptc_entry)
            ptc_bed_rows.append([chrom, start0, end_bp, f"ptc_{label}", 0, strand])

    return {
        "exons": exons_ranked,
        "ptc_candidates": ptc_candidates,
        "tissues": selected_tissues,
        "weights_available": bool(weights),
        "bed_rows": bed_rows,
        "ptc_bed_rows": ptc_bed_rows,
        "chrom_hint": most_common_chrom,
        "strand_hint": most_common_strand,
        "transcript_count": total_transcripts,
    }


def _build_canonical_ptc_candidates(
    structured_goal: Dict[str, Any], gene_wide: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Return canonical PTC candidates and BED rows for knockdown/NMD targeting."""

    def _span_key_variants(chrom: Any, strand: str, start: int, end: int) -> Set[Tuple[str, str, int, int]]:
        chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom)
        variants = []
        for cand in (chrom_norm, chrom_short, chrom):
            if cand:
                variants.append(str(cand))
        if chrom_short and not str(chrom_short).startswith("chr"):
            variants.append(f"chr{chrom_short}")
        return {(c, strand, int(start), int(end)) for c in variants}

    def _exon_strand(val: Any, default: str = "+") -> str:
        try:
            if int(val) == -1:
                return "-"
        except Exception:
            pass
        if str(val).strip() == "-":
            return "-"
        return default

    gene = structured_goal.get("gene_symbol")
    if not gene or not gene_wide:
        return None
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")

    try:
        tx_listing = services.list_transcripts(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception as exc:  # pragma: no cover - network
        print(f"[warn] Failed to list transcripts for canonical PTC selection: {exc}")
        return None
    if isinstance(tx_listing, dict) and tx_listing.get("error"):
        print(f"[warn] Transcript listing error: {tx_listing.get('error')}")
        return None

    transcripts = tx_listing.get("transcripts") or []
    if not transcripts:
        return None

    canonical_entry = next((t for t in transcripts if t.get("is_canonical")), None)
    canonical_struct: Optional[Dict[str, Any]] = None

    def _tx_length(struct: Dict[str, Any]) -> int:
        total = 0
        for ex in struct.get("exons_tx") or []:
            try:
                total += abs(int(ex.get("end")) - int(ex.get("start"))) + 1
            except Exception:
                continue
        return total

    if canonical_entry and canonical_entry.get("id"):
        try:
            canonical_struct = reference_choice._fetch_transcript_structure(canonical_entry["id"])
        except EnsemblServiceError:
            raise
        except Exception as exc:  # pragma: no cover - network
            print(f"[warn] Failed to fetch canonical transcript {canonical_entry['id']}: {exc}")
            canonical_struct = None

    if canonical_struct is None:
        longest: Optional[Tuple[int, Dict[str, Any], Dict[str, Any]]] = None
        for tx in transcripts:
            tid = tx.get("id")
            if not tid:
                continue
            try:
                struct = reference_choice._fetch_transcript_structure(tid)
            except EnsemblServiceError:
                raise
            except Exception:
                continue
            tx_len = _tx_length(struct)
            if longest is None or tx_len > longest[0]:
                longest = (tx_len, tx, struct)
        if longest:
            canonical_entry = longest[1]
            canonical_struct = longest[2]

    if canonical_struct is None or canonical_entry is None:
        return None

    genome = strategy_rules._load_genome_fasta(species)
    if not genome:
        return None

    strand_val = canonical_struct.get("strand")
    strand_char = "+" if int(strand_val or 1) == 1 else "-"
    chrom_hint = canonical_struct.get("seq_region_name") or gene_wide.get("chrom_hint")

    gene_wide_map: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    for exon in gene_wide.get("exons") or []:
        try:
            start = int(exon.get("start"))
            end = int(exon.get("end"))
        except Exception:
            continue
        exon_strand_char = _exon_strand(exon.get("strand") or gene_wide.get("strand_hint"), strand_char)
        span_keys = _span_key_variants(exon.get("chrom") or chrom_hint, exon_strand_char, start, end)
        for key in span_keys:
            gene_wide_map[key] = exon

    coding_indices = [idx for idx, ex in enumerate(canonical_struct.get("exons_tx") or [], 1) if ex.get("contains_coding")]
    if not coding_indices:
        return None
    first_coding_idx = min(coding_indices)
    last_coding_idx = max(coding_indices)

    candidates: List[Dict[str, Any]] = []
    exons_tx = canonical_struct.get("exons_tx") or []
    for idx, exon in enumerate(exons_tx, 1):
        if not exon.get("contains_coding"):
            continue
        # Skip first and terminal coding exons for NMD targeting
        if idx == first_coding_idx or idx == last_coding_idx:
            continue
        try:
            start_bp = int(exon.get("start"))
            end_bp = int(exon.get("end"))
        except Exception:
            continue
        length = abs(end_bp - start_bp) + 1
        if length % 3 == 0:
            continue
        exon_strand_char = _exon_strand(exon.get("strand"), strand_char)
        chrom_val = exon.get("seq_region_name") or canonical_struct.get("seq_region_name") or chrom_hint
        span_keys = _span_key_variants(chrom_val, exon_strand_char, start_bp, end_bp)
        if not span_keys:
            continue
        chrom_label = None
        metadata = None
        for key in sorted(span_keys):
            if key in gene_wide_map:
                metadata = gene_wide_map[key]
                chrom_label = key[0]
                break
        if chrom_label is None and span_keys:
            chrom_label = sorted(span_keys)[0][0]
        canonical_id = canonical_entry.get("id")
        candidate = {
            "chrom": chrom_label,
            "strand": exon_strand_char,
            "start": start_bp,
            "end": end_bp,
            "canonical_index": idx,
            "length": length,
            "length_mod3": length % 3,
            "ptc_likely": True,
            "transcripts": [canonical_id] if canonical_id else [],
            "coding_count": 1,
        }
        if metadata:
            for field in (
                "frequency",
                "fraction",
                "expression_weight",
                "expression_fraction",
                "transcripts",
                "coding_count",
                "length",
                "length_mod3",
                "ptc_likely",
                "terminal_coding",
                "order_hint",
            ):
                if field in metadata and metadata.get(field) is not None:
                    candidate[field] = metadata[field]
            meta_txs = metadata.get("transcripts")
            if isinstance(meta_txs, list):
                merged = {tx for tx in (candidate.get("transcripts") or []) if tx}
                merged.update(str(tx) for tx in meta_txs if tx)
                if merged:
                    candidate["transcripts"] = sorted(merged)
        candidates.append(candidate)

    if not candidates:
        if os.environ.get("PTC_DEBUG"):
            print(f"[ptc] No canonical PTC-length exons found for {gene}")
        return None

    sim_map = strategy_rules._simulate_ptc_after_skipping(canonical_struct, genome)
    kept: List[Dict[str, Any]] = []
    for cand in candidates:
        span_keys = _span_key_variants(cand.get("chrom"), cand.get("strand"), cand.get("start"), cand.get("end"))
        sim_result = None
        matched_chrom = None
        for key in span_keys:
            sim_result = sim_map.get(key)
            if sim_result:
                matched_chrom = key[0]
                break
        if not sim_result:
            continue
        if sim_result.get("nmd_predicted") or sim_result.get("premature_stop"):
            cand.update(sim_result)
            if matched_chrom:
                cand["chrom"] = matched_chrom
            kept.append(cand)

    if not kept:
        if os.environ.get("PTC_DEBUG"):
            print(f"[ptc] No simulated stops after skipping canonical exons for {gene}")
        return None

    ptc_bed_rows: List[List[Any]] = []
    seen_idx: Set[int] = set()
    for ex in sorted(kept, key=lambda e: int(e.get("canonical_index", 0))):
        idx_val = int(ex.get("canonical_index", 0))
        if idx_val in seen_idx:
            continue
        seen_idx.add(idx_val)
        chrom = ex.get("chrom") or chrom_hint or gene_wide.get("chrom_hint")
        strand = ex.get("strand") or strand_char
        start0 = max(0, int(ex.get("start")) - 1)
        end_bp = int(ex.get("end"))
        ptc_bed_rows.append([chrom, start0, end_bp, f"exon{idx_val}", 0, strand])

    return {
        "ptc_candidates": kept,
        "ptc_bed_rows": ptc_bed_rows,
        "chrom_hint": chrom_hint,
        "strand_hint": strand_char,
        "canonical_transcript_id": canonical_entry.get("id"),
    }


def _ensure_ptc_splice_plan(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    *,
    user_request: Optional[str] = None,
) -> bool:
    if not isinstance(structured_goal, dict):
        return False

    if not _coerce_bool(structured_goal.get("run_splice_router")):
        return False

    existing_plan = structured_goal.get("splice_site_plan")
    if isinstance(existing_plan, list) and existing_plan:
        return False

    ptc_isoforms = structured_goal.get("ptc_isoform_transcripts")
    ptc_candidates = structured_goal.get("ptc_candidates") or []
    gene_wide = structured_goal.get("gene_wide_exons") or {}

    if not ptc_isoforms and not ptc_candidates:
        return False

    ptc_hints: List[Dict[str, Any]] = []

    if not ptc_isoforms:
        iso_label = None
        for cand in ptc_candidates:
            txs = cand.get("transcripts")
            if isinstance(txs, list) and txs:
                iso_label = str(txs[0])
                break
        if not iso_label:
            gene_symbol = structured_goal.get("gene_symbol") or "GENE"
            iso_label = f"{gene_symbol}-canonical"

        strand_hint = gene_wide.get("strand_hint")
        if not strand_hint:
            for cand in ptc_candidates:
                if cand.get("strand") is not None:
                    strand_hint = cand.get("strand")
                    break
        strand_hint = "-" if str(strand_hint).strip() in {"-", "-1"} else "+"

        chrom_hint = gene_wide.get("chrom_hint")
        if not chrom_hint:
            for cand in ptc_candidates:
                chrom_hint = cand.get("chrom")
                if chrom_hint:
                    break

        exons_tx: List[Dict[str, Any]] = []
        sites: List[Dict[str, Any]] = []
        fallback_index = 1
        for cand in ptc_candidates:
            idx_val = None
            for key in ("canonical_index", "index", "exon_index", "order_hint"):
                raw_val = cand.get(key)
                if raw_val is None:
                    continue
                try:
                    idx_val = int(raw_val)
                    break
                except Exception:
                    idx_val = None
            if idx_val is None:
                idx_val = fallback_index
                fallback_index += 1
            try:
                start_bp = int(cand.get("start"))
                end_bp = int(cand.get("end"))
            except Exception:
                continue
            chrom_val = cand.get("chrom") or chrom_hint
            strand_val = cand.get("strand") or strand_hint
            strand_norm = "-" if str(strand_val).strip() in {"-", "-1"} else "+"
            exons_tx.append(
                {
                    "index": idx_val,
                    "start": start_bp,
                    "end": end_bp,
                    "seq_region_name": chrom_val,
                    "contains_coding": True,
                }
            )
            acceptor = end_bp if strand_norm == "-" else start_bp
            donor = start_bp if strand_norm == "-" else end_bp
            sites.append(
                {
                    "exon_index": idx_val,
                    "chrom": chrom_val,
                    "strand": strand_norm,
                    "acceptor": acceptor,
                    "donor": donor,
                    "coding": True,
                    "acceptor_plan_ok": True,
                    "donor_plan_ok": True,
                }
            )
            ptc_hints.append(
                {
                    "isoform_label": iso_label,
                    "site_hint": f"Exon {idx_val} splice junction (PTC/NMD heuristic)",
                    "desired_delta": "decrease",
                    "exon_label": idx_val,
                    "notes": "Frameshift on skipping -> likely PTC before final junction.",
                }
            )
        if not exons_tx:
            return False
        ptc_isoforms = {
            iso_label: {
                "transcript_id": iso_label,
                "chrom": chrom_hint,
                "strand": strand_hint,
                "exons_tx": exons_tx,
                "sites": sites,
            }
        }
        structured_goal["ptc_isoform_transcripts"] = ptc_isoforms
        final_payload["ptc_isoform_transcripts"] = ptc_isoforms

    if not isinstance(ptc_isoforms, dict) or not ptc_isoforms:
        return False

    iso_labels = list(ptc_isoforms.keys())
    if not ptc_hints and ptc_candidates:
        iso_label_primary = iso_labels[0]
        fallback_index = 1
        for cand in ptc_candidates:
            idx_val = None
            for key in ("canonical_index", "index", "exon_index", "order_hint"):
                raw_val = cand.get(key)
                if raw_val is None:
                    continue
                try:
                    idx_val = int(raw_val)
                    break
                except Exception:
                    idx_val = None
            if idx_val is None:
                idx_val = fallback_index
                fallback_index += 1
            ptc_hints.append(
                {
                    "isoform_label": iso_label_primary,
                    "site_hint": f"Exon {idx_val} splice junction (PTC/NMD heuristic)",
                    "desired_delta": "decrease",
                    "exon_label": idx_val,
                    "notes": "Frameshift on skipping -> likely PTC before final junction.",
                }
            )

    structured_goal.setdefault("splice_isoform_objectives", [])
    isoform_objectives = structured_goal.get("splice_isoform_objectives") or []
    for iso_label in iso_labels:
        if any(obj.get("isoform_label") == iso_label for obj in isoform_objectives):
            continue
        isoform_objectives.append(
            {
                "isoform_label": iso_label,
                "desired_abundance": "decrease",
                "role": "context",
                "rationale": "Reduce gene expression via splice redirection to induce PTC/NMD.",
            }
        )
    structured_goal["splice_isoform_objectives"] = isoform_objectives
    final_payload["splice_isoform_objectives"] = isoform_objectives

    if ptc_hints:
        structured_goal.setdefault("site_direction_hints", [])
        existing_hints = structured_goal.get("site_direction_hints") or []
        existing_keys = {
            (hint.get("isoform_label"), hint.get("exon_label"), hint.get("desired_delta"))
            for hint in existing_hints
            if isinstance(hint, dict)
        }
        for hint in ptc_hints:
            key = (hint.get("isoform_label"), hint.get("exon_label"), hint.get("desired_delta"))
            if key not in existing_keys:
                existing_hints.append(hint)
                existing_keys.add(key)
        structured_goal["site_direction_hints"] = existing_hints
        final_payload["site_direction_hints"] = existing_hints

    splice_plan, splice_comparisons = _compute_splice_site_plan(
        isoform_objectives,
        ptc_isoforms,
        structured_goal,
    )
    structured_goal["splice_site_plan"] = splice_plan
    final_payload["splice_site_plan"] = splice_plan
    if splice_comparisons:
        structured_goal["splice_site_comparisons"] = splice_comparisons
        final_payload["splice_site_comparisons"] = splice_comparisons

    if splice_plan:
        steric_regions = strategy_rules._compute_steric_regions(splice_plan, ptc_isoforms, structured_goal)
        if steric_regions:
            structured_goal["steric_regions"] = steric_regions
            final_payload["steric_regions"] = steric_regions
        strategy_analysis = strategy_report._generate_splice_strategy_analysis(
            structured_goal,
            ptc_isoforms,
            splice_plan,
            isoform_objectives,
            user_request=user_request,
        )
        if isinstance(strategy_analysis, dict):
            if strategy_analysis.get("error"):
                structured_goal["splice_strategy_analysis_error"] = strategy_analysis
                final_payload["splice_strategy_analysis_error"] = strategy_analysis
            else:
                structured_goal["splice_strategy_analysis"] = strategy_analysis
                final_payload["splice_strategy_analysis"] = strategy_analysis

    return bool(splice_plan)
