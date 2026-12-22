"""Construct requested region rows and recover declared anchors."""

import csv
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    catalog as reference_sequences, constraints as constraint_rules, motifs as motif_rules,
    overlap as overlap_rules, programs as program_rules, region_rows as row_geometry,
    splice_plan as splice_planning, splice_sites as site_mapping, strategy as strategy_rules,
    tile_files, transcript_choice as reference_choice,
)
from .normalization import _coerce_positive_int
from aso_agents.goal_values import (
    normalize_design_program_site_context as _normalize_design_program_site_context,
    normalize_design_program_site_kind as _normalize_design_program_site_kind, parse_bool as _coerce_bool,
)
from aso_agents.parameter_constraints import DEFAULT_HOMOPOLYMER_LIMIT, get_homopolymer_per_base_limits
from aso_agents.run_layout import scored_table_output_path
from aso_agents.species_config import normalize_species
from aso_agents.tile_table import write_tile_table


def _select_design_program_isoform_label(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    program: Optional[Dict[str, Any]],
    iso_label_primary: Optional[str],
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return None
    if iso_label_primary and iso_label_primary in isoform_transcripts:
        default_label = iso_label_primary
    else:
        default_label = next(iter(isoform_transcripts.keys()), None)
    if not isinstance(program, dict):
        return default_label

    from aso_agents.gapmer_selectivity import resolve_catalog_label
    reference = str(program.get('transcript_id') or '').strip()
    if reference:
        return resolve_catalog_label(reference, isoform_transcripts, isoform_transcripts)
    cohort = program.get('transcript_ids')
    if isinstance(cohort, list) and cohort:
        labels = []
        goal = structured_goal or {}
        primary_species = normalize_species(goal.get('species')) if goal.get('species') else None
        for value in cohort:
            label = resolve_catalog_label(value, isoform_transcripts, isoform_transcripts)
            if label is not None:
                labels.append(label)
                continue
            # A resolved reference in another declared species is enforced by
            # cross-species sequence matching, not looked up in the anchor
            # species' transcript catalog. Unknown/same-species references
            # remain unresolved; accession prefixes are not species evidence.
            secondary = []
            for species, target in (goal.get('cross_species_targets') or {}).items():
                if not isinstance(target, dict) or target.get('status') != 'resolved':
                    continue
                if not primary_species or normalize_species(species) == primary_species:
                    continue
                evidence = target.get('reference_evidence') or []
                if value in (target.get('transcript_ids') or []) and any(
                        value in {record.get('id'), record.get('versioned_id')}
                        and normalize_species(record.get('species') or species) == normalize_species(species)
                        for record in evidence if isinstance(record, dict)):
                    secondary.append(species)
            if len(secondary) != 1:
                return None
        return default_label if default_label in labels else labels[0] if labels else None

    explicit_label = str(program.get("isoform_label") or "").strip()
    if explicit_label and explicit_label in isoform_transcripts:
        return explicit_label

    text = program_rules._design_program_text(program)
    if not text:
        return default_label

    def _match_any(needles: Tuple[str, ...]) -> Optional[str]:
        for label in isoform_transcripts.keys():
            label_text = str(label).strip().lower()
            if any(needle in label_text for needle in needles):
                return str(label)
        return None

    if any(token in text for token in ("skipped", "exon-skipped", "delta", "δ", "excluded")):
        matched = _match_any(("skipped", "delta", "Δ", "excluded"))
        if matched:
            return matched
    if any(token in text for token in ("included", "inclusion", "full-length")):
        matched = _match_any(("included", "full-length", "canonical"))
        if matched:
            return matched
    return default_label


def _design_program_cdna_span(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label: Optional[str],
) -> Optional[Tuple[str, int, str]]:
    if not isinstance(isoform_transcripts, dict) or not iso_label:
        return None
    entry = isoform_transcripts.get(iso_label)
    if not isinstance(entry, dict):
        return None
    exons_tx = _ensure_cdna_positions(entry.get("exons_tx") or [])
    if not exons_tx:
        return None
    cdna_end = 0
    for exon in exons_tx:
        if not isinstance(exon, dict):
            continue
        try:
            exon_end = int(exon.get("cdna_end") or 0)
        except Exception:
            exon_end = 0
        if exon_end > cdna_end:
            cdna_end = exon_end
    if cdna_end <= 0:
        return None
    chrom = str(entry.get("transcript_id") or entry.get("id") or iso_label).strip() or str(iso_label)
    strand = "+" if str(entry.get("strand") or "").strip() not in {"-", "-1"} else "-"
    return chrom, int(cdna_end), strand


def _design_program_goal_copy(
    structured_goal: Dict[str, Any],
    program: Dict[str, Any],
) -> Dict[str, Any]:
    goal_for_program = deepcopy(structured_goal)
    profiles = structured_goal.get("chemistry_profiles")
    if (isinstance(profiles, dict) and "goal_chemistry_input" in profiles
            and structured_goal.get("chemistry") == profiles.get("goal_chemistry_summary")):
        if profiles["goal_chemistry_input"] is None:
            goal_for_program.pop("chemistry", None)
        else:
            goal_for_program["chemistry"] = deepcopy(profiles["goal_chemistry_input"])
    if program.get("chemistry_policy") == "leave_unspecified":
        goal_for_program.pop("chemistry", None)
    elif "chemistry" in program:
        goal_for_program.pop("chemistry_policy", None)
    for key in (
        "program_id",
        "label",
        "modality",
        "objective",
        "notes",
        "target_context",
        "oligoai_evaluation",
        "target_region",
        "intent",
        "desired_delta",
        "desired_effect",
        "length",
        "isoform_label",
        "transcript_id",
        "exon_label",
        "site_kind",
        "site_context",
        "focus_exons_only",
        "run_splice_eval",
        "run_splice_router",
        "chemistry",
        "chemistry_policy",
    ):
        if key in program:
            if key == "oligoai_evaluation":
                from aso_agents.oligoai import condition_options
                goal_for_program[key] = condition_options(structured_goal, program)
            else:
                goal_for_program[key] = deepcopy(program.get(key))
    flanks = program.get("flanks")
    if isinstance(flanks, dict) and flanks:
        goal_for_program["flanks"] = deepcopy(flanks)
    explicit_targets = program.get("explicit_splice_targets")
    if isinstance(explicit_targets, list) and explicit_targets:
        goal_for_program["explicit_splice_targets"] = deepcopy(explicit_targets)
    goal_for_program.pop("design_programs", None)
    return goal_for_program


def _build_program_target_region_rows(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    program: Dict[str, Any],
    *,
    output_level: str,
    iso_label_primary: Optional[str] = None,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    from . import features as feature_rules
    meta: Dict[str, Any] = {}
    # A target feature can be stated once for a whole panel while individual
    # design programs vary length or chemistry. Keep an explicit per-program
    # feature authoritative, but inherit the panel feature when it is absent.
    target_region = (
        strategy_rules._normalize_target_region(program.get("target_region"))
        or strategy_rules._normalize_target_region(structured_goal.get("target_region"))
    )
    if not target_region and isinstance(program.get("flanks"), dict):
        # A named feature with an explicit flank window is a typed region,
        # even if intake omitted the redundant target_region field. Keep
        # multiple or conflicting feature scopes unresolved.
        features = {constraint.get("feature_name") for constraint in
                    row_geometry._program_region_constraints(program)
                    if constraint.get("source_type") == "transcript_feature"
                    and constraint.get("operator") != "exclude"}
        if features in ({"start_codon"}, {"translation_start"}):
            target_region = "translation_start"
    if not target_region:
        return [], meta

    goal_for_program = _design_program_goal_copy(structured_goal, program)
    goal_for_program["target_region"] = target_region
    goal_for_program["isoform_transcripts"] = isoform_transcripts
    goal_for_program.pop("junction_gapmers", None)
    explicit_window = None
    if program.get('coordinate_space') == 'cdna' and ('start' in program or 'end' in program):
        convention = program.get('coordinate_convention')
        start, end = program.get('start'), program.get('end')
        if convention not in {'bed0_half_open', 'one_based_inclusive'} or type(start) is not int or type(end) is not int:
            return [], {'error': 'explicit_transcript_window_contract_incomplete'}
        start0 = start - (convention == 'one_based_inclusive')
        iso_label = _select_design_program_isoform_label(isoform_transcripts, program, iso_label_primary, structured_goal)
        entry = isoform_transcripts.get(iso_label) or {}
        length = sum(int(exon['end']) - int(exon['start']) + 1 for exon in entry.get('exons_tx') or [])
        if not (0 <= start0 < end <= length):
            return [], {'error': 'explicit_transcript_window_outside_resolved_reference'}
        explicit_window = tile_files._map_cdna_bed_rows_to_genomic([
            [entry.get('transcript_id') or iso_label, start0, end, program.get('label') or 'requested_window', 0,
             row_geometry._strand_char(entry.get('strand'))]], entry, iso_label)
        # An absolute interval names a feature; its typed overlap policy decides
        # whether the oligo must fit inside it or may extend into flanking RNA.
        # Match by resolved geometry, never by label or request prose.
        def geometry(rows):
            return sorted((str(row[0]).removeprefix('chr'), int(row[1]), int(row[2])) for row in rows)
        matching_rules = []
        for constraint in feature_rules._constraint_entries_for_scope(structured_goal, program=program):
            rows = feature_rules._constraint_rows_in_output_space(structured_goal=structured_goal,
                constraint=constraint, output_space='genomic', base_rows=explicit_window,
                isoform_transcripts=isoform_transcripts, iso_label_primary=iso_label)
            if rows and geometry(rows) == geometry(explicit_window) and constraint.get('operator') != 'exclude':
                matching_rules.append(constraint)
        if matching_rules and all(rule.get('aso_overlap_requirement') in {'any_overlap','contains_feature'}
                                  for rule in matching_rules):
            tile_length = _coerce_positive_int(program.get('length')) or constraint_rules._derive_tile_length_from_goal(goal_for_program, goal_for_program.get('chemistry')) or 0
            padding = min(max(0, tile_length - (int(rule.get('minimum_overlap_bp') or 1)
                          if rule.get('aso_overlap_requirement') == 'any_overlap' else end-start0))
                          for rule in matching_rules)
            explicit_window = tile_files._map_cdna_bed_rows_to_genomic([
                [entry.get('transcript_id') or iso_label, max(0,start0-padding), min(length,end+padding),
                 program.get('label') or 'requested_window', 0, row_geometry._strand_char(entry.get('strand'))]], entry, iso_label)
    recovered_window = None
    if target_region == "translation_start":
        flanks = goal_for_program.get("flanks")
        length = _coerce_positive_int(program.get("length"))
        up = strategy_rules._coerce_nonnegative_int(flanks.get("up")) if isinstance(flanks, dict) else None
        down = strategy_rules._coerce_nonnegative_int(flanks.get("down")) if isinstance(flanks, dict) else None
        # A model-supplied anchor narrower than the oligo cannot be tiled.
        # When no user-attested window or explicit region constraint exists,
        # apply the established translation-start default around the anchor.
        if (length and up is not None and down is not None and up + down + 1 < length
                and not structured_goal.get("target_window") and not program.get("target_window")
                and not structured_goal.get("region_constraints") and not program.get("region_constraints")):
            recovered_window = {"reason": "unattested_window_shorter_than_oligo",
                                "original_flanks": {"up": up, "down": down},
                                "minimum_oligo_length": length,
                                "effective_window": "translation_start_default"}
            goal_for_program.pop("flanks", None)
    genomic_rows: List[List[Any]] = []
    if target_region == "cds":
        genomic_rows = row_geometry._build_cds_bed_rows(goal_for_program)
    elif target_region == "translation_start":
        genomic_rows = explicit_window if explicit_window is not None else row_geometry._build_translation_start_bed_rows(goal_for_program)
    elif target_region == "utrs":
        genomic_rows = row_geometry._build_utr_bed_rows(goal_for_program, "utr5") + row_geometry._build_utr_bed_rows(goal_for_program, "utr3")
    elif target_region in {"utr3", "utr5"}:
        genomic_rows = row_geometry._build_utr_bed_rows(goal_for_program, target_region)

    if explicit_window is not None and target_region != 'translation_start':
        genomic_rows = [[row[0], max(row[1], window[1]), min(row[2], window[2]), *row[3:]]
                        for row in genomic_rows for window in explicit_window
                        if str(row[0]).removeprefix('chr') == str(window[0]).removeprefix('chr')
                        and max(row[1], window[1]) < min(row[2], window[2])]

    if not genomic_rows:
        return [], meta

    meta = {
        "sources": ["program_target_region"],
        "target_region": target_region,
    }
    if explicit_window is not None:
        meta['explicit_transcript_window'] = {key:program[key] for key in ('coordinate_space', 'coordinate_convention', 'start', 'end')}
        meta['tile_overlap_requirement'] = 'full_containment'
    if recovered_window:
        meta["window_recovery"] = recovered_window
    if target_region in {"cds", "utr3", "utr5", "utrs"}:
        # A site restricted to an annotated transcript feature must fit in
        # that feature; merely touching its boundary is not sufficient.
        meta["tile_overlap_requirement"] = "full_containment"
    label = str(program.get("label") or program.get("objective") or program.get("program_id") or "program_target").strip()
    genomic_rows = program_rules._relabel_region_rows(genomic_rows, label)
    if output_level == "genomic":
        return genomic_rows, meta

    iso_label = _select_design_program_isoform_label(isoform_transcripts, program, iso_label_primary, structured_goal)
    if not iso_label or iso_label not in isoform_transcripts:
        return [], meta
    cdna_rows = tile_files._map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label], iso_label)
    if cdna_rows:
        meta["isoform_label"] = iso_label
        return program_rules._relabel_region_rows(cdna_rows, label), meta
    return [], meta


def _design_program_window_flanks(program: Dict[str, Any], structured_goal: Dict[str, Any], default_bp: int = 200) -> Tuple[int, int]:
    for source in (program.get("flanks"), structured_goal.get("flanks")):
        if not isinstance(source, dict):
            continue
        up_val = _coerce_positive_int(source.get("up"))
        down_val = _coerce_positive_int(source.get("down"))
        if up_val is not None or down_val is not None:
            up_bp = up_val if up_val is not None else default_bp
            down_bp = down_val if down_val is not None else default_bp
            return max(1, up_bp), max(1, down_bp)
    return default_bp, default_bp


def _collect_program_splice_plan_entries(
    structured_goal: Dict[str, Any],
    program: Dict[str, Any],
) -> List[Dict[str, Any]]:
    splice_plan = structured_goal.get("splice_site_plan")
    if not isinstance(splice_plan, list):
        return []
    from aso_agents.intron_events import program_intron_sites
    intron_sites = program_intron_sites(program, structured_goal.get("isoform_transcripts") or {}, splice_plan)
    if intron_sites is not None:
        return intron_sites

    desired_site_kind = _normalize_design_program_site_kind(program.get("site_kind")) or "both"
    desired_exon = program.get("exon_label")
    if not isinstance(desired_exon, int) and isinstance(structured_goal.get("exon_label"), int):
        desired_exon = int(structured_goal.get("exon_label"))

    isoforms = structured_goal.get("isoform_transcripts") or {}
    references = [program.get("transcript_id"), program.get("isoform_label")]
    if not any(references):
        lock = structured_goal.get("transcript_lock") or {}
        if lock.get("kind") == "explicit_id":
            references = [lock.get("value")]
    has_reference = any(references)
    reference_labels = splice_planning._declared_reference_isoform_labels(isoforms, *references)
    if has_reference and len(reference_labels) != 1:
        return []  # A missing or ambiguous reference cannot select another exon.
    from aso_agents.design_event_consistency import program_event_bindings
    bindings = program_event_bindings(structured_goal, program)
    if bindings:
        expected = {}
        for binding in bindings:
            for event in binding["candidates"]:
                if event["resolved_transcript_ordinal"] != binding["resolved_transcript_ordinal"]:
                    continue
                for kind in ("acceptor", "donor"):
                    if desired_site_kind != "both" and kind != desired_site_kind:
                        continue
                    key = (event["chrom"], event["strand"], kind, event[kind + "_1based"])
                    expected.setdefault(key, []).append(binding)
        result = []
        for entry in splice_plan:
            key = (entry.get("chrom"), row_geometry._strand_char(entry.get("strand"), default="+"),
                   entry.get("site"), entry.get("position"))
            if key in expected:
                matched = expected[key]
                result.append({**entry, "requested_exon_label": matched[0]["requested_exon_label"],
                    "resolved_exon_ordinals": {b["catalog_label"]: b["resolved_transcript_ordinal"] for b in matched}})
        return result
    if not has_reference and len(isoforms) == 1:
        reference_labels = set(isoforms)
    resolved_exons = {
        label: splice_planning._resolve_authoritative_transcript_exon_ordinal(isoforms[label], desired_exon, structured_goal)
        for label in reference_labels
    } if isinstance(desired_exon, int) else {}

    site_matches: List[Dict[str, Any]] = []
    exon_matches: List[Dict[str, Any]] = []
    direct_route_matches: List[Dict[str, Any]] = []
    for entry in splice_plan:
        if not isinstance(entry, dict):
            continue
        site_kind = str(entry.get("site") or "").strip().lower()
        if desired_site_kind != "both" and site_kind != desired_site_kind:
            continue
        entry_copy = dict(entry)
        site_matches.append(entry_copy)
        delta_direction = str(entry.get("delta_direction") or "").strip().lower()
        is_direct_route = (
            desired_site_kind in {"acceptor", "donor"}
            and delta_direction in {"increase", "decrease"}
            and not bool(entry.get("covers_all_isoforms"))
        )
        if is_direct_route:
            direct_route_matches.append(entry_copy)
        if isinstance(desired_exon, int):
            exon_indices = entry.get("exon_indices") if isinstance(entry.get("exon_indices"), dict) else {}
            if resolved_exons:
                if not any(exon_indices.get(label) == ordinal for label, ordinal in resolved_exons.items()):
                    continue
                entry_copy["requested_exon_label"] = desired_exon
                entry_copy["resolved_exon_ordinals"] = dict(resolved_exons)
                exon_matches.append(entry_copy)
                continue
            exon_values = [value for value in exon_indices.values() if isinstance(value, int)]
            entry_exon = entry.get("exon_index")
            if isinstance(entry_exon, int):
                exon_values.append(entry_exon)
            if desired_exon not in exon_values:
                continue
        exon_matches.append(entry_copy)
    if direct_route_matches:
        direct_exon_matches = [entry for entry in direct_route_matches if entry in exon_matches]
        if direct_exon_matches:
            return direct_exon_matches
        if desired_site_kind in {"acceptor", "donor"} and not resolved_exons:
            return direct_route_matches
    if isinstance(desired_exon, int):
        return exon_matches
    return site_matches


def _build_steric_program_site_window_rows(
    structured_goal: Dict[str, Any],
    program: Dict[str, Any],
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    plan_entries = _collect_program_splice_plan_entries(structured_goal, program)
    if not plan_entries:
        return [], {}

    label = str(program.get("label") or program.get("objective") or program.get("program_id") or "steric_program").strip()
    site_context = _normalize_design_program_site_context(program.get("site_context"))
    if not site_context:
        site_context = "site_window"

    site_kind = _normalize_design_program_site_kind(program.get("site_kind"))
    if not site_kind:
        site_kind = "both"

    up_bp, down_bp = _design_program_window_flanks(program, structured_goal)

    def _window_for_entry(entry: Dict[str, Any]) -> Optional[Tuple[int, int]]:
        from aso_agents.splice_site_geometry import splice_site_window
        return splice_site_window(
            entry.get("position"), row_geometry._strand_char(entry.get("strand"), default="+"),
            str(entry.get("site") or "").strip().lower(), site_context, up_bp, down_bp,
        )

    rows: List[List[Any]] = []
    seen: Set[Tuple[str, int, int, str]] = set()
    site_labels: Set[str] = set()
    for entry in plan_entries:
        site_kind_entry = str(entry.get("site") or "").strip().lower()
        if site_kind != "both" and site_kind_entry != site_kind:
            continue
        chrom_raw = entry.get("chrom")
        chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
        chrom = chrom_norm or chrom_short or chrom_raw
        span = _window_for_entry(entry)
        if not chrom or span is None:
            continue
        span_start, span_end = span
        strand = row_geometry._strand_char(entry.get("strand"), default="+")
        key = (str(chrom), span_start, span_end, site_kind_entry)
        if key in seen:
            continue
        seen.add(key)
        site_labels.add(site_kind_entry or "site")
        rows.append([str(chrom), span_start - 1, span_end, label, 0, strand])

    meta: Dict[str, Any] = {
        "sources": ["splice_site_window"],
        "site_context": site_context,
        "site_kind": site_kind,
    }
    if site_labels:
        meta["matched_sites"] = sorted(site_labels)
    if any(entry.get("resolved_exon_ordinals") for entry in plan_entries):
        meta["resolved_site_targets"] = [
            {key: deepcopy(entry[key]) for key in (
                "chrom", "position", "site", "strand", "requested_exon_label", "resolved_exon_ordinals",
            ) if key in entry}
            for entry in plan_entries
        ]
    if rows:
        return rows, meta
    return [], {}


def _build_steric_program_region_rows(
    structured_goal: Dict[str, Any],
    program: Dict[str, Any],
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    meta: Dict[str, Any] = {
        "program_id": str(program.get("program_id") or "").strip() or None,
        "label": str(program.get("label") or program.get("objective") or "steric_program").strip(),
        "sources": [],
    }
    if not isinstance(structured_goal, dict) or not isinstance(program, dict):
        return [], meta

    isoform_transcripts = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    if not isinstance(isoform_transcripts, dict):
        isoform_transcripts = {}
    target_rows, target_meta = _build_program_target_region_rows(
        structured_goal, isoform_transcripts, program, output_level='genomic')
    if target_rows or target_meta.get('error'):
        return target_rows, {**meta, **target_meta}

    program_goal = _design_program_goal_copy(structured_goal, program)
    if isinstance(program_goal.get("explicit_splice_targets"), list) and program_goal.get("explicit_splice_targets"):
        explicit_rows = row_geometry._make_steric_bed_rows(program_goal)
        if explicit_rows:
            meta["sources"] = ["explicit_splice_targets"]
            return program_rules._relabel_region_rows(explicit_rows, meta["label"]), meta

    program_constraints = row_geometry._program_region_constraints(program)
    if (
        program_constraints
        and overlap_rules._constraints_can_seed_without_base(program_constraints)
        and not program.get("target_region")
        and not program.get("region_rows")
    ):
        meta["sources"] = ["direct_region_constraints"]
        meta["direct_region_constraints_seed"] = True
        return [], meta

    splice_rows, splice_meta = _build_steric_program_site_window_rows(structured_goal, program)
    if splice_rows:
        meta.update(splice_meta)
        return program_rules._relabel_region_rows(splice_rows, meta["label"]), meta

    return [], meta


def _build_gapmer_program_region_rows(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
    program: Dict[str, Any],
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    from . import features as feature_rules
    meta: Dict[str, Any] = {
        "program_id": str(program.get("program_id") or "").strip() or None,
        "label": str(program.get("label") or program.get("objective") or "gapmer_program").strip(),
        "sources": [],
    }
    if not isinstance(structured_goal, dict) or not isinstance(program, dict) or not isoform_transcripts:
        return [], meta

    label = str(program.get("label") or program.get("objective") or program.get("program_id") or "gapmer_program").strip()
    iso_label = _select_design_program_isoform_label(isoform_transcripts, program, iso_label_primary, structured_goal)
    if iso_label:
        meta["isoform_label"] = iso_label

    from aso_agents.gapmer_selectivity import explicit_junction_region, exon_label_is_outcome_context
    junction = explicit_junction_region(structured_goal, program, isoform_transcripts, iso_label)
    if junction is not None:
        meta.update({key: value for key, value in junction.items() if key != "rows"})
        return junction.get("rows") or [], meta

    text = program_rules._design_program_text(program)
    exon_focus: Optional[int] = None
    for source in (
        program.get("exon_label"),
        program.get("target_exon"),
        program.get("exon_labels"),
        structured_goal.get("exon_label"),
        structured_goal.get("target_exon"),
        structured_goal.get("exon_labels"),
    ):
        values = source if isinstance(source, list) else [source]
        for value in values:
            exon_focus = constraint_rules._coerce_standard_exon_constraint_label(value)
            if exon_focus is not None:
                break
        if exon_focus is not None:
            break
    outcome_context = exon_label_is_outcome_context(structured_goal, program, isoform_transcripts, iso_label)
    if exon_focus is not None and outcome_context:
        meta['exon_scope'] = {'requested_exon_label': exon_focus, 'role': 'isoform_outcome_context',
            'interpretation': 'The outcome exon label does not restrict physical binding. '
                'Explicit junctions, features and region constraints retain their own scope.'}
    if (exon_focus is not None and not outcome_context and "junction" not in text
            and iso_label and iso_label in isoform_transcripts):
        _genomic_rows, cdna_rows, exon_summary = feature_rules._build_exon_constraint_rows(
            constraint={"exon_label": exon_focus, "label": label},
            iso_label=iso_label,
            transcript_entry=isoform_transcripts.get(iso_label) or {},
        )
        if cdna_rows:
            meta["sources"] = ["program_exon"]
            meta["match_mode"] = "exon_overlap"
            meta["tile_overlap_requirement"] = "full_containment"
            meta["exon_label"] = exon_focus
            meta["exon_materialization"] = exon_summary
            return program_rules._relabel_region_rows(cdna_rows, label), meta

    target_region_rows, target_region_meta = _build_program_target_region_rows(
        structured_goal,
        isoform_transcripts,
        program,
        output_level="cdna",
        iso_label_primary=iso_label_primary,
    )
    if target_region_rows:
        meta.update(target_region_meta)
        return program_rules._relabel_region_rows(target_region_rows, label), meta

    if "junction" in text and not outcome_context:
        if not iso_label or iso_label not in isoform_transcripts:
            return [], meta
        entry = isoform_transcripts.get(iso_label) or {}
        exons_tx = _ensure_cdna_positions(entry.get("exons_tx") or [])
        exon_map: Dict[int, Dict[str, Any]] = {}
        for exon in exons_tx:
            if not isinstance(exon, dict):
                continue
            idx_raw = exon.get("index")
            try:
                idx_val = int(idx_raw)
            except Exception:
                continue
            exon_map[idx_val] = exon
        exon_focus = program.get("exon_label")
        if not isinstance(exon_focus, int) and isinstance(structured_goal.get("exon_label"), int):
            exon_focus = int(structured_goal.get("exon_label"))
        boundaries: List[int] = []
        if isinstance(exon_focus, int):
            if any(token in text for token in ("skipped", "exon-skipped", "delta", "δ", "excluded")):
                left_exon = exon_map.get(exon_focus - 1)
                right_exon = exon_map.get(exon_focus + 1)
                if isinstance(left_exon, dict) and isinstance(right_exon, dict):
                    boundary = left_exon.get("cdna_end")
                    if isinstance(boundary, int):
                        boundaries.append(boundary)
            if not boundaries:
                for left_idx, right_idx in ((exon_focus - 1, exon_focus), (exon_focus, exon_focus + 1)):
                    left_exon = exon_map.get(left_idx)
                    right_exon = exon_map.get(right_idx)
                    if not isinstance(left_exon, dict) or not isinstance(right_exon, dict):
                        continue
                    boundary = left_exon.get("cdna_end")
                    if isinstance(boundary, int):
                        boundaries.append(boundary)
        if boundaries:
            chrom = entry.get("transcript_id") or entry.get("id") or iso_label
            strand = "+" if str(entry.get("strand") or "").strip() not in {"-", "-1"} else "-"
            rows: List[List[Any]] = []
            seen: Set[Tuple[str, int, int]] = set()
            for boundary in boundaries:
                start0 = max(0, int(boundary) - 1)
                end_bp = int(boundary) + 1
                key = (str(chrom), start0, end_bp)
                if key in seen:
                    continue
                seen.add(key)
                rows.append([str(chrom), start0, end_bp, label, 0, strand])
            if rows:
                meta["sources"] = ["junction_overlap"]
                meta["match_mode"] = "boundary_overlap"
                return rows, meta

    cdna_span = _design_program_cdna_span(isoform_transcripts, iso_label)
    if cdna_span is not None:
        chrom, cdna_end, strand = cdna_span
        full_transcript_rows = [[str(chrom), 0, int(cdna_end), label, 0, strand]]
        meta["sources"] = ["full_transcript"]
        meta["match_mode"] = "full_transcript"
        return full_transcript_rows, meta

    return [], meta


def _ensure_cdna_positions(exons_tx: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not exons_tx:
        return []
    try:
        sorted_exons = sorted(exons_tx, key=lambda ex: int(ex.get("index") or 0))
    except Exception:
        sorted_exons = list(exons_tx)
    cdna_cursor = 1
    out: List[Dict[str, Any]] = []
    for exon in sorted_exons:
        if not isinstance(exon, dict):
            continue
        ex_copy = dict(exon)
        try:
            cdna_start = int(ex_copy.get("cdna_start")) if ex_copy.get("cdna_start") is not None else None
        except Exception:
            cdna_start = None
        try:
            cdna_end = int(ex_copy.get("cdna_end")) if ex_copy.get("cdna_end") is not None else None
        except Exception:
            cdna_end = None
        if cdna_start is None or cdna_end is None or cdna_start <= 0 or cdna_end < cdna_start:
            length = None
            try:
                start = int(ex_copy.get("start"))
                end = int(ex_copy.get("end"))
                length = abs(end - start) + 1
            except Exception:
                length = None
            if length is None:
                try:
                    length = int(ex_copy.get("length"))
                except Exception:
                    length = None
            if length is None or length <= 0:
                length = 0
            cdna_start = cdna_cursor
            cdna_end = cdna_start + length - 1 if length else cdna_start - 1
        ex_copy["cdna_start"] = cdna_start
        ex_copy["cdna_end"] = cdna_end
        if cdna_end and cdna_end >= cdna_cursor:
            cdna_cursor = cdna_end + 1
        out.append(ex_copy)
    return out


def _resolve_homopolymer_per_base_limits(structured_goal: Optional[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    if not isinstance(structured_goal, dict):
        return None
    if constraint_rules._allows_homopolymer_runs(structured_goal):
        return None

    # Priority: normalized parameter constraints, then raw constraints, then top-level hints.
    for key in ("parameter_constraints", "constraints"):
        block = structured_goal.get(key)
        if isinstance(block, dict):
            limits = get_homopolymer_per_base_limits(
                block,
                fallback_default=DEFAULT_HOMOPOLYMER_LIMIT,
            )
            if limits:
                return limits

    top_limits = get_homopolymer_per_base_limits(
        {
            "homopolymer_max_run": structured_goal.get("homopolymer_max_run"),
            "homopolymers": structured_goal.get("homopolymers"),
        },
        fallback_default=DEFAULT_HOMOPOLYMER_LIMIT,
    )
    return top_limits or None


def _build_mature_motif_projected_rows(
    structured_goal: Dict[str, Any],
) -> Tuple[List[List[Any]], List[List[Any]], Optional[Dict[str, Any]]]:
    request = motif_rules._extract_motif_tiling_request(structured_goal)
    if not request or overlap_rules._normalize_motif_target_level(request.get("target_level")) != "mature_mrna":
        return [], [], None
    motifs_input = request.get("motifs_input") or request.get("motifs") or []
    motif_input_alphabet = request.get("motif_input_alphabet")

    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if not isinstance(isoform_transcripts, dict):
        isoform_transcripts = {}
    selected_iso = None
    if isoform_transcripts:
        _tx_id, selected_iso = reference_choice._select_primary_transcript(
            {"isoform_transcripts": isoform_transcripts, "transcript_lock": structured_goal.get("transcript_lock")},
        )
        if not selected_iso or selected_iso not in isoform_transcripts:
            selected_iso = next(iter(isoform_transcripts.keys()), None)

    if not isoform_transcripts:
        gene = structured_goal.get("gene_symbol")
        species = normalize_species(structured_goal.get("species"))
        gene_id = structured_goal.get("gene_id")
        if not gene:
            return [], [], {
                "motifs": request.get("motifs") or [],
                "motifs_input": motifs_input,
                "motif_input_alphabet": motif_input_alphabet,
                "operator": request.get("operator") or "intersect",
                "strand_mode": request.get("strand_mode") or "transcribed",
                "max_hits": request.get("max_hits"),
                "target_level": "mature_mrna",
                "hit_count": 0,
                "source_regions": 0,
                "error": "motif_gene_symbol_missing",
            }

        transcript_id: Optional[str] = None
        transcript_lock = structured_goal.get("transcript_lock") if isinstance(structured_goal.get("transcript_lock"), dict) else None
        if isinstance(transcript_lock, dict):
            lock_value = transcript_lock.get("value")
            if lock_value:
                lock_text = str(lock_value).strip()
                match = re.search(r"(ENST\d+(?:\.\d+)?)", lock_text, re.IGNORECASE)
                transcript_id = match.group(1) if match else reference_choice._normalize_transcript_id(lock_text)
        if not transcript_id:
            try:
                transcript_id = reference_sequences._pick_canonical_transcript_id(gene_symbol=gene, species=species, gene_id=gene_id)
            except Exception:
                transcript_id = None
        if not transcript_id:
            return [], [], {
                "motifs": request.get("motifs") or [],
                "motifs_input": motifs_input,
                "motif_input_alphabet": motif_input_alphabet,
                "operator": request.get("operator") or "intersect",
                "strand_mode": request.get("strand_mode") or "transcribed",
                "max_hits": request.get("max_hits"),
                "target_level": "mature_mrna",
                "hit_count": 0,
                "source_regions": 0,
                "error": "motif_transcript_unresolved",
            }
        try:
            structure = reference_choice._fetch_transcript_structure(transcript_id)
        except Exception as exc:
            return [], [], {
                "motifs": request.get("motifs") or [],
                "motifs_input": motifs_input,
                "motif_input_alphabet": motif_input_alphabet,
                "operator": request.get("operator") or "intersect",
                "strand_mode": request.get("strand_mode") or "transcribed",
                "max_hits": request.get("max_hits"),
                "target_level": "mature_mrna",
                "hit_count": 0,
                "source_regions": 0,
                "error": f"motif_transcript_fetch_failed:{exc}",
            }

        strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
        isoform_transcripts = {
            transcript_id: {
                "transcript_id": transcript_id,
                "metadata": {
                    "id": transcript_id,
                    "seq_region_name": structure.get("seq_region_name"),
                    "strand": structure.get("strand"),
                    "is_canonical": True,
                },
                "sites": reference_choice._extract_splice_sites(structure),
                "exons_tx": structure.get("exons_tx") or [],
                "chrom": structure.get("seq_region_name"),
                "strand": strand_char,
            }
        }
        selected_iso = transcript_id

    if not selected_iso or selected_iso not in isoform_transcripts:
        selected_iso = next(iter(isoform_transcripts.keys()), None)
    if not selected_iso or selected_iso not in isoform_transcripts:
        return [], [], None

    cdna_rows, summary = motif_rules._build_motif_cdna_rows(structured_goal, isoform_transcripts, selected_iso)
    if not isinstance(summary, dict):
        summary = {}
    genomic_rows = tile_files._map_cdna_bed_rows_to_genomic(cdna_rows, isoform_transcripts[selected_iso], selected_iso)
    summary["projected_genomic_segments"] = len(genomic_rows)
    if cdna_rows and not genomic_rows:
        summary["projection_warning"] = "motif_cdna_hits_could_not_be_projected_to_genome"
    if "isoform_label" not in summary:
        summary["isoform_label"] = selected_iso
    return genomic_rows, cdna_rows, summary


def _goal_requests_explicit_site_localization(structured_goal: Dict[str, Any]) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    top_level_policy = program_rules._normalize_steric_targeting_policy(structured_goal.get("steric_targeting_policy"))
    top_level_intent = str(structured_goal.get("intent") or "").strip().lower()
    if top_level_policy == "explicit_user_region" and top_level_intent == "binding":
        if overlap_rules._raw_motif_tiling_request(structured_goal) or structured_goal.get("mirna_binding") or structured_goal.get("region_constraints"):
            return True
    for program in program_rules._iter_design_programs(structured_goal):
        if not isinstance(program, dict):
            continue
        program_policy = program_rules._normalize_steric_targeting_policy(
            program.get("targeting_policy") or program.get("steric_targeting_policy")
        )
        program_intent = str(program.get("intent") or "").strip().lower()
        if program_policy != "explicit_user_region" or program_intent != "binding":
            continue
        if program.get("region_constraints") or program.get("mirna_binding") or overlap_rules._raw_motif_tiling_request(structured_goal):
            return True
    return False


def _site_constraint_coordinate_clarification_payload(structured_goal: Dict[str, Any]) -> Optional[Dict[str, str]]:
    if not isinstance(structured_goal, dict):
        return None
    if overlap_rules._site_constraint_coordinates_required(structured_goal):
        label = str(
            structured_goal.get("goal_label")
            or structured_goal.get("objective")
            or structured_goal.get("gene_symbol")
            or "requested site"
        ).strip()
        return {
            "question": program_rules.SITE_COORDINATES_REQUIRED_QUESTION,
            "reason": "The requested site could not be represented as a supported motif or concrete region constraint.",
            "context": f"{label}: the site description is not localizable from the current structured request.",
        }

    if not _goal_requests_explicit_site_localization(structured_goal):
        return None
    materialized = structured_goal.get("materialized_region_constraints")
    if not isinstance(materialized, dict):
        return None

    entries: List[Dict[str, Any]] = []
    global_entries = materialized.get("global")
    if isinstance(global_entries, list):
        entries.extend(entry for entry in global_entries if isinstance(entry, dict))
    by_program = materialized.get("by_program")
    if isinstance(by_program, dict):
        for value in by_program.values():
            if isinstance(value, list):
                entries.extend(entry for entry in value if isinstance(entry, dict))

    issues: List[str] = []
    for entry in entries:
        source_type = str(entry.get("source_type") or "").strip()
        if source_type not in {"motif_tiling", "mirna_binding"}:
            continue
        summary = entry.get("materialization_summary") if isinstance(entry.get("materialization_summary"), dict) else {}
        cdna_summary = summary.get("cdna_summary") if isinstance(summary.get("cdna_summary"), dict) else {}
        genomic_summary = (
            summary.get("genomic_projection_summary")
            if isinstance(summary.get("genomic_projection_summary"), dict)
            else {}
        )
        row_count = int(entry.get("row_count") or 0)
        issue = (
            str(summary.get("error") or "").strip()
            or str(cdna_summary.get("error") or "").strip()
            or str(genomic_summary.get("error") or "").strip()
        )
        if row_count <= 0 or issue:
            issues.append(issue or f"no {source_type} rows were materialized")

    if not issues:
        return None

    label = str(
        structured_goal.get("goal_label")
        or structured_goal.get("objective")
        or structured_goal.get("gene_symbol")
        or "requested site"
    ).strip()
    issue_summary = "; ".join(issue for issue in issues[:3] if issue)
    if not issue_summary:
        issue_summary = "no localizable site rows were produced"
    return {
        "question": program_rules.SITE_COORDINATES_REQUIRED_QUESTION,
        "reason": "The requested site could not be localized from the current motif/annotation data.",
        "context": f"{label}: {issue_summary}.",
    }


def _collect_gapmer_region_rows(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    meta: Dict[str, Any] = {"sources": [], "genomic_rows": 0, "cdna_rows": 0}
    if not isinstance(structured_goal, dict) or not isoform_transcripts:
        return [], meta

    iso_label = iso_label_primary
    if not iso_label or iso_label not in isoform_transcripts:
        iso_label = next(iter(isoform_transcripts.keys()), None)
    if not iso_label or iso_label not in isoform_transcripts:
        return [], meta

    genomic_rows: List[List[Any]] = []
    sources: Set[str] = set()

    explicit_targets = site_mapping._normalize_explicit_splice_targets(structured_goal, isoform_transcripts)
    if explicit_targets:
        for idx, target in enumerate(explicit_targets, start=1):
            chrom = target.get("chrom")
            start, end = site_mapping._explicit_target_effective_span(target)
            strand = target.get("strand") or "+"
            if chrom is None or start is None or end is None:
                continue
            span_start = int(start)
            span_end = int(end)
            if span_end <= span_start:
                span_end = span_start + 1
            label = target.get("label") or f"explicit_{idx}"
            genomic_rows.append([str(chrom), max(0, span_start - 1), span_end, str(label), 0, strand])
        if explicit_targets:
            sources.add("explicit_coordinates")

    patient_variant = structured_goal.get("patient_variant")
    if isinstance(patient_variant, dict):
        chrom = patient_variant.get("chr") or patient_variant.get("chrom") or patient_variant.get("chromosome")
        pos = _coerce_positive_int(patient_variant.get("pos"))
        if chrom and pos:
            label = patient_variant.get("rsid") or patient_variant.get("notation") or "patient_variant"
            genomic_rows.append([str(chrom), max(0, pos - 1), int(pos), str(label), 0, "+"])
            sources.add("patient_variant")

    meta["sources"] = sorted(sources)
    meta["genomic_rows"] = len(genomic_rows)
    if not genomic_rows:
        return [], meta

    mapped_cdna_rows = tile_files._map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label], iso_label)
    combined_cdna_rows = constraint_rules._dedupe_region_rows(mapped_cdna_rows)
    meta["cdna_rows"] = len(combined_cdna_rows)
    return combined_cdna_rows, meta


def _annotate_gapmer_uniqueness(
    tiles_json_path: str,
    isoform_kmers_by_len: Dict[int, Dict[str, Set[str]]],
    target_isoform_label: Optional[str],
    total_isoforms: int,
    *,
    beneficial_isoform_labels: Optional[List[str]] = None,
    pathogenic_isoform_labels: Optional[List[str]] = None,
    output_name: str = "gapmer_scored_uniqueness.json",
    transcript_catalog: Optional[Dict[str, Dict[str, Any]]] = None,
    resolved_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Add isoform uniqueness annotations to a tiles JSON, return new path."""
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception:
        return None

    rows = tiles.get("rows") or []
    if not isinstance(rows, list):
        return None

    schema = tiles.get("schema") or {}
    has_index = any(isoform_kmers_by_len.get(k) for k in isoform_kmers_by_len)
    columns = schema.get("columns") or {}
    beneficial_set = {str(label).strip() for label in (beneficial_isoform_labels or []) if str(label).strip()}
    pathogenic_set = {str(label).strip() for label in (pathogenic_isoform_labels or []) if str(label).strip()}
    target_set = {str(target_isoform_label).strip()} if str(target_isoform_label or "").strip() else set()
    role_resolution = None
    group_resolution = None
    from aso_agents.gapmer_target_groups import group_objectives, objective_roles
    if transcript_catalog is not None or (structured_goal and group_objectives(structured_goal)):
        transcript_catalog = transcript_catalog or {}
        from aso_agents.gapmer_selectivity import resolve_uniqueness_roles
        requested_targets = target_isoform_label
        if structured_goal and any('target' in objective_roles(obj) for _, obj in group_objectives(structured_goal)):
            # Legacy/direct callers may still pass the numbering reference.
            # Only independently declared single-RNA outcomes supplement a group.
            requested_targets = strategy_rules._resolve_gapmer_uniqueness_context(structured_goal, None)['pathogenic_labels']
        role_resolution = resolve_uniqueness_roles(
            requested_targets, beneficial_isoform_labels, pathogenic_isoform_labels,
            transcript_catalog, resolved_transcripts or {},
        )
        if structured_goal is not None:
            from aso_agents.gapmer_target_groups import resolve_groups, apply_group_roles
            group_resolution = resolve_groups(structured_goal, transcript_catalog, resolved_transcripts or {})
            role_resolution = apply_group_roles(role_resolution, group_resolution)
        target_set = set(role_resolution['target']['catalog_labels'])
        beneficial_set = set(role_resolution['beneficial']['catalog_labels'])
        pathogenic_set = set(role_resolution['pathogenic']['catalog_labels'])
    roles_resolved = role_resolution is None or role_resolution['status'] == 'resolved'
    from aso_agents.gapmer_target_groups import group_summary
    group_definitions = group_summary(group_resolution)
    target_groups = [g for g in (group_resolution or {}).get('groups', []) if 'target' in g['roles']]
    unknown_members = set().union(*(set(g['unknown']) for g in (group_resolution or {}).get('groups', [])))
    unknown_members -= target_set | beneficial_set | pathogenic_set
    unknown_beneficial = set().union(*(set(g['unknown']) for g in (group_resolution or {}).get('groups', []) if 'beneficial' in g['roles']))
    unknown_beneficial -= beneficial_set
    catalog_labels = set(transcript_catalog or {})
    row_role_resolution = role_resolution
    if group_resolution:
        tiles['isoform_group_resolution'] = group_resolution
        tiles['isoform_role_resolution'] = role_resolution
        row_role_resolution = deepcopy(role_resolution)
        for role in ('target', 'beneficial', 'pathogenic'):
            record = row_role_resolution[role]
            if record.get('group_requests'):
                record['catalog_label_count'] = len(record.pop('catalog_labels'))
        if group_resolution['status'] != 'resolved' or not roles_resolved:
            from aso_agents.runtime_warnings import emit_warning
            reasons = '; '.join(dict.fromkeys(g['reason'] for g in group_resolution['groups'] if g.get('reason')))
            if role_resolution.get('conflicting_target_and_beneficial_labels'):
                reasons = 'The requested target and protected groups overlap.'
            emit_warning(
                'Transcript-group ranking: ' + (reasons or 'Some catalog transcripts have unresolved group membership.')
                + (' Selectivity is unavailable; the analysis order uses the remaining sequence and risk evidence.'
                   if not roles_resolved else ' Selectivity is a conservative lower bound; unknown memberships remain explicit.'),
                category='Isoform ranking',
            )

    def role_resolved(role):
        return has_index and (role_resolution is None or role_resolution[role]['status'] == 'resolved')

    updated_rows: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        seq = str(
            row.get("sequence")
            or row.get("Sequence")
            or row.get("seq")
            or row.get("Seq")
            or ""
        ).upper()
        if not seq:
            updated_rows.append(row)
            continue
        k = len(seq)
        k_index = isoform_kmers_by_len.get(k) or {}
        has_index = bool(k_index)
        uniq_labels = set()
        uniq_labels.update(k_index.get(seq, set()))
        uniq_count = len(uniq_labels)
        target_hits = sorted(label for label in uniq_labels if label in target_set)
        beneficial_hits = sorted(label for label in uniq_labels if label in beneficial_set)
        pathogenic_hits = sorted(label for label in uniq_labels if label in pathogenic_set)
        other_hits = sorted(
            label for label in uniq_labels
            if label not in target_set and label not in beneficial_set and label not in pathogenic_set
            and label not in unknown_members
        )
        unclassified_hits = sorted((uniq_labels & unknown_members) | (
            uniq_labels - catalog_labels if group_resolution else set()))
        if not has_index:
            score = None
            uniqueness_class = None
        elif not roles_resolved:
            score = None
            uniqueness_class = "unresolved_role_identity"
        elif target_set:
            if target_hits:
                if beneficial_set:
                    weighted_total = len(target_hits) + len(other_hits) + len(unclassified_hits) + (4 * len(beneficial_hits))
                    if group_resolution:
                        # A member of an unresolved beneficial group might be
                        # protected. Use the same conservative penalty until known.
                        weighted_total += 3 * len(uniq_labels & unknown_beneficial)
                    score = (float(len(target_hits)) / float(weighted_total)) if weighted_total > 0 else None
                    uniqueness_class = "target_only" if not beneficial_hits and not other_hits and not unclassified_hits and not (uniq_labels & unknown_beneficial) else (
                        "target_without_beneficial" if not beneficial_hits else "target_shared_with_beneficial"
                    )
                else:
                    score = (float(len(target_hits)) / float(uniq_count)) if uniq_count else None
                    uniqueness_class = "target_only" if uniq_count == len(target_hits) else "target_without_beneficial"
            else:
                score = 0.0 if has_index else None
                uniqueness_class = "non_target"
        else:
            # Gene-wide: conservation fraction across isoforms
            denom = total_isoforms if total_isoforms > 0 else None
            score = (float(uniq_count) / float(denom)) if denom else (None if has_index else None)
            uniqueness_class = "gene_wide"
        row["isoform_uniqueness_labels"] = sorted(list(uniq_labels)) if has_index else None
        row["isoform_uniqueness_count"] = uniq_count if has_index else None
        row["isoform_hit_count"] = uniq_count if has_index else None
        row["isoform_uniqueness_score"] = score
        row["isoform_catalog_size"] = total_isoforms
        row["isoform_coverage_fraction"] = float(uniq_count) / total_isoforms if has_index and total_isoforms else None
        from aso_agents.reporting_contracts import ISOFORM_SCORE_DEFINITION
        row["isoform_score_definition"] = ISOFORM_SCORE_DEFINITION
        row["target_isoform_match_count"] = len(target_hits) if role_resolved('target') else None
        row["target_isoform_matches"] = target_hits if role_resolved('target') else None
        row["beneficial_isoform_match_count"] = len(beneficial_hits) if role_resolved('beneficial') else None
        row["beneficial_isoform_matches"] = beneficial_hits if role_resolved('beneficial') else None
        row["pathogenic_isoform_match_count"] = len(pathogenic_hits) if role_resolved('pathogenic') else None
        row["pathogenic_isoform_matches"] = pathogenic_hits if role_resolved('pathogenic') else None
        row["other_isoform_match_count"] = len(other_hits) if has_index and roles_resolved else None
        row["other_isoform_matches"] = other_hits if has_index and roles_resolved else None
        row["isoform_uniqueness_class"] = uniqueness_class if has_index else None
        if role_resolution is not None:
            row["isoform_role_resolution"] = row_role_resolution
        if group_resolution:
            row['isoform_group_definitions'] = group_definitions
            row['target_isoform_catalog_size'] = len(target_set) if role_resolved('target') else None
            row['target_group_coverage_fraction'] = (
                len(target_hits) / len(target_set) if target_groups and roles_resolved and role_resolved('target') and target_set else None)
            row['unclassified_isoform_matches'] = unclassified_hits if has_index else None
            row['unclassified_isoform_match_count'] = len(unclassified_hits) if has_index else None
            row['isoform_ranking_status'] = ('sequence_matches_unavailable' if not has_index
                else 'group_selectivity_lower_bound' if roles_resolved and group_resolution['status'] == 'partial'
                else 'group_selectivity' if roles_resolved else 'unresolved_group_sequence_and_risk_only')
        updated_rows.append(row)

    updated_rows.sort(key=strategy_rules._gapmer_uniqueness_sort_key)
    columns["isoform_uniqueness_labels"] = "string"
    columns["isoform_uniqueness_count"] = "number"
    columns["isoform_hit_count"] = "number"
    columns["isoform_uniqueness_score"] = "number"
    columns["target_isoform_match_count"] = "number"
    columns["target_isoform_matches"] = "string"
    columns["beneficial_isoform_match_count"] = "number"
    columns["beneficial_isoform_matches"] = "string"
    columns["pathogenic_isoform_match_count"] = "number"
    columns["pathogenic_isoform_matches"] = "string"
    columns["other_isoform_match_count"] = "number"
    columns["other_isoform_matches"] = "string"
    columns["isoform_uniqueness_class"] = "string"
    if role_resolution is not None:
        columns["isoform_role_resolution"] = "object"
    if group_resolution:
        columns.update(isoform_group_definitions='object', target_isoform_catalog_size='number',
                       target_group_coverage_fraction='number', unclassified_isoform_matches='object',
                       unclassified_isoform_match_count='number', isoform_ranking_status='string')
    tiles["rows"] = updated_rows
    tiles.setdefault("schema", {})["columns"] = columns

    new_path = str(scored_table_output_path(tiles_json_path, output_name))
    try:
        Path(new_path).parent.mkdir(parents=True, exist_ok=True)
        write_tile_table(new_path, tiles)
    except Exception:
        return None
    return new_path


def _export_gapmer_uniqueness_csv(
    tiles_json_path: str,
    output_csv_path: str,
) -> Optional[str]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception:
        return None
    rows = tiles.get("rows") or []
    if not isinstance(rows, list) or not rows:
        return None

    sorted_rows = sorted([r for r in rows if isinstance(r, dict)], key=strategy_rules._gapmer_uniqueness_sort_key)

    def _decorate_row(row: Dict[str, Any]) -> Dict[str, Any]:
        decorated = dict(row)
        if "chr" not in decorated:
            chrom = row.get("Chrom") if row.get("Chrom") is not None else row.get("chrom")
            if chrom is not None:
                decorated["chr"] = chrom
        if "start" not in decorated:
            start = row.get("Start") if row.get("Start") is not None else row.get("start")
            if start is not None:
                decorated["start"] = start
        if "end" not in decorated:
            end = row.get("End") if row.get("End") is not None else row.get("end")
            if end is not None:
                decorated["end"] = end
        return decorated

    decorated_rows = [_decorate_row(r) for r in sorted_rows]
    fieldnames_set = {k for r in decorated_rows for k in r.keys()}
    leading = ["chr", "start", "end"]
    remaining = sorted([k for k in fieldnames_set if k not in leading])
    fieldnames = [k for k in leading if k in fieldnames_set] + remaining
    try:
        output_dir = os.path.dirname(output_csv_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_csv_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in decorated_rows:
                writer.writerow(row)
    except Exception:
        return None
    return output_csv_path


def _build_gapmer_bed_rows(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    target_isoform_label: Optional[str],
    gene_wide_exons: Optional[Dict[str, Any]] = None,
    frequency_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[List[Any]]:
    """Construct cDNA BED-like rows for gapmer targets."""

    def _strand_value(raw: Any, default: int = 1) -> int:
        """Normalize strand values that may be ints or '+'/'-' strings."""
        if raw is None:
            return default
        try:
            return int(raw)
        except Exception:
            pass
        text = str(raw).strip()
        if text == "-":
            return -1
        if text == "+":
            return 1
        return default

    def _strand_char(raw: Any, default: int = 1) -> str:
        return "+" if _strand_value(raw, default=default) == 1 else "-"

    if target_isoform_label and target_isoform_label in isoform_transcripts:
        target_entry = isoform_transcripts[target_isoform_label]
        exons_tx = target_entry.get("exons_tx") or []
        exons_tx = _ensure_cdna_positions(exons_tx)
        chrom = target_entry.get("transcript_id") or target_entry.get("id") or target_isoform_label
        strand_val = target_entry.get("strand")
        if strand_val is None and isinstance(target_entry.get("metadata"), dict):
            strand_val = target_entry["metadata"].get("strand")
        strand_char = _strand_char(strand_val)
        # Frequency map across isoforms (exon index-based)
        exon_freq: Dict[int, int] = {}
        span_source = frequency_transcripts if isinstance(frequency_transcripts, dict) else isoform_transcripts
        for entry in span_source.values():
            for ex in entry.get("exons_tx") or []:
                try:
                    exon_idx = int(ex.get("index"))
                except Exception:
                    continue
                exon_freq[exon_idx] = exon_freq.get(exon_idx, 0) + 1

        rows: List[List[Any]] = []
        for ex in exons_tx:
            try:
                cdna_start = int(ex.get("cdna_start"))
                cdna_end = int(ex.get("cdna_end"))
            except Exception:
                continue
            start0 = min(cdna_start, cdna_end) - 1
            end = max(cdna_start, cdna_end)
            try:
                exon_idx = int(ex.get("index"))
            except Exception:
                exon_idx = None
            freq = exon_freq.get(exon_idx, 1) if exon_idx is not None else 1
            if exon_idx is not None:
                label = f"gapmer_exon{exon_idx}_freq{freq}"
            else:
                label = f"gapmer_cdna{start0 + 1}-{end}"
            rows.append([str(chrom), start0, end, label, 0, strand_char])

        def _freq(name: Any) -> int:
            try:
                token = str(name).split("freq")[-1]
                return int(token)
            except Exception:
                return 0

        # Sort by ascending frequency (least conserved first)
        rows.sort(key=lambda r: (int(r[1]), int(r[2])))
        rows.sort(key=lambda r: _freq(r[3]))
        return rows

    return []


def _recover_translation_start_identity_anchor(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
) -> None:
    """Reclassify a typed start-codon identity anchor before region resolution.

    A start codon is not a splice acceptor.  Low-reasoning intake can encode
    an upstream mature-RNA window in ``splice_relative_window`` even though
    the only named feature is the translation start.  This repair requires a
    single unambiguous feature and binding-only steric program; it never
    changes an explicit user genomic interval or splice program.
    """
    from aso_agents.translation_start_contract import canonicalize_translation_start_program_windows
    if canonicalize_translation_start_program_windows(structured_goal):
        if isinstance(final_payload, dict):
            for key in ("target_region", "design_programs", "evaluation_targets"):
                if key in structured_goal:
                    final_payload[key] = deepcopy(structured_goal[key])
        return
    if strategy_rules._normalize_target_region(structured_goal.get("target_region")):
        return
    programs = structured_goal.get("design_programs")
    if not isinstance(programs, list) or len(programs) != 1:
        return
    program = programs[0]
    if not isinstance(program, dict) or strategy_rules._normalize_target_region(program.get("target_region")):
        return
    if str(program.get("modality") or "").strip().lower() != "steric":
        return
    if str(program.get("intent") or structured_goal.get("intent") or "").strip().lower() != "binding":
        return
    if _coerce_bool(program.get("run_splice_router")) is True or _coerce_bool(program.get("run_splice_eval")) is True:
        return
    targets = structured_goal.get("evaluation_targets")
    if not isinstance(targets, list) or len(targets) != 1 or not isinstance(targets[0], dict):
        return
    target = targets[0]
    window = target.get("splice_relative_window")
    if not isinstance(window, dict):
        return
    feature = " ".join(
        str(window.get("feature_name") or "").casefold().replace("_", " ").replace("-", " ").split()
    )
    if feature not in {
        "start codon", "start codon aug", "translation start codon",
        "translation initiation codon", "translation start site",
    }:
        return
    transcript = str(program.get("transcript_id") or "").strip()
    target_transcript = str(target.get("transcript_id") or window.get("reference_transcript_id") or "").strip()
    if not transcript or transcript != target_transcript:
        return
    if str(window.get("reference_transcript_id") or transcript).strip() != transcript:
        return
    try:
        upstream = -int(window.get("relative_start_nt"))
        window_end = int(window.get("relative_end_nt"))
        length = int(program.get("length"))
    except (TypeError, ValueError):
        return
    if upstream < 1 or window_end != 0 or length < 1:
        return
    if isinstance(program.get("flanks"), dict) and program["flanks"]:
        return
    if isinstance(structured_goal.get("region_constraints"), list) and structured_goal["region_constraints"]:
        return
    # A full-length site overlapping any of the three AUG bases can end at
    # start + length + 1 in transcript coordinates.  The upstream boundary
    # comes from the supplied window; genomic sequence outside transcribed
    # exons is excluded by the downstream transcript-aware tiling stage.
    program["target_region"] = "translation_start"
    program["flanks"] = {"up": upstream, "down": length + 1}
    structured_goal["target_region"] = "translation_start"
    structured_goal["translation_start_window_repair"] = {
        "source": "typed_identity_anchor",
        "transcript_id": transcript,
        "original_window": deepcopy(window),
        "flanks": deepcopy(program["flanks"]),
    }
    target["translation_start_window_provenance"] = deepcopy(window)
    target.pop("splice_relative_window", None)
    if isinstance(final_payload, dict):
        for key in ("target_region", "design_programs", "evaluation_targets", "translation_start_window_repair"):
            final_payload[key] = deepcopy(structured_goal[key])
