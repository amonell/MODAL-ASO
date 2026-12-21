"""Resolve primary references and prepare transcript-specific evidence."""

import json
import os
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from . import catalog as reference_sequences, services
from aso_agents.goal_values import parse_bool as _coerce_bool
from aso_agents.parameter_constraints import (
    candidate_constraint_sequence, DEFAULT_HOMOPOLYMER_LIMIT, get_binding_count_from_row, get_gc_bounds,
    get_gc_inclusive_flags, get_homopolymer_per_base_limits, get_max_binding_sites,
    sequence_passes_homopolymer_limits,
)
from aso_agents.species_config import normalize_species
from aso_agents.tile_table import write_tile_table
from aso_agents.transcript_chooser_agent import (
    EnsemblServiceError, get_transcript_structure, _source_identifier_matches,
)
from aso_agents.transcript_metadata import resolved_transcript_metadata


def _find_transcript_by_id(
    transcripts: List[Dict[str, Any]],
    candidate_id: str,
) -> Optional[Dict[str, Any]]:
    if not candidate_id:
        return None
    base = candidate_id.split(".", 1)[0]
    for tx in transcripts:
        tid = tx.get("id") or ""
        if not tid:
            continue
        tid_base = tid.split(".", 1)[0]
        if (tid == candidate_id or tid_base == base) and _source_identifier_matches(tx, candidate_id):
            return tx
    return None


def _prompt_transcript_choice(
    isoform_label: str,
    transcripts: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    from . import html as html_report
    ranked = sorted(transcripts, key=lambda t: html_report._match_score(isoform_label, t), reverse=True)
    top_candidates = ranked if ranked else []

    print("\n============================================================")
    print(f"Isoform: {isoform_label}")
    if top_candidates:
        print(f"Transcript options ({len(top_candidates)} total; ranked by heuristic):")
        for idx, t in enumerate(top_candidates, 1):
            display = t.get("display_name") or "(no display name)"
            desc = t.get("description") or ""
            print(
                f"  [{idx}] {t['id']} | exons={t.get('exon_count')} length={t.get('length')} | {display}"
            )
            if desc:
                print(f"       desc: {desc}")
    else:
        print("No transcripts available to display.")

    print("Type 'back' to return to the previous prompt.")

    while True:
        choice = input("Select transcript (number/id) [default 1]: ").strip()
        lowered = choice.lower()
        if lowered in {"back", "return", "prev", "previous"}:
            return None, "back"
        if not choice:
            if top_candidates:
                return top_candidates[0], None
            continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(top_candidates):
                return top_candidates[idx - 1], None
            print("Invalid number; try again.")
            continue
        candidate = _find_transcript_by_id(transcripts, choice)
        if candidate:
            return candidate, None
        if re.match(r"^enst\d+(?:\.\d+)?$", choice, re.IGNORECASE):
            print(
                "Transcript ID not in the gene's transcript list; type 'back' to return or choose from suggestions."
            )
        else:
            print("Unrecognized transcript ID; try again.")


def _fetch_transcript_structure(transcript_id: str) -> Dict[str, Any]:
    try:
        result = get_transcript_structure(transcript_id)
    except EnsemblServiceError:
        raise
    except Exception as exc:  # pragma: no cover - network
        raise RuntimeError(f"Failed to fetch transcript structure for {transcript_id}: {exc}")
    if isinstance(result, dict) and result.get("error"):
        raise RuntimeError(result.get("error"))
    return result


def _extract_splice_sites(structure: Dict[str, Any]) -> List[Dict[str, Any]]:
    exons = structure.get("exons_tx") or []
    strand = int(structure.get("strand", 1))
    chrom = structure.get("seq_region_name")
    strand_char = "+" if strand == 1 else "-"
    sites: List[Dict[str, Any]] = []
    for exon in exons:
        try:
            exon_index = int(exon.get("index"))
            start_bp = int(exon.get("start"))
            end_bp = int(exon.get("end"))
        except Exception:
            continue

        contains_coding = bool(exon.get("contains_coding"))
        force_splice_sites = bool(exon.get("force_splice_sites"))
        coding_start_gen = exon.get("coding_start_genomic")
        coding_end_gen = exon.get("coding_end_genomic")

        if not contains_coding and not force_splice_sites:
            continue

        if strand == 1:
            acceptor_pos = start_bp
            donor_pos = end_bp
        else:
            acceptor_pos = end_bp
            donor_pos = start_bp

        acceptor_plan_ok = True
        donor_plan_ok = True
        if contains_coding:
            # Genomic CDS bounds are ordered low to high on either strand.
            # Check each physical splice boundary against those bounds; the
            # acceptor is the high end of a negative-strand exon.
            def within_coding_bounds(position: int) -> bool:
                return (
                    (coding_start_gen is None or position >= coding_start_gen)
                    and (coding_end_gen is None or position <= coding_end_gen)
                )

            acceptor_plan_ok = within_coding_bounds(acceptor_pos)
            donor_plan_ok = within_coding_bounds(donor_pos)

        sites.append({
            "exon_index": exon_index,
            "chrom": chrom,
            "strand": strand_char,
            "acceptor": acceptor_pos,
            "donor": donor_pos,
            "acceptor_plan_ok": acceptor_plan_ok,
            "donor_plan_ok": donor_plan_ok,
            "coding": contains_coding,
            "force_splice_sites": force_splice_sites,
        })
    return sites


def _ensure_isoform_transcripts_for_knockdown(structured_goal: Dict[str, Any]) -> None:
    """Populate isoform_transcripts for knockdown when missing to enable gapmer scoring."""
    intent_knockdown = (structured_goal.get("intent") or "").lower() == "knockdown"
    gapmer_program_present = any(
        isinstance(program, dict) and str(program.get("modality") or "").strip().lower() == "gapmer"
        for program in (structured_goal.get("design_programs") or [])
        if isinstance(structured_goal.get("design_programs"), list)
    )
    if not intent_knockdown and not gapmer_program_present:
        return
    isoform_transcripts = structured_goal.get("isoform_transcripts")
    catalog_state = (
        structured_goal.get("knockdown_isoform_catalog")
        if isinstance(structured_goal.get("knockdown_isoform_catalog"), dict)
        else {}
    )
    if (
        isinstance(isoform_transcripts, dict)
        and isoform_transcripts
        and str(catalog_state.get("status") or "complete").strip().lower() != "partial"
    ):
        return

    gene = structured_goal.get("gene_symbol")
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")
    try:
        tx_listing = services.get_gene_transcript_structures(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception:
        return
    if isinstance(tx_listing, dict) and tx_listing.get("error"):
        return
    transcripts = (tx_listing or {}).get("transcripts") or []
    structures_by_id = (
        tx_listing.get("structures")
        if isinstance(tx_listing, dict) and isinstance(tx_listing.get("structures"), dict)
        else {}
    )
    if not transcripts:
        return

    # Prefer canonical/MANE first, then by length, but keep the full catalog
    transcripts = sorted(
        transcripts,
        key=lambda t: (
            -int(bool(t.get("is_canonical"))),
            -int(bool(t.get("is_mane_select") or t.get("mane_select") or t.get("MANE_Select"))),
            -(t.get("length") or 0),
        ),
    )

    isoform_transcripts = dict(isoform_transcripts) if isinstance(isoform_transcripts, dict) else {}
    expected_ids = [str(tx.get("id") or "").strip() for tx in transcripts if str(tx.get("id") or "").strip()]
    structured_goal["knockdown_isoform_catalog"] = {
        "status": "partial",
        "expected_transcript_count": len(expected_ids),
        "loaded_transcript_count": len(isoform_transcripts),
    }
    skipped_ids: List[str] = []
    for tx in transcripts:
        tid = tx.get("id")
        if not tid:
            continue
        if tid in isoform_transcripts:
            continue
        try:
            struct = structures_by_id.get(tid) or get_transcript_structure(tid)
        except EnsemblServiceError:
            structured_goal["isoform_transcripts"] = isoform_transcripts
            structured_goal["knockdown_isoform_catalog"] = {
                "status": "partial",
                "expected_transcript_count": len(expected_ids),
                "loaded_transcript_count": len(isoform_transcripts),
                "failed_transcript_id": tid,
            }
            raise
        except Exception:
            skipped_ids.append(str(tid))
            continue
        if isinstance(struct, dict) and struct.get("error"):
            skipped_ids.append(str(tid))
            continue
        exons_tx = struct.get("exons_tx") or []
        isoform_transcripts[tid] = {
            "transcript_id": tid,
            "chrom": struct.get("seq_region_name"),
            "strand": struct.get("strand"),
            "exons_tx": exons_tx,
            "metadata": resolved_transcript_metadata(struct, tx),
        }
        structured_goal["isoform_transcripts"] = isoform_transcripts
    if isoform_transcripts:
        structured_goal["isoform_transcripts"] = isoform_transcripts
    structured_goal["knockdown_isoform_catalog"] = {
        "status": "complete",
        "expected_transcript_count": len(expected_ids),
        "loaded_transcript_count": len(isoform_transcripts),
        "skipped_transcript_ids": skipped_ids,
    }


def _load_all_transcripts_for_gene(structured_goal: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Load every available transcript structure for the gene (Ensembl) for conservation/uniqueness."""
    existing_isoforms = structured_goal.get("isoform_transcripts")
    catalog_state = (
        structured_goal.get("knockdown_isoform_catalog")
        if isinstance(structured_goal.get("knockdown_isoform_catalog"), dict)
        else {}
    )
    if (
        isinstance(existing_isoforms, dict)
        and existing_isoforms
        and str(catalog_state.get("status") or "").strip().lower() == "complete"
    ):
        return deepcopy(existing_isoforms)

    gene = structured_goal.get("gene_symbol")
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")
    try:
        tx_listing = services.get_gene_transcript_structures(symbol=gene, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception:
        return {}
    if isinstance(tx_listing, dict) and tx_listing.get("error"):
        return {}
    transcripts = (tx_listing or {}).get("transcripts") or []
    structures_by_id = (
        tx_listing.get("structures")
        if isinstance(tx_listing, dict) and isinstance(tx_listing.get("structures"), dict)
        else {}
    )
    if not transcripts:
        return {}

    transcripts = sorted(
        transcripts,
        key=lambda t: (
            -int(bool(t.get("is_canonical"))),
            -int(bool(t.get("is_mane_select") or t.get("mane_select") or t.get("MANE_Select"))),
            -(t.get("length") or 0),
        ),
    )

    out: Dict[str, Dict[str, Any]] = {}
    for tx in transcripts:
        tid = tx.get("id")
        if not tid:
            continue
        try:
            struct = structures_by_id.get(tid) or get_transcript_structure(tid)
        except EnsemblServiceError:
            raise
        except Exception:
            continue
        if isinstance(struct, dict) and struct.get("error"):
            continue
        exons_tx = struct.get("exons_tx") or []
        out[tid] = {
            "transcript_id": tid,
            "chrom": struct.get("seq_region_name"),
            "strand": struct.get("strand"),
            "exons_tx": exons_tx,
            "metadata": resolved_transcript_metadata(struct, tx),
        }
    return out


def _harmonize_snapgene_transcript(structured_goal: Dict[str, Any]) -> None:
    annotation = structured_goal.get("snapgene_annotation")
    snapgene_path = structured_goal.get("snapgene_path")
    if not isinstance(annotation, dict):
        return
    isoform_label = str(annotation.get("snapgene_label") or "").strip()
    if not isoform_label:
        isoform_label = reference_sequences._find_snapgene_isoform_label(structured_goal, snapgene_path or "")
    if not isoform_label:
        return
    iso_transcripts = structured_goal.get("isoform_transcripts")
    if not isinstance(iso_transcripts, dict):
        return
    snap_entry = iso_transcripts.get(isoform_label)
    if not isinstance(snap_entry, dict):
        return
    exons_tx = snap_entry.get("exons_tx")
    if not isinstance(exons_tx, list) or not exons_tx:
        return
    other_exons_maps: List[Dict[int, Dict[str, Any]]] = []
    for label, entry in iso_transcripts.items():
        if label == isoform_label:
            continue
        alt_exons = entry.get("exons_tx")
        if not isinstance(alt_exons, list):
            continue
        metadata = entry.get("metadata") or {}
        source = metadata.get("source")
        transcript_id = str(entry.get("transcript_id") or "")
        if (source and str(source).lower() == "snapgene") or transcript_id.startswith("SNAPGENE::"):
            continue
        mapped: Dict[int, Dict[str, Any]] = {}
        for exon in alt_exons:
            try:
                idx = int(exon.get("index"))
            except Exception:
                continue
            mapped[idx] = exon
        if mapped:
            other_exons_maps.append(mapped)
    if not other_exons_maps:
        return
    snap_indices = [
        int(exon.get("index")) if isinstance(exon.get("index"), int) else (idx + 1)
        for idx, exon in enumerate(exons_tx)
    ]
    def _score(candidate: Dict[int, Dict[str, Any]]) -> int:
        return sum(1 for idx in snap_indices if idx in candidate)
    reference_map = max(other_exons_maps, key=_score)
    if not reference_map:
        return
    strand = snap_entry.get("strand") or "+"
    num_exons = len(exons_tx)
    annotation_exons = annotation.get("exons") if isinstance(annotation.get("exons"), list) else []

    def _update_annotation(order: int, new_start: int, new_end: int) -> None:
        for exon in annotation_exons:
            try:
                exon_order = int(exon.get("order") or 0)
            except Exception:
                continue
            if exon_order == order:
                exon["genomic_start"] = new_start
                exon["genomic_end"] = new_end
                if strand == "+":
                    exon["acceptor_site"] = new_start
                    exon["donor_site"] = new_end
                else:
                    exon["acceptor_site"] = new_end
                    exon["donor_site"] = new_start
                break

    for pos, snap_exon in enumerate(exons_tx):
        if pos not in (0, num_exons - 1):
            continue
        try:
            exon_index = int(snap_exon.get("index") or (pos + 1))
        except Exception:
            exon_index = pos + 1
        ref_exon = reference_map.get(exon_index)
        if not ref_exon:
            continue
        try:
            ref_start = int(ref_exon.get("start"))
            ref_end = int(ref_exon.get("end"))
        except Exception:
            continue
        new_start = min(ref_start, ref_end)
        new_end = max(ref_start, ref_end)
        old_start = int(snap_exon.get("start"))
        old_end = int(snap_exon.get("end"))
        if new_start == old_start and new_end == old_end:
            continue
        snap_exon["start"] = new_start
        snap_exon["end"] = new_end
        length = new_end - new_start + 1
        snap_exon["cdna_end"] = snap_exon.get("cdna_start", 1) + length - 1

        coding_start_gen = snap_exon.get("coding_start_genomic")
        coding_end_gen = snap_exon.get("coding_end_genomic")
        contains_coding = bool(snap_exon.get("contains_coding", True))
        try:
            coding_start_gen = int(coding_start_gen) if coding_start_gen is not None else None
            coding_end_gen = int(coding_end_gen) if coding_end_gen is not None else None
        except Exception:
            coding_start_gen = coding_end_gen = None
            contains_coding = False

        if coding_start_gen is None or coding_end_gen is None:
            ref_coding_start = ref_exon.get("coding_start_genomic")
            ref_coding_end = ref_exon.get("coding_end_genomic")
            if ref_coding_start is not None and ref_coding_end is not None:
                coding_start_gen = int(ref_coding_start)
                coding_end_gen = int(ref_coding_end)
                contains_coding = True

        if contains_coding and coding_start_gen is not None and coding_end_gen is not None:
            coding_start_gen = max(new_start, min(new_end, coding_start_gen))
            coding_end_gen = max(new_start, min(new_end, coding_end_gen))
            if coding_start_gen > coding_end_gen:
                contains_coding = False
                coding_start_gen = coding_end_gen = None
        else:
            coding_start_gen = coding_end_gen = None
            contains_coding = False

        if not contains_coding:
            snap_exon["coding_start"] = None
            snap_exon["coding_end"] = None
            snap_exon["coding_start_genomic"] = None
            snap_exon["coding_end_genomic"] = None
            snap_exon["contains_coding"] = False
        else:
            snap_exon["coding_start_genomic"] = coding_start_gen
            snap_exon["coding_end_genomic"] = coding_end_gen
            if strand == "+":
                coding_start_cdna = snap_exon["cdna_start"] + max(0, coding_start_gen - new_start)
                coding_end_cdna = snap_exon["cdna_start"] + max(0, coding_end_gen - new_start)
            else:
                coding_start_cdna = snap_exon["cdna_start"] + max(0, new_end - coding_start_gen)
                coding_end_cdna = snap_exon["cdna_start"] + max(0, new_end - coding_end_gen)
            coding_start_cdna = max(snap_exon["cdna_start"], min(snap_exon["cdna_end"], coding_start_cdna))
            coding_end_cdna = max(snap_exon["cdna_start"], min(snap_exon["cdna_end"], coding_end_cdna))
            if coding_start_cdna > coding_end_cdna:
                snap_exon["coding_start"] = None
                snap_exon["coding_end"] = None
                snap_exon["coding_start_genomic"] = None
                snap_exon["coding_end_genomic"] = None
                snap_exon["contains_coding"] = False
            else:
                snap_exon["coding_start"] = coding_start_cdna
                snap_exon["coding_end"] = coding_end_cdna
                snap_exon["contains_coding"] = True

        _update_annotation(pos + 1, new_start, new_end)

    annotation["exons"] = annotation_exons

    sites = snap_entry.get("sites")
    if isinstance(sites, list):
        exon_coords: Dict[int, Tuple[int, int]] = {}
        for exon in exons_tx:
            try:
                idx = int(exon.get("index"))
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                continue
            exon_coords[idx] = (start, end)
        for site in sites:
            try:
                idx = int(site.get("exon_index"))
            except Exception:
                continue
            coords = exon_coords.get(idx)
            if not coords:
                continue
            start, end = coords
            if strand == "+":
                site["acceptor"] = start
                site["donor"] = end
            else:
                site["acceptor"] = end
                site["donor"] = start


def _apply_initial_tiling_filters(tiles_json_path: str, constraints: Optional[Dict[str, Any]] = None,
                                 *, minimum_regions=None) -> Optional[Dict[str, Any]]:
    """Split tiling output into initial filter buckets and persist them alongside the source file."""

    from . import overlap as overlap_rules
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles_payload = json.load(handle)
    except Exception as exc:
        print(f"[warn] Unable to load tiles JSON for initial filtering: {exc}")
        return {"error": f"load_failed: {exc}"}

    rows = tiles_payload.get("rows") or []
    schema = tiles_payload.get("schema") or {}
    base_dir = os.path.dirname(tiles_json_path)

    gc_min_pct = 30.0
    gc_max_pct = 65.0
    gc_min_exclusive = False
    gc_max_exclusive = False
    binding_limit: Optional[int] = None
    homopolymer_limits: Dict[str, int] = {}
    allow_homopolymers = False
    if isinstance(constraints, dict) and constraints:
        allow_homopolymers = _coerce_bool(
            constraints.get("allow_homopolymer_runs")
        ) is True
        norm_gc_min, norm_gc_max = get_gc_bounds(constraints, default_min=gc_min_pct / 100.0, default_max=gc_max_pct / 100.0)
        gc_min_inclusive, gc_max_inclusive = get_gc_inclusive_flags(constraints)
        gc_min_exclusive = not gc_min_inclusive
        gc_max_exclusive = not gc_max_inclusive
        gc_min_pct = norm_gc_min * 100.0
        gc_max_pct = norm_gc_max * 100.0
        binding_limit = get_max_binding_sites(constraints)
        homopolymer_limits = get_homopolymer_per_base_limits(
            constraints,
            fallback_default=DEFAULT_HOMOPOLYMER_LIMIT,
        )

    no_homopolymer_fail: List[Dict[str, Any]] = []
    gc_fail: List[Dict[str, Any]] = []
    binding_fail: List[Dict[str, Any]] = []
    passed: List[Dict[str, Any]] = []

    for row in rows:
        if allow_homopolymers:
            no_homo_ok = True
        else:
            seq_value = candidate_constraint_sequence(row)
            if homopolymer_limits and seq_value:
                no_homo_ok = sequence_passes_homopolymer_limits(seq_value, homopolymer_limits)
            else:
                no_homo_raw = str(row.get("No_homopolymer", "")).strip().lower()
                no_homo_ok = no_homo_raw == "true"

        gc_value = row.get("GC")
        gc_float: Optional[float] = None
        try:
            gc_float = float(str(gc_value))
        except Exception:
            gc_float = None

        gc_percent: Optional[float] = None
        if gc_float is not None:
            gc_percent = gc_float * 100 if gc_float <= 1 else gc_float

        gc_ok = gc_percent is not None
        if gc_ok:
            if gc_min_exclusive:
                gc_ok = gc_percent > gc_min_pct
            else:
                gc_ok = gc_percent >= gc_min_pct
        if gc_ok:
            if gc_max_exclusive:
                gc_ok = gc_percent < gc_max_pct
            else:
                gc_ok = gc_percent <= gc_max_pct

        binding_ok = True
        if binding_limit is not None:
            binding_val = get_binding_count_from_row(row)
            source_text = " ".join(
                str(row.get(key) or "")
                for key in ("source", "source_modality", "Source", "modality")
            ).lower()
            binding_count_deferred = binding_val is None and "gapmer" in source_text
            binding_ok = binding_count_deferred or (
                binding_val is not None and binding_val <= binding_limit
            )

        fail_homo = not no_homo_ok
        fail_gc = not gc_ok
        fail_binding = not binding_ok

        if fail_homo:
            no_homopolymer_fail.append(row)
        if fail_gc:
            gc_fail.append(row)
        if fail_binding:
            binding_fail.append(row)
        if not (fail_homo or fail_gc or fail_binding):
            passed.append(row)

    minimum_recovery = {}
    if minimum_regions:
        from aso_agents.candidate_minimums import select_default_gc_supplements
        other_failures = {id(row) for row in [*no_homopolymer_fail, *binding_fail]}
        eligible_gc = [row for row in gc_fail if id(row) not in other_failures]
        additions, minimum_recovery = select_default_gc_supplements(
            passed, eligible_gc, constraints or {}, minimum_regions,
            overlap_rules._tile_row_overlap_intervals, (gc_min_pct / 100, gc_max_pct / 100))
        retained_ids = {id(eligible_gc[index]) for index, _row in additions}
        passed.extend(row for _index, row in additions)
        gc_fail = [row for row in gc_fail if id(row) not in retained_ids]

    def _write_subset(sub_rows: List[Dict[str, Any]], filename: str) -> str:
        subset_payload = {
            "schema": deepcopy(schema),
            "rows": sub_rows,
        }
        output_path = os.path.join(base_dir, filename)
        write_tile_table(output_path, subset_payload)
        return output_path

    summary = {
        "passed": {
            "count": len(passed),
            "path": _write_subset(passed, "initial_filtering_tiles.json"),
        },
        "filtered_no_homopolymer": {
            "count": len(no_homopolymer_fail),
            "path": _write_subset(no_homopolymer_fail, "filtered_no_homopolymer.json"),
        },
        "filtered_gc_out_of_range": {
            "count": len(gc_fail),
            "path": _write_subset(gc_fail, "filtered_gc_out_of_range.json"),
        },
        "constraint_summary": {
            "gc_min_percent": round(gc_min_pct, 2),
            "gc_max_percent": round(gc_max_pct, 2),
            "gc_fraction": {"min":gc_min_pct / 100.0,"max":gc_max_pct / 100.0,
                            "min_inclusive":not gc_min_exclusive,"max_inclusive":not gc_max_exclusive},
            "gc_min_exclusive": gc_min_exclusive,
            "gc_max_exclusive": gc_max_exclusive,
            "max_binding_sites": binding_limit,
        },
        "total_rows": len(rows),
    }
    if binding_limit is not None:
        summary["filtered_binding_sites_exceed"] = {
            "count": len(binding_fail),
            "path": _write_subset(binding_fail, "filtered_binding_sites_exceed.json"),
        }
    if minimum_recovery:
        summary["default_gc_minimum_recovery"] = minimum_recovery

    status_parts = [
        "[info] Initial tiling filters applied:",
        f"kept={summary['passed']['count']}",
        f"no_homopolymer_filtered={summary['filtered_no_homopolymer']['count']}",
        f"gc_filtered={summary['filtered_gc_out_of_range']['count']}",
    ]
    if binding_limit is not None:
        status_parts.append(f"binding_filtered={len(binding_fail)} (max={binding_limit})")
    print(" ".join(status_parts))

    return summary


def _normalize_transcript_id(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text.split('.', 1)[0]


def _select_primary_transcript(
    structured_goal: Dict[str, Any],
    all_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Choose the primary transcript for gapmer tiling.

    Priority:
    1) transcript_lock through an attested exact alias (unresolved stays explicit)
    2) Single declared program reference or requested isoform label
    3) Canonical/MANE from full transcript set
    4) First non-SnapGene entry with transcript_id
    5) First entry with transcript_id
    6) transcript_lock fallback
    """
    from . import strategy as strategy_rules
    isoform_transcripts = structured_goal.get("isoform_transcripts")
    lock_value = structured_goal.get("transcript_lock", {}).get("value") if isinstance(structured_goal.get("transcript_lock"), dict) else None
    normalized_lock = _normalize_transcript_id(lock_value)
    from aso_agents.gapmer_selectivity import resolve_catalog_label
    catalog = isoform_transcripts if isinstance(isoform_transcripts, dict) else {}

    def attested_reference(reference):
        label = resolve_catalog_label(reference, catalog, catalog)
        if label is not None:
            entry = catalog[label]
            return entry.get("transcript_id") or entry.get("id") or reference, label
        return None

    if lock_value:
        matched = attested_reference(lock_value)
        if matched:
            return matched
        lock = structured_goal.get("transcript_lock") or {}
        if lock.get("kind") in {"explicit_id", "reference_accession"} or strategy_rules._looks_like_refseq_transcript_accession(lock_value):
            # An unresolved explicit identifier is not permission to substitute
            # a canonical (possibly protected) transcript. Resolution owns it.
            return lock_value, None

    references = set()
    for program in structured_goal.get("design_programs") or []:
        if isinstance(program, dict):
            cohort = program.get("transcript_ids") or []
            references.update(str(value) for value in
                [program.get("transcript_id"), *(cohort if isinstance(cohort, list) else [cohort])] if value)
    resolved_references = [attested_reference(value) for value in references]
    if resolved_references and all(value is not None for value in resolved_references):
        if len({value[0] for value in resolved_references}) == 1:
            return resolved_references[0]
    elif len(references) == 1:
        return next(iter(references)), None

    entries: List[Tuple[str, Optional[str], Dict[str, Any]]] = []
    if isinstance(isoform_transcripts, dict):
        for iso_label, details in isoform_transcripts.items():
            if not isinstance(details, dict):
                continue
            tx_id = details.get("transcript_id") or details.get("id")
            if not tx_id and isinstance(details.get("metadata"), dict):
                tx_id = details["metadata"].get("id")
            entries.append((iso_label, tx_id, details))

    # Bring in full transcript catalog (label = transcript_id) for canonical selection if needed
    if isinstance(all_transcripts, dict):
        for tx_id, details in all_transcripts.items():
            entries.append((tx_id, tx_id, details))

    # First pass: honor lock if it matches any entry
    if normalized_lock:
        for iso_label, tx_id, _details in entries:
            normalized_tx = _normalize_transcript_id(tx_id)
            if normalized_tx and normalized_tx == normalized_lock:
                return tx_id or lock_value or normalized_lock, iso_label

    requested_isoforms = structured_goal.get("requested_isoform_labels")
    if isinstance(requested_isoforms, list) and len(requested_isoforms) == 1:
        req_label = str(requested_isoforms[0])
        for iso_label, tx_id, _details in entries:
            if iso_label == req_label:
                return tx_id, iso_label

    def _is_canonical(metadata: Dict[str, Any]) -> bool:
        flags = (
            metadata.get("is_canonical"),
            metadata.get("is_mane_select") or metadata.get("mane_select") or metadata.get("MANE_Select"),
        )
        return any(bool(f) for f in flags)

    # Prefer canonical/MANE when available from the full set
    for iso_label, tx_id, details in entries:
        if not tx_id:
            continue
        metadata = details.get("metadata") if isinstance(details.get("metadata"), dict) else {}
        if _is_canonical(metadata):
            return tx_id, iso_label

    # Prefer real Ensembl/Gencode transcripts over synthetic SnapGene placeholders
    for iso_label, tx_id, details in entries:
        if not tx_id:
            continue
        if str(tx_id).startswith("SNAPGENE::"):
            continue
        metadata = details.get("metadata") if isinstance(details.get("metadata"), dict) else {}
        source = str(metadata.get("source") or "").lower()
        if "snapgene" in source:
            continue
        return tx_id, iso_label

    # If nothing else available, fall back to the first entry with a transcript id
    for iso_label, tx_id, _ in entries:
        if tx_id:
            return tx_id, iso_label

    # Ultimately fall back to the lock value (if present) or None
    if normalized_lock:
        return lock_value or normalized_lock, None
    return None, None


def _recommend_transcript_for_splice_eval(
    structured_goal: Dict[str, Any],
    *,
    user_request: str,
    allow_interactive: bool,
) -> Tuple[Optional[str], Optional[str]]:
    """Return the transcript ID and the basis for a noninteractive choice."""
    def _normalize_choice(value: Optional[str]) -> Optional[str]:
        norm = _normalize_transcript_id(value)
        return norm if norm else None

    gene = structured_goal.get("gene_symbol")
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")
    transcripts: List[Dict[str, Any]] = []
    try:
        if gene:
            tx_listing = services.list_transcripts(symbol=str(gene), species=species, gene_id=gene_id)
            transcripts = tx_listing.get("transcripts") if isinstance(tx_listing, dict) else []
    except Exception as exc:
        print(f"[warn] Transcript listing failed: {exc}")
        transcripts = []

    def _find_transcript_id(candidate_id: Optional[str]) -> Optional[str]:
        if not candidate_id or not transcripts:
            return None
        base = candidate_id.split(".", 1)[0]
        for tx in transcripts:
            tid = tx.get("id") if isinstance(tx, dict) else None
            if not tid:
                continue
            tid_base = tid.split(".", 1)[0]
            if tid == candidate_id or tid_base == base:
                return tid
        return None

    def _pick_canonical() -> Tuple[Optional[str], str]:
        for entry in transcripts:
            if not isinstance(entry, dict):
                continue
            if entry.get("is_mane_select") or entry.get("mane_select"):
                return _normalize_choice(entry.get("id")), "automatic_mane_select"
        for entry in transcripts:
            if not isinstance(entry, dict):
                continue
            if entry.get("is_canonical"):
                return _normalize_choice(entry.get("id")), "automatic_canonical"
        # Longest fallback
        longest = None
        longest_len = -1
        for entry in transcripts:
            if not isinstance(entry, dict):
                continue
            tid = entry.get("id")
            length = entry.get("length")
            if not tid:
                continue
            try:
                length_val = int(length)
            except Exception:
                length_val = -1
            if length_val > longest_len:
                longest_len = length_val
                longest = tid
        return _normalize_choice(longest), "automatic_listed_length"

    # Build a descriptive label for web search / auto-match.
    isoform_label = None
    objectives = structured_goal.get("splice_isoform_objectives") or []
    if objectives and isinstance(objectives, list):
        for obj in objectives:
            if isinstance(obj, dict) and obj.get("isoform_label"):
                isoform_label = str(obj.get("isoform_label"))
                break
    if not isoform_label:
        explicit_targets = structured_goal.get("explicit_splice_targets") or []
        if isinstance(explicit_targets, list) and explicit_targets:
            target = explicit_targets[0] if isinstance(explicit_targets[0], dict) else None
            if isinstance(target, dict):
                chrom = target.get("chrom")
                start = target.get("start")
                end = target.get("end")
                if chrom and start and end:
                    isoform_label = f"transcript spanning {chrom}:{start}-{end}"
    if not isoform_label:
        isoform_label = user_request or ""

    recommended_id = None
    recommended_rationale = ""
    canonical_id, origin = _pick_canonical()

    if gene and isoform_label:
        try:
            match = services.auto_match_isoform_transcript(
                str(gene),
                str(isoform_label),
                transcripts,
                objective=objectives[0] if isinstance(objectives, list) and objectives else None,
                species=species,
            )
        except Exception:
            match = None
        if isinstance(match, dict):
            match_tid = match.get("transcript_id")
            matched = _find_transcript_id(match_tid)
            if matched:
                recommended_id = _normalize_choice(matched)
                if recommended_id:
                    origin = "automatic_description_match"
                recommended_rationale = str(match.get("rationale") or "").strip()

    if not recommended_id:
        recommended_id = canonical_id

    if not allow_interactive:
        return recommended_id, origin if recommended_id else None

    print("\nTranscript recommendation for splice evaluation:")
    if recommended_id:
        print(f"  Recommended: {recommended_id}")
        if recommended_rationale:
            print(f"  Why: {recommended_rationale}")
    if canonical_id and canonical_id != recommended_id:
        print(f"  Canonical: {canonical_id}")

    if not recommended_id and not canonical_id:
        response = input("Paste an ENST ID to continue, or type 'skip' to disable splice eval: ").strip()
        if not response or response.lower() in {"skip", "omit", "no"}:
            return None, None
        return _normalize_choice(response), None

    response = input("Use recommended transcript? [Y/canonical/other/skip]: ").strip().lower()
    if not response or response in {"y", "yes"}:
        return recommended_id, None
    if response in {"canonical", "c"}:
        return canonical_id, None
    if response in {"skip", "omit", "no"}:
        return None, None
    # Treat anything else as a transcript ID
    return _normalize_choice(response), None


def _sanitize_label(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", label.strip().lower())
    cleaned = cleaned.strip("_")
    return cleaned or "site"


def _build_splice_sites_for_eval(structured_goal: Dict[str, Any], isoform_label: Optional[str], window_bp: int) -> List[Dict[str, Any]]:
    from . import splice_sites as site_mapping
    from aso_agents.preservation import include_preserved_exon_boundaries
    from aso_agents.splice_safeguards import include_neighborhood_measurements
    def with_monitoring(sites, intervals=()):
        return include_neighborhood_measurements(structured_goal,
            include_preserved_exon_boundaries(structured_goal, sites, window_bp=window_bp),
            window_bp=window_bp, intervals=intervals)
    explicit_targets = site_mapping._normalize_explicit_splice_targets(structured_goal, structured_goal.get("isoform_transcripts") or {})
    if explicit_targets:
        sites: List[Dict[str, Any]] = []
        for idx, target in enumerate(explicit_targets, start=1):
            chrom_entry = target.get("chrom")
            start, end = site_mapping._explicit_target_effective_span(target)
            strand_entry = target.get("strand") or "+"
            if chrom_entry is None or start is None or end is None:
                continue
            span_start = min(int(start), int(end))
            span_end = max(int(start), int(end))
            if strand_entry == "-":
                acceptor_pos = span_end
                donor_pos = span_start
            else:
                acceptor_pos = span_start
                donor_pos = span_end
            exon_idx = target.get("exon_label")
            label_base = target.get("label") or f"explicit_{idx}"
            for site_kind, pos in (("acceptor", acceptor_pos), ("donor", donor_pos)):
                canonical_label = f"{site_kind}@{pos}"
                sites.append({
                    "label": canonical_label,
                    "display_label": canonical_label,
                    "site_kind": site_kind,
                    "exon_index": exon_idx,
                    "isoform_label": target.get("isoform_label"),
                    "delta_direction": target.get("desired_delta"),
                    "window_bp": window_bp,
                    "uniqueness": "unique" if target.get("isoform_label") else None,
                    "covers_all_isoforms": bool(not target.get("isoform_label")),
                    "present_in": [target.get("isoform_label")] if target.get("isoform_label") else None,
                    "absent_in": None,
                    "canonical_label": canonical_label,
                    "fallback_display_label": label_base,
                    "acceptor": {
                        "chrom": chrom_entry,
                        "position": acceptor_pos,
                        "start": max(1, acceptor_pos - window_bp),
                        "end": acceptor_pos + window_bp,
                        "window_bp": window_bp,
                        "strand": strand_entry,
                    },
                    "donor": {
                        "chrom": chrom_entry,
                        "position": donor_pos,
                        "start": max(1, donor_pos - window_bp),
                        "end": donor_pos + window_bp,
                        "window_bp": window_bp,
                        "strand": strand_entry,
                    },
                })
        if sites:
            intervals = [(str(t["chrom"]).removeprefix("chr"), t["strand"], t["start"], t["end"])
                         for t in explicit_targets]
            return with_monitoring(sites, intervals)
    plan = structured_goal.get("splice_site_plan") or []
    if not isinstance(plan, list) or not plan:
        return []

    targeted_label = isoform_label
    sites: List[Dict[str, Any]] = []
    isoform_transcripts = structured_goal.get("isoform_transcripts") or {}
    from aso_agents.splice_reference_scope import measurement_site_exon_membership

    for entry in plan:
        if not isinstance(entry, dict):
            continue
        exon_indices = entry.get("exon_indices") or {}
        present_in = entry.get("present_in") or []
        if not present_in or any(label not in exon_indices for label in present_in):
            resolved = measurement_site_exon_membership(entry, isoform_transcripts)
            present_in = present_in or list(resolved)
            exon_indices = {**resolved, **exon_indices}
        selected_iso = None
        if targeted_label:
            if targeted_label in present_in:
                selected_iso = targeted_label
            else:
                continue
        else:
            selected_iso = present_in[0] if present_in else None

        if not selected_iso:
            continue

        isoform_details = isoform_transcripts.get(selected_iso) if isinstance(isoform_transcripts, dict) else None

        chrom_hint = entry.get("chrom")
        strand_hint = entry.get("strand") or "+"
        exon_lookup: Dict[int, Dict[str, Any]] = {}
        if isinstance(isoform_details, dict):
            chrom_hint = isoform_details.get("chrom") or chrom_hint
            strand_hint = isoform_details.get("strand") or strand_hint
            for exon in isoform_details.get("exons_tx") or []:
                if not isinstance(exon, dict):
                    continue
                try:
                    idx = int(exon.get("index"))
                except Exception:
                    continue
                exon_lookup[idx] = exon

        def _junctions_for_exon(exon_idx: int) -> Tuple[Optional[int], Optional[int]]:
            exon = exon_lookup.get(exon_idx)
            if not exon:
                return None, None
            try:
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                return None, None
            strand_local = (exon.get("strand") or strand_hint or "+")
            strand_local = str(strand_local).strip()
            if strand_local in ("-", "-1"):
                acceptor = end
                donor = start
            else:
                acceptor = start
                donor = end
            return acceptor, donor

        explicit_start = entry.get("explicit_start")
        explicit_end = entry.get("explicit_end")
        acceptor_pos = None
        donor_pos = None
        exon_idx = exon_indices.get(selected_iso)
        if isinstance(explicit_start, int) and isinstance(explicit_end, int):
            span_start = min(explicit_start, explicit_end)
            span_end = max(explicit_start, explicit_end)
            if (entry.get("strand") or strand_hint or "+") in ("-", "-1"):
                acceptor_pos = span_end
                donor_pos = span_start
            else:
                acceptor_pos = span_start
                donor_pos = span_end
        else:
            try:
                exon_idx = int(exon_idx)
            except Exception:
                exon_idx = None
            if exon_idx is None:
                continue

            acceptor_pos, donor_pos = _junctions_for_exon(exon_idx)
            if acceptor_pos is None or donor_pos is None:
                # fall back to plan-provided position for whichever site we have
                try:
                    fallback_pos = int(entry.get("position"))
                except Exception:
                    fallback_pos = None
                if fallback_pos is None:
                    continue
                if (entry.get("site") or "").lower() == "donor":
                    donor_pos = fallback_pos
                    acceptor_pos = fallback_pos
                else:
                    acceptor_pos = fallback_pos
                    donor_pos = fallback_pos

        site_kind = (entry.get("site") or "").strip().lower()
        chrom_entry = entry.get("chrom") or chrom_hint
        strand_entry = entry.get("strand") or strand_hint or "+"
        covers_all = bool(entry.get("covers_all_isoforms"))
        if covers_all:
            fallback_display = f"exon {exon_idx} shared {site_kind}".strip()
        else:
            fallback_display = f"exon {exon_idx} {selected_iso} {site_kind}".strip()

        canonical_label = None
        if site_kind in {"acceptor", "donor"}:
            pos_for_label = acceptor_pos if site_kind == "acceptor" else donor_pos
            if pos_for_label is not None:
                canonical_label = f"{site_kind}@{pos_for_label}"

        label_display = canonical_label or fallback_display
        label_key = _sanitize_label(fallback_display)

        acceptor_window = {
            "chrom": chrom_entry,
            "position": acceptor_pos,
            "start": max(1, acceptor_pos - window_bp),
            "end": acceptor_pos + window_bp,
            "window_bp": window_bp,
            "strand": strand_entry,
        }
        donor_window = {
            "chrom": chrom_entry,
            "position": donor_pos,
            "start": max(1, donor_pos - window_bp),
            "end": donor_pos + window_bp,
            "window_bp": window_bp,
            "strand": strand_entry,
        }

        sites.append(
            {
                "label": label_key,
                "display_label": label_display,
                "site_kind": site_kind,
                "exon_index": exon_idx,
                "isoform_label": selected_iso,
                "delta_direction": entry.get("delta_direction"),
                "window_bp": window_bp,
                "uniqueness": entry.get("uniqueness"),
                "covers_all_isoforms": covers_all,
                "present_in": list(present_in),
                "absent_in": entry.get("absent_in"),
                "canonical_label": canonical_label,
                "fallback_display_label": fallback_display if fallback_display != label_display else None,
                "acceptor": acceptor_window,
                "donor": donor_window,
            }
        )

    return with_monitoring(sites)


def _build_strategy_label_aliases(structured_goal: Dict[str, Any]) -> Dict[str, str]:
    plan = structured_goal.get("splice_site_plan") or []
    if not isinstance(plan, list):
        return {}

    aliases: Dict[str, str] = {}

    def _add_alias(alias: Optional[str], canonical: str) -> None:
        if not alias:
            return
        alias_norm = str(alias).strip()
        if not alias_norm:
            return
        aliases.setdefault(alias_norm.lower(), canonical)

    for entry in plan:
        if not isinstance(entry, dict):
            continue
        site_kind = (entry.get("site") or "").strip().lower()
        if site_kind not in {"acceptor", "donor"}:
            continue
        position_raw = entry.get("position")
        try:
            position = int(position_raw)
        except Exception:
            continue
        canonical = f"{site_kind}@{position}"
        _add_alias(canonical, canonical)

        chrom_raw = entry.get("chrom")
        chrom = str(chrom_raw).strip() if chrom_raw else ""
        if chrom:
            _add_alias(f"{site_kind}@{chrom}:{position}", canonical)
            _add_alias(f"{site_kind}@{chrom.lower()}:{position}", canonical)

        exon_indices = entry.get("exon_indices")
        if not isinstance(exon_indices, dict):
            exon_indices = {}

        iso_aliases: List[Tuple[str, Optional[int]]] = []
        for iso_label, exon_val in exon_indices.items():
            iso = str(iso_label).strip()
            if not iso:
                continue
            try:
                exon_idx = int(exon_val)
            except Exception:
                exon_idx = None
            iso_aliases.append((iso, exon_idx))

        for iso, exon_idx in iso_aliases:
            _add_alias(f"{iso} {site_kind}@{position}", canonical)
            _add_alias(f"{iso}_{site_kind}@{position}", canonical)
            _add_alias(f"{iso}:{site_kind}", canonical)
            _add_alias(f"{iso}_{site_kind}", canonical)
            if exon_idx is not None:
                _add_alias(f"exon {exon_idx} {iso} {site_kind}", canonical)
                _add_alias(f"{iso} exon {exon_idx} {site_kind}", canonical)
                _add_alias(f"{iso}_E{exon_idx}_{site_kind}", canonical)
                if chrom:
                    _add_alias(f"{iso}_E{exon_idx}_{site_kind}_chr{chrom}_{position}", canonical)
                    _add_alias(f"{iso}_E{exon_idx}_{site_kind}_chr{chrom.lower()}_{position}", canonical)

        if entry.get("covers_all_isoforms") and iso_aliases:
            for _, exon_idx in iso_aliases:
                if exon_idx is None:
                    continue
                _add_alias(f"exon {exon_idx} shared {site_kind}", canonical)
                break

    return aliases
