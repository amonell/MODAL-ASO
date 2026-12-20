"""Prepare binding and splice evidence for supplied molecules."""

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifacts as file_inventory, clarifications as clarification_rules, comparisons as set_comparison,
    design_goals as goal_preparation, model_calls, planning_agents, provided_inputs,
    runtime as runtime_services, task_graph as task_dependencies, tasks as task_results,
)
from aso_agents.async_utils import run_async_from_sync
from aso_agents.goal_contract import evaluation_target_direction_issues, explicit_target_metadata
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.report_rows import _optional_int
from aso_agents.reporting_contracts import generated_sequence_fields
from aso_agents.sequence_orientation import interpret_orientation
from aso_agents.species_config import normalize_species
from aso_agents.tile_table import write_tile_table


async def _run_evaluation_screening_scope_agent_once(payload):
    from ..evaluation_execution_scope import scope_schema, scope_errors
    from ..request_workbench_agent import evaluation_execution_scope_agent
    schema = scope_schema(payload)
    agent = planning_agents._agent_with_strict_output_schema(
        evaluation_execution_scope_agent, schema_name="aso_evaluation_execution_scope", schema=schema)
    return await model_calls._run_schema_validated_agent_once(
        agent=agent, prompt=json.dumps(payload, ensure_ascii=False), schema=schema,
        error_prefix="evaluation_execution_scope",
        contract_validator=lambda value: scope_errors(value, payload))


def _run_evaluation_screening_scope_sync(payload):
    return run_async_from_sync(lambda: _run_evaluation_screening_scope_agent_once(payload))


def _complete_task_evaluation_scope(state, request_envelope, run_dir, task_id):
    from ..evaluation_execution_scope import complete_evaluation_scope
    tasks = (state.get("request_envelope") or {}).get("tasks") or []
    selected = next((task for task in tasks if task.get("task_id") == task_id), {})
    task = {"task_id": task_id, "task_type": selected.get("task_type") or "evaluate_existing_aso_set",
            "label": selected.get("label") or request_envelope.get("request_summary") or ""}
    return complete_evaluation_scope(
        request=str(state.get("request") or ""), task=task, context=request_envelope,
        clarifications=clarification_rules._clarification_qa_history(state),
        directory=task_results._task_output_dir(run_dir, task_id) / "execution_scope", classify=_run_evaluation_screening_scope_sync)


def _overlay_request_context_on_goal(
    base_goal: Dict[str, Any],
    request_envelope: Dict[str, Any],
    request_text: str,
) -> Dict[str, Any]:
    goal = deepcopy(base_goal) if isinstance(base_goal, dict) else {}
    # A previous evaluation may supply reference context, but its permission
    # to perform an external search is not a policy for this task.
    goal.pop("off_target_screening", None)
    for field in ("gene_symbol", "gene_id", "species", "target_context", "platform", "chemistry", "oligoai_evaluation", "num_mismatches", "off_target_screening"):
        value = request_envelope.get(field)
        if value not in (None, "", [], {}):
            goal[field] = deepcopy(value)
    transcript_id = str(request_envelope.get("transcript_id") or "").strip()
    if transcript_id:
        goal["transcript_policy"] = "user_locked"
        goal["transcript_lock"] = {"kind": "explicit_id", "value": transcript_id}
    evaluation_targets = goal_preparation._normalize_evaluation_targets(request_envelope.get("evaluation_targets"))
    if evaluation_targets:
        goal["evaluation_targets"] = deepcopy(evaluation_targets)
        goal_preparation._apply_structured_exon_targets_to_goal(goal, evaluation_targets, force_focus=True)
        explicit_splice_targets: List[Dict[str, Any]] = []
        for item in evaluation_targets:
            chrom = str(item.get("chrom") or "").strip()
            start = item.get("start")
            end = item.get("end")
            if chrom and isinstance(start, int) and isinstance(end, int):
                explicit_target = {
                    "chrom": chrom,
                    "start": int(start),
                    "end": int(end),
                    **explicit_target_metadata(item),
                }
                for field in ("strand", "isoform_label", "site_kind", "label"):
                    text = str(item.get(field) or "").strip()
                    if text:
                        explicit_target[field] = text
                if item.get("desired_delta") and (
                    not item.get("objective_type") or not evaluation_target_direction_issues(item)
                ):
                    explicit_target["desired_delta"] = item["desired_delta"]
                if item.get("exon_label") not in (None, "", [], {}):
                    explicit_target["requested_exon_label"] = deepcopy(item.get("exon_label"))
                explicit_splice_targets.append(explicit_target)
        if explicit_splice_targets:
            goal["explicit_splice_targets"] = explicit_splice_targets
    # Evaluation dispatch uses declared intent, classifications and outcome
    # targets. References, exclusions and unrelated tasks in the full request
    # must not create an additional biological mechanism here.
    return goal


def _ensure_eval_transcript_catalog(goal: Dict[str, Any], runtime: Any) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], List[str]]:
    notes: List[str] = []
    isoform_transcripts = goal.get("isoform_transcripts") if isinstance(goal.get("isoform_transcripts"), dict) else {}
    all_transcripts_full = goal.get("all_transcripts_full") if isinstance(goal.get("all_transcripts_full"), dict) else {}
    if not isoform_transcripts and all_transcripts_full:
        isoform_transcripts = deepcopy(all_transcripts_full)
    if not all_transcripts_full:
        loader = getattr(runtime, "_load_all_transcripts_for_gene", None)
        gene_symbol = str(goal.get("gene_symbol") or "").strip()
        species = str(goal.get("species") or "").strip()
        if callable(loader) and gene_symbol and species:
            try:
                loaded = loader(goal)
            except Exception as exc:
                notes.append(f"load_all_transcripts_failed:{exc}")
                loaded = {}
            if isinstance(loaded, dict) and loaded:
                all_transcripts_full = deepcopy(loaded)
                goal["all_transcripts_full"] = deepcopy(loaded)
                if not isoform_transcripts:
                    isoform_transcripts = deepcopy(loaded)
    if not isoform_transcripts:
        isoform_transcripts = goal.get("isoform_transcripts") if isinstance(goal.get("isoform_transcripts"), dict) else {}
    requested_ids = [str((goal.get("transcript_lock") or {}).get("value") or goal.get("transcript_id") or "")]
    requested_ids.extend(str(t.get("transcript_id") or "") for t in (goal.get("evaluation_targets") or []) if isinstance(t, dict))
    for target in goal.get("evaluation_targets") or []:
        if isinstance(target, dict):
            requested_ids.append(str(target.get("reference_transcript_id") or ""))
            window = target.get("splice_relative_window") or {}
            if isinstance(window, dict):
                requested_ids.append(str(window.get("reference_transcript_id") or ""))
    for requested in dict.fromkeys(requested_ids):
        if not requested or "." not in requested:
            continue
        try:
            structure = runtime.get_transcript_structure(requested)
        except Exception as exc:
            structure = {"error":f"requested_transcript_resolution_failed:{requested}:{exc}"}
        if not structure.get("error"):
            versioned = structure.get("versioned_id") or (f"{requested.split('.')[0]}.{structure['version']}" if structure.get("version") is not None else structure.get("id"))
            if versioned != requested:
                structure = {"error":f"requested_transcript_version_not_attested:{requested}:{versioned}"}
        if structure.get("error"):
            notes.append(str(structure["error"]))
            # A different version must not satisfy an explicit version lock.
            for catalog in (isoform_transcripts, all_transcripts_full):
                for label in list(catalog):
                    if str(catalog[label].get("transcript_id") or label).split(".")[0] == requested.split(".")[0]:
                        del catalog[label]
            continue
        stable = requested.split(".")[0]
        resolved = {"transcript_id":stable, "chrom":structure.get("seq_region_name"), "strand":structure.get("strand"),
                    "exons_tx":structure.get("exons_tx"), "metadata":{key:structure.get(key) for key in
                        ("versioned_id","version","reference_source","reference_annotation","species","assembly_name","seq_region_name","strand","gene_id","gene_symbol")}}
        for catalog in (isoform_transcripts, all_transcripts_full):
            aliases = [label for label, entry in catalog.items() if str(entry.get("transcript_id") or label).split(".")[0] == stable]
            for label in aliases or [stable]:
                catalog[label] = deepcopy(resolved)
    goal["all_transcripts_full"] = deepcopy(all_transcripts_full)
    if isinstance(isoform_transcripts, dict):
        goal["isoform_transcripts"] = deepcopy(isoform_transcripts)
    return (
        isoform_transcripts if isinstance(isoform_transcripts, dict) else {},
        all_transcripts_full if isinstance(all_transcripts_full, dict) else {},
        notes,
    )


def _choose_eval_transcript(
    goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    all_transcripts_full: Dict[str, Dict[str, Any]],
    runtime: Any,
) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    primary_ids = {str(target.get("transcript_id")) for target in goal.get("evaluation_targets") or []
                   if isinstance(target, dict) and target.get("transcript_id")
                   and target.get("objective_type") == "primary_outcome"}
    primary_id = next(iter(primary_ids)) if len(primary_ids) == 1 else None
    requested = str((goal.get("transcript_lock") or {}).get("value") or primary_id or goal.get("transcript_id") or "")
    if requested:
        for label, entry in {**all_transcripts_full, **isoform_transcripts}.items():
            tid = str(entry.get("transcript_id") or entry.get("id") or label)
            if tid.split(".")[0] == requested.split(".")[0]:
                metadata = entry.get("metadata") or {}
                versioned = metadata.get("versioned_id") or (f"{tid.split('.')[0]}.{metadata['version']}" if metadata.get("version") is not None else tid)
                if "." not in requested or versioned == requested:
                    return tid, label, deepcopy(entry)
        return requested, None, None
    selector = getattr(runtime, "_select_primary_transcript", None)
    transcript_id: Optional[str] = None
    iso_label: Optional[str] = None
    if callable(selector):
        try:
            transcript_id, iso_label = selector(goal, all_transcripts_full or None)
        except Exception:
            transcript_id, iso_label = None, None
    if not transcript_id:
        transcript_id = (
            str(
                goal.get("transcript_lock", {}).get("value")
                if isinstance(goal.get("transcript_lock"), dict)
                else ""
            ).strip()
            or None
        )
    if not transcript_id:
        for label, entry in isoform_transcripts.items():
            if not isinstance(entry, dict):
                continue
            transcript_id = str(entry.get("transcript_id") or entry.get("id") or "").strip() or None
            iso_label = str(label).strip() or transcript_id
            if transcript_id:
                break
    transcript_entry = None
    if transcript_id:
        if iso_label and isinstance(isoform_transcripts.get(iso_label), dict):
            transcript_entry = isoform_transcripts.get(iso_label)
        elif isinstance(isoform_transcripts.get(transcript_id), dict):
            transcript_entry = isoform_transcripts.get(transcript_id)
            iso_label = transcript_id
        elif isinstance(all_transcripts_full.get(transcript_id), dict):
            transcript_entry = all_transcripts_full.get(transcript_id)
            iso_label = transcript_id
    return transcript_id, iso_label, deepcopy(transcript_entry) if isinstance(transcript_entry, dict) else None


def _find_sequence_occurrences(haystack: str, needle: str) -> List[int]:
    if not haystack or not needle or len(needle) > len(haystack):
        return []
    positions: List[int] = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            break
        positions.append(idx + 1)
        start = idx + 1
    return positions


def _mapping_hit_sort_key(
    item: Dict[str, Any],
    *,
    preferred_transcript_id: Optional[str],
) -> Tuple[int, int, int, int, str, int]:
    transcript_match = 0 if preferred_transcript_id and str(item.get("transcript_id") or "").strip() == preferred_transcript_id else 1
    orientation_rank = 0 if str(item.get("match_orientation") or "") == "input_sequence" else 1
    scope = str(item.get("mapping_scope") or "").strip().lower()
    scope_rank = 0 if scope == "spliced_cdna" else 1 if scope == "pre_mrna_locus" else 2
    contiguous_rank = 0 if bool(item.get("is_contiguous_genomic_span")) else 1
    span = item.get("genomic_span") if isinstance(item.get("genomic_span"), dict) else {}
    span_start = int(span.get("start")) if isinstance(span.get("start"), int) else 10**12
    return (
        transcript_match,
        scope_rank,
        orientation_rank,
        contiguous_rank,
        str(item.get("transcript_id") or ""),
        span_start,
    )


def _mapping_conservation_summary(
    *,
    species: str,
    segments: List[Tuple[str, int, int]],
) -> Dict[str, Any]:
    if not segments:
        return {}
    try:
        import pyBigWig  # type: ignore
    except Exception:
        return {}
    try:
        species_cfg = runtime_services.get_species_config(normalize_species(species))
    except Exception:
        return {}
    phast_path = Path(species_cfg.phastcons_path)
    phylop_path = Path(species_cfg.phylop_path)
    if not phast_path.exists() or not phylop_path.exists():
        return {}

    def _avg_over_segments(bw: Any) -> Optional[float]:
        total = 0.0
        count = 0
        for chrom, start, end in segments:
            if not chrom or end < start:
                continue
            start0 = max(0, int(start) - 1)
            end0 = int(end)
            values = None
            try:
                values = bw.values(str(chrom), start0, end0)
            except Exception:
                alt = str(chrom)[3:] if str(chrom).startswith("chr") else f"chr{chrom}"
                try:
                    values = bw.values(alt, start0, end0)
                except Exception:
                    values = None
            if not values:
                continue
            for value in values:
                if value is None:
                    continue
                try:
                    numeric = float(value)
                except Exception:
                    continue
                if numeric != numeric:
                    continue
                total += numeric
                count += 1
        if count <= 0:
            return None
        return float(total / count)

    phast_bw = None
    phylop_bw = None
    try:
        phast_bw = pyBigWig.open(os.fspath(phast_path))
        phylop_bw = pyBigWig.open(os.fspath(phylop_path))
        phast_avg = _avg_over_segments(phast_bw)
        phylop_avg = _avg_over_segments(phylop_bw)
    except Exception:
        return {}
    finally:
        try:
            if phast_bw is not None:
                phast_bw.close()
        except Exception:
            pass
        try:
            if phylop_bw is not None:
                phylop_bw.close()
        except Exception:
            pass
    summary: Dict[str, Any] = {}
    if phast_avg is not None:
        summary["phastcons"] = round(float(phast_avg), 6)
    if phylop_avg is not None:
        summary["phylop"] = round(float(phylop_avg), 6)
    return summary


def _fetch_transcript_locus_sequence(
    *,
    transcript_entry: Dict[str, Any],
    isoform_label: Optional[str],
    runtime: Any,
    genome: Any,
) -> Dict[str, Any]:
    if genome is None or not isinstance(transcript_entry, dict):
        return {}
    descriptor = goal_preparation._transcript_locus_descriptor(transcript_entry, isoform_label=isoform_label)
    if not descriptor:
        return {}
    fetch_slice = getattr(runtime, "_fetch_genome_slice", None)
    revcomp = getattr(runtime, "_revcomp", None)
    if not callable(fetch_slice):
        return {}
    locus_start = int(descriptor["locus_start"])
    locus_end = int(descriptor["locus_end"])
    seq = fetch_slice(genome, str(descriptor["chrom"]), max(0, locus_start - 1), locus_end)
    if not isinstance(seq, str) or not seq:
        return {}
    seq = seq.upper()
    if str(descriptor.get("strand") or "+") == "-":
        if callable(revcomp):
            seq = str(revcomp(seq) or "").upper()
        else:
            seq = file_inventory._dna_reverse_complement(seq)
    descriptor["transcript_oriented_sequence"] = seq
    descriptor["transcript_oriented_length"] = len(seq)
    return descriptor


def _build_sequence_mapping_hits(
    *,
    entry: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    cdna_map: Dict[str, str],
    runtime: Any,
    species: str,
    preferred_transcript_id: Optional[str],
    genome: Any,
    genomes_by_label: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    query_sequence = str(entry.get("sequence") or "").strip().upper()
    reverse_complement = str(entry.get("reverse_complement_sequence") or "").strip().upper()
    if not query_sequence:
        return []
    map_cdna_range = getattr(runtime, "_map_cdna_range_to_genomic_segments", None)
    continuous_span = getattr(runtime, "_continuous_genomic_span_from_segments", None)
    hits: List[Dict[str, Any]] = []
    search_terms: List[Tuple[str, str]] = [("input_sequence", query_sequence)]
    if reverse_complement and reverse_complement != query_sequence:
        search_terms.append(("reverse_complement", reverse_complement))
    for iso_label, cdna_sequence in cdna_map.items():
        if not isinstance(cdna_sequence, str) or not cdna_sequence:
            continue
        transcript_entry = isoform_transcripts.get(iso_label) if isinstance(isoform_transcripts.get(iso_label), dict) else {}
        reference_species = (transcript_entry.get("reference_binding") or {}).get("species") or species
        transcript_id = str(
            transcript_entry.get("transcript_id")
            or transcript_entry.get("id")
            or transcript_entry.get("metadata", {}).get("id")
            or iso_label
        ).strip()
        strand = goal_preparation._transcript_entry_strand_char(transcript_entry)
        for orientation, search_sequence in search_terms:
            for cdna_start in _find_sequence_occurrences(cdna_sequence.upper(), search_sequence):
                cdna_end = cdna_start + len(search_sequence) - 1
                segments = []
                if callable(map_cdna_range):
                    try:
                        segments = map_cdna_range(cdna_start, cdna_end, transcript_entry) or []
                    except Exception:
                        segments = []
                genomic_segments = [
                    {"chrom": str(chrom), "start": int(start), "end": int(end)}
                    for chrom, start, end in segments
                ]
                span_summary = None
                if callable(continuous_span):
                    try:
                        span_summary = continuous_span(segments)
                    except Exception:
                        span_summary = None
                contiguous = bool(
                    isinstance(span_summary, tuple)
                    and len(span_summary) == 4
                    and isinstance(span_summary[3], int)
                    and int(span_summary[3]) == len(search_sequence)
                )
                hit = {
                    "isoform_label": iso_label,
                    "transcript_id": transcript_id,
                    "match_orientation": orientation,
                    "matched_target_sequence": search_sequence,
                    "mapping_scope": "spliced_cdna",
                    "cdna_start": cdna_start,
                    "cdna_end": cdna_end,
                    "strand": strand,
                    "genomic_segments": genomic_segments,
                    "is_contiguous_genomic_span": contiguous,
                }
                if isinstance(span_summary, tuple) and len(span_summary) == 4:
                    hit["genomic_span"] = {
                        "chrom": span_summary[0],
                        "start": int(span_summary[1]),
                        "end": int(span_summary[2]),
                        "length": int(span_summary[3]),
                    }
                    if contiguous and genomic_segments:
                        hit.update(_mapping_conservation_summary(species=reference_species, segments=segments))
                hits.append(hit)
    search_terms = [("input_sequence", query_sequence)]
    if reverse_complement and reverse_complement != query_sequence:
        search_terms.append(("reverse_complement", reverse_complement))
    if genome is not None or genomes_by_label is not None:
        for iso_label, transcript_entry in isoform_transcripts.items():
            if not isinstance(transcript_entry, dict):
                continue
            local_genome = genomes_by_label.get(iso_label) if genomes_by_label is not None else genome
            if local_genome is None:
                continue
            reference_species = (transcript_entry.get("reference_binding") or {}).get("species") or species
            locus = _fetch_transcript_locus_sequence(
                transcript_entry=transcript_entry,
                isoform_label=iso_label,
                runtime=runtime,
                genome=local_genome,
            )
            locus_sequence = str(locus.get("transcript_oriented_sequence") or "").strip().upper()
            if not locus_sequence:
                continue
            transcript_id = str(locus.get("transcript_id") or iso_label or "").strip()
            strand = str(locus.get("strand") or transcript_entry.get("strand") or "+").strip() or "+"
            chrom = str(locus.get("chrom") or "").strip()
            locus_start = int(locus.get("locus_start") or 0)
            locus_end = int(locus.get("locus_end") or 0)
            if not transcript_id or not chrom or locus_start <= 0 or locus_end <= 0:
                continue
            for orientation, search_sequence in search_terms:
                for locus_pos in _find_sequence_occurrences(locus_sequence, search_sequence):
                    pos0 = locus_pos - 1
                    if strand == "-":
                        genomic_end = locus_end - pos0
                        genomic_start = genomic_end - len(search_sequence) + 1
                    else:
                        genomic_start = locus_start + pos0
                        genomic_end = genomic_start + len(search_sequence) - 1
                    if genomic_end < genomic_start:
                        genomic_start, genomic_end = genomic_end, genomic_start
                    segments = [(chrom, int(genomic_start), int(genomic_end))]
                    hit = {
                        "isoform_label": str(locus.get("isoform_label") or iso_label or transcript_id).strip() or transcript_id,
                        "transcript_id": transcript_id,
                        "match_orientation": orientation,
                        "matched_target_sequence": search_sequence,
                        "mapping_scope": "pre_mrna_locus",
                        "strand": strand,
                        "locus_relative_start": int(locus_pos),
                        "locus_relative_end": int(locus_pos + len(search_sequence) - 1),
                        "locus_span": {
                            "chrom": chrom,
                            "start": locus_start,
                            "end": locus_end,
                            "length": int(locus.get("locus_length") or len(locus_sequence)),
                        },
                        "genomic_segments": [{"chrom": chrom, "start": int(genomic_start), "end": int(genomic_end)}],
                        "is_contiguous_genomic_span": True,
                        "genomic_span": {
                            "chrom": chrom,
                            "start": int(genomic_start),
                            "end": int(genomic_end),
                            "length": int(genomic_end - genomic_start + 1),
                        },
                    }
                    hit.update(_mapping_conservation_summary(species=reference_species, segments=segments))
                    hits.append(hit)

    deduped: List[Dict[str, Any]] = []
    seen = set()
    for hit in hits:
        span = hit.get("genomic_span") if isinstance(hit.get("genomic_span"), dict) else {}
        key = (
            str(hit.get("transcript_id") or ""),
            str(hit.get("match_orientation") or ""),
            str(hit.get("mapping_scope") or ""),
            int(span.get("start")) if isinstance(span.get("start"), int) else -1,
            int(span.get("end")) if isinstance(span.get("end"), int) else -1,
            str(span.get("chrom") or ""),
            hit.get("strand"), hit.get("cdna_start"), hit.get("cdna_end"),
            tuple((segment.get("chrom"), segment.get("start"), segment.get("end"))
                  for segment in hit.get("genomic_segments") or []),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(hit)
    deduped.sort(key=lambda item: _mapping_hit_sort_key(item, preferred_transcript_id=preferred_transcript_id))
    return deduped


def _best_locus_near_matches(
    *,
    entry: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    runtime: Any,
    genome: Any,
    preferred_transcript_id: Optional[str],
    max_results: int = 5,
    genomes_by_label: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    query_sequence = str(entry.get("sequence") or "").strip().upper()
    reverse_complement = str(entry.get("reverse_complement_sequence") or "").strip().upper()
    if not query_sequence or (genome is None and genomes_by_label is None):
        return []
    search_terms: List[Tuple[str, str]] = [("input_sequence", query_sequence)]
    if reverse_complement and reverse_complement != query_sequence:
        search_terms.append(("reverse_complement", reverse_complement))
    candidates: List[Dict[str, Any]] = []
    for iso_label, transcript_entry in isoform_transcripts.items():
        if not isinstance(transcript_entry, dict):
            continue
        local_genome = genomes_by_label.get(iso_label) if genomes_by_label is not None else genome
        if local_genome is None:
            continue
        locus = _fetch_transcript_locus_sequence(
            transcript_entry=transcript_entry,
            isoform_label=iso_label,
            runtime=runtime,
            genome=local_genome,
        )
        locus_sequence = str(locus.get("transcript_oriented_sequence") or "").strip().upper()
        if not locus_sequence:
            continue
        transcript_id = str(locus.get("transcript_id") or iso_label or "").strip()
        strand = str(locus.get("strand") or transcript_entry.get("strand") or "+").strip() or "+"
        chrom = str(locus.get("chrom") or "").strip()
        locus_start = int(locus.get("locus_start") or 0)
        locus_end = int(locus.get("locus_end") or 0)
        for orientation, search_sequence in search_terms:
            if len(search_sequence) > len(locus_sequence):
                continue
            best_local: Optional[Dict[str, Any]] = None
            from ..mapping_evidence import nearest_windows, mismatch_annotations
            for pos0, mismatches in nearest_windows(locus_sequence, search_sequence, limit=1):
                window = locus_sequence[pos0:pos0 + len(search_sequence)]
                if best_local is None or mismatches < int(best_local["mismatch_count"]):
                    if strand == "-":
                        genomic_end = locus_end - pos0
                        genomic_start = genomic_end - len(search_sequence) + 1
                    else:
                        genomic_start = locus_start + pos0
                        genomic_end = genomic_start + len(search_sequence) - 1
                    best_local = {
                        "isoform_label": str(locus.get("isoform_label") or iso_label or transcript_id).strip() or transcript_id,
                        "transcript_id": transcript_id,
                        "mapping_scope": "pre_mrna_locus",
                        "search_scope": "Best ungapped window per transcript/orientation; first tied position. Up to the declared number of transcripts per orientation, plus the requested transcript, are retained. No indels or activity threshold.",
                        "match_orientation": orientation,
                        "binding_interpretation": (
                            "antisense_binding_hypothesis_for_supplied_5prime_to_3prime_oligo"
                            if orientation == "reverse_complement" else
                            "same_strand_similarity_only; binding_requires_input_to_be_a_target_site_sequence"
                        ),
                        **mismatch_annotations(window, search_sequence, orientation),
                        "coordinate_system": "1based_inclusive",
                        "mismatch_count": int(mismatches),
                        "matched_window_sequence": window,
                        "locus_relative_start": int(pos0 + 1),
                        "locus_relative_end": int(pos0 + len(search_sequence)),
                        "genomic_span": {
                            "chrom": chrom,
                            "start": int(min(genomic_start, genomic_end)),
                            "end": int(max(genomic_start, genomic_end)),
                            "length": int(len(search_sequence)),
                        },
                        "strand": strand,
                    }
                    if mismatches == 0:
                        break
            if best_local:
                candidates.append(best_local)
    candidates.sort(
        key=lambda item: (
            int(item["mismatch_count"]),
            0 if preferred_transcript_id and str(item.get("transcript_id") or "").strip() == preferred_transcript_id else 1,
            0 if str(item.get("match_orientation") or "") == "reverse_complement" else 1,
            str(item.get("transcript_id") or ""),
            int((item.get("genomic_span") or {}).get("start") or 10**12),
        )
    )
    # Same-strand exact overlaps must not crowd out the independently searched
    # antisense hypotheses. Preserve the requested reference in each orientation
    # even when other catalog transcripts have closer windows.
    retained: List[Dict[str, Any]] = []
    preferred_base = str(preferred_transcript_id or "").split(".")[0]
    for orientation, _ in search_terms:
        group = [item for item in candidates if item["match_orientation"] == orientation]
        selected = group[:max_results]
        requested = next((item for item in group if preferred_base and
                          str(item.get("transcript_id") or "").split(".")[0] == preferred_base), None)
        if requested is not None and requested not in selected:
            selected.append(requested)
        retained.extend(selected)
    return retained


def _build_transcript_splice_sites_for_eval(
    transcript_entry: Optional[Dict[str, Any]],
    window_bp: int = 10,
    *,
    include_terminal_boundaries: bool = True,
) -> List[Dict[str, Any]]:
    if not isinstance(transcript_entry, dict):
        return []
    exons_tx = goal_preparation._transcript_entry_exons(transcript_entry)
    if not exons_tx:
        return []
    chrom = str(
        transcript_entry.get("chrom")
        or transcript_entry.get("seq_region_name")
        or transcript_entry.get("metadata", {}).get("seq_region_name")
        or exons_tx[0].get("seq_region_name")
        or ""
    ).strip()
    if not chrom:
        return []
    strand = goal_preparation._transcript_entry_strand_char(transcript_entry)
    sites: List[Dict[str, Any]] = []
    for ordinal, exon in enumerate(exons_tx):
        try:
            exon_index = int(exon.get("index"))
            exon_start = int(exon.get("start"))
            exon_end = int(exon.get("end"))
        except Exception:
            continue
        if strand == "-":
            acceptor_pos = max(exon_start, exon_end)
            donor_pos = min(exon_start, exon_end)
        else:
            acceptor_pos = min(exon_start, exon_end)
            donor_pos = max(exon_start, exon_end)
        for site_kind, position in (("acceptor", acceptor_pos), ("donor", donor_pos)):
            if not include_terminal_boundaries and (
                (site_kind == "acceptor" and ordinal == 0)
                or (site_kind == "donor" and ordinal == len(exons_tx) - 1)
            ):
                continue
            sites.append(
                {
                    "label": f"{site_kind}@{position}",
                    "display_label": f"{site_kind}@{position}",
                    "canonical_label": f"{site_kind}@{position}",
                    "site_kind": site_kind,
                    "transcript_id": (transcript_entry.get("metadata") or {}).get("versioned_id")
                    or transcript_entry.get("versioned_id") or transcript_entry.get("transcript_id") or transcript_entry.get("id"),
                    "exon_index": exon_index,
                    "window_bp": window_bp,
                    "acceptor": {
                        "chrom": chrom,
                        "position": acceptor_pos,
                        "start": max(1, acceptor_pos - window_bp),
                        "end": acceptor_pos + window_bp,
                        "window_bp": window_bp,
                        "strand": strand,
                    },
                    "donor": {
                        "chrom": chrom,
                        "position": donor_pos,
                        "start": max(1, donor_pos - window_bp),
                        "end": donor_pos + window_bp,
                        "window_bp": window_bp,
                        "strand": strand,
                    },
                }
            )
    return sites


def _filter_splice_sites_by_targets(
    splice_sites: List[Dict[str, Any]],
    evaluation_targets: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    from ..evaluation_feature_identity import is_resolved_feature_identity
    if not splice_sites or not evaluation_targets:
        return []
    matched: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, int, str]] = set()
    for site in splice_sites:
        exon_index = site.get("exon_index")
        site_kind = goal_preparation._normalize_eval_site_kind(site.get("site_kind")) or str(site.get("site_kind") or "").strip().lower()
        acceptor = site.get("acceptor") if isinstance(site.get("acceptor"), dict) else {}
        donor = site.get("donor") if isinstance(site.get("donor"), dict) else {}
        chrom = str(acceptor.get("chrom") or donor.get("chrom") or "").strip()
        strand = str(acceptor.get("strand") or donor.get("strand") or "").strip()
        position = acceptor.get("position") if site_kind == "acceptor" else donor.get("position")
        for target in evaluation_targets:
            if isinstance(target.get("splice_relative_window"), dict):
                relative = target.get("relative_window_resolution") or {}
                if relative.get("status") != "resolved":
                    continue
                # The window identifies a feature anchored to this boundary;
                # its interval endpoints are not splice-site coordinates.
                target = {
                    "transcript_id": target.get("transcript_id"),
                    "site_kind": relative["anchor_site"],
                    "exon_identity_resolution": relative["anchor_identity_resolution"],
                }
            target_tid = str(target.get("transcript_id") or "")
            site_tid = str(site.get("transcript_id") or "")
            if target_tid:
                if not site_tid or target_tid.split(".")[0] != site_tid.split(".")[0]:
                    continue
                if "." in target_tid and target_tid != site_tid:
                    continue
            target_site_kind = goal_preparation._normalize_eval_site_kind(target.get("site_kind"))
            target_exon = target.get("exon_index", target.get("exon_label"))
            target_chrom = str(target.get("chrom") or "").strip()
            target_strand = str(target.get("strand") or "").strip()
            target_position = target.get("position")
            identity = target.get("exon_identity_resolution")
            if isinstance(identity, dict):
                target_exon = None
                if is_resolved_feature_identity(identity):
                    feature_start, feature_end = identity.get("start"), identity.get("end")
                    if not isinstance(feature_start, int) or not isinstance(feature_end, int):
                        continue
                    negative = identity.get("strand") == "-"
                    identity_position = (feature_start if negative else feature_end) if site_kind == "donor" else (feature_end if negative else feature_start)
                    identity_chrom = str(identity.get("chrom") or "")
                    identity_strand = str(identity.get("strand") or "")
                    # Every explicit constraint must agree with the resolved
                    # feature; a name must not replace a conflicting position.
                    if isinstance(target_position, int) and target_position != identity_position:
                        continue
                    if target_chrom and identity_chrom and target_chrom.removeprefix("chr") != identity_chrom.removeprefix("chr"):
                        continue
                    if target_strand and identity_strand and target_strand != identity_strand:
                        continue
                    target_position = identity_position
                    target_chrom = target_chrom or identity_chrom
                    target_strand = target_strand or identity_strand
                elif not isinstance(target_position, int):
                    continue  # An unresolved biological name selects no ordinal boundary.
            # A transcript-level outcome or an unresolved named feature does
            # not select every boundary in that transcript.
            if not (target_site_kind or isinstance(target_exon, int) or isinstance(target_position, int)):
                continue
            if target_site_kind and target_site_kind != site_kind:
                continue
            if isinstance(target_exon, int) and exon_index != target_exon:
                continue
            if target_chrom and chrom and target_chrom.removeprefix("chr") != chrom.removeprefix("chr"):
                continue
            if target_strand and strand and target_strand != strand:
                continue
            if isinstance(target_position, int) and isinstance(position, int) and target_position != position:
                continue
            key = (str(site.get("canonical_label") or site.get("label") or ""), int(exon_index or -1), site_kind)
            if key in seen:
                break
            seen.add(key)
            matched.append(site)
            break
    return matched


def _select_relevant_splice_sites(
    *,
    splice_sites: List[Dict[str, Any]],
    evaluation_targets: List[Dict[str, Any]],
    entries: List[Dict[str, Any]],
    max_sites_per_entry: int = 2,
) -> List[Dict[str, Any]]:
    from ..splicing_agent import SPLICE_EVAL_NEARBY_SITE_RADIUS_BP
    if not splice_sites:
        return []
    targeted_sites = _filter_splice_sites_by_targets(splice_sites, evaluation_targets)
    selected: List[Dict[str, Any]] = []
    seen: Set[Tuple[Any, ...]] = set()

    def include(site: Dict[str, Any]) -> None:
        kind = goal_preparation._normalize_eval_site_kind(site.get("site_kind"))
        point = site.get(kind) if kind else None
        if not isinstance(point, dict) or not isinstance(point.get("position"), int):
            return
        key = (str(point.get("chrom") or "").removeprefix("chr"),
               str(point.get("strand") or ""), str(site.get("transcript_id") or ""),
               kind, point["position"])
        if key not in seen:
            seen.add(key)
            selected.append(site)

    for site in targeted_sites:
        include(site)
    for entry in entries:
        genomic_span = entry.get("genomic_span") if isinstance(entry.get("genomic_span"), dict) else {}
        start = genomic_span.get("start")
        end = genomic_span.get("end")
        chrom = str(genomic_span.get("chrom") or "").strip()
        if not isinstance(start, int) or not isinstance(end, int) or not chrom:
            continue
        # Match the scoring backend's midpoint convention (input span is 1-based).
        midpoint = (start - 1 + end) // 2 + 1
        entry_tid = str(entry.get("transcript_id") or "")
        entry_strand = str(entry.get("strand") or "")
        ranked: List[Tuple[int, int, str, Dict[str, Any]]] = []
        for site in splice_sites:
            site_kind = goal_preparation._normalize_eval_site_kind(site.get("site_kind")) or str(site.get("site_kind") or "").strip().lower()
            site_payload = site.get("acceptor") if site_kind == "acceptor" else site.get("donor")
            if not isinstance(site_payload, dict):
                continue
            site_chrom = str(site_payload.get("chrom") or "").strip()
            site_position = site_payload.get("position")
            if site_chrom.removeprefix("chr") != chrom.removeprefix("chr") or not isinstance(site_position, int):
                continue
            site_tid = str(site.get("transcript_id") or "")
            if entry_tid and (not site_tid or entry_tid.split(".")[0] != site_tid.split(".")[0]
                              or ("." in entry_tid and entry_tid != site_tid)):
                continue
            if entry_strand and site_payload.get("strand") and entry_strand != str(site_payload["strand"]):
                continue
            ranked.append(
                (
                    abs(midpoint - site_position),
                    0 if site_kind == "acceptor" else 1,
                    str(site.get("canonical_label") or site.get("label") or ""),
                    site,
                )
            )
        ranked.sort(key=lambda item: (item[0], item[1], item[2]))
        # Requested outcomes do not replace collateral binding-site context.
        # Retain every boundary the backend can score, plus nearest boundaries
        # for an explicit distance observation when all are outside its radius.
        for rank, (distance, _kind_rank, _label, site) in enumerate(ranked):
            if rank < max_sites_per_entry or distance <= SPLICE_EVAL_NEARBY_SITE_RADIUS_BP:
                include(site)
    return selected


def _fallback_splice_sites_for_eval(
    transcript_entry: Optional[Dict[str, Any]],
    evaluation_targets: List[Dict[str, Any]],
    window_bp: int = 10,
) -> List[Dict[str, Any]]:
    return _build_transcript_splice_sites_for_eval(
        transcript_entry, window_bp=window_bp, include_terminal_boundaries=False,
    )


def _provided_splice_site_context(
    transcript_entry: Optional[Dict[str, Any]],
    transcript_id: str,
    planned_sites: List[Dict[str, Any]],
    evaluation_targets: List[Dict[str, Any]],
    entries: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    from ..splicing_agent import SPLICE_EVAL_NEARBY_SITE_RADIUS_BP
    from ..explicit_target_identity import chromosome, strand_symbol

    reference_tid = str(((transcript_entry or {}).get("metadata") or {}).get("versioned_id")
                        or (transcript_entry or {}).get("versioned_id")
                        or (transcript_entry or {}).get("transcript_id")
                        or (transcript_entry or {}).get("id") or transcript_id)
    reference_compatible = (reference_tid.split(".")[0] == transcript_id.split(".")[0]
                            and ("." not in transcript_id or reference_tid == transcript_id))
    annotated = (_fallback_splice_sites_for_eval(transcript_entry, evaluation_targets)
                 if reference_compatible else [])
    locus = goal_preparation._transcript_locus_descriptor(transcript_entry) if transcript_entry else {}
    planned = []
    for site in planned_sites:
        if not isinstance(site, dict):
            continue
        tid = str(site.get("transcript_id") or reference_tid)
        if not reference_compatible or tid.split(".")[0] != reference_tid.split(".")[0] or ("." in tid and tid != reference_tid):
            continue
        points = [site.get(kind) for kind in ("acceptor", "donor")]
        if not all(isinstance(point, dict) for point in points):
            continue
        if locus and any(
            chromosome(point.get("chrom")) != chromosome(locus.get("chrom"))
            or strand_symbol(point.get("strand")) not in (None, strand_symbol(locus.get("strand")))
            for point in points
        ):
            continue
        planned.append({**site, "transcript_id": reference_tid})
    sites = _select_relevant_splice_sites(
        splice_sites=[*planned, *annotated], evaluation_targets=evaluation_targets, entries=entries,
    )
    scope = {
        "transcript_id": reference_tid if reference_compatible else transcript_id,
        "reference_identity_compatible": reference_compatible,
        "coordinate_system": "1based_inclusive",
        "annotated_internal_boundary_count": len(annotated),
        "planned_site_count": len(planned),
        "excluded_incompatible_planned_site_count": len(planned_sites) - len(planned),
        "nearby_radius_from_aso_midpoint_bp": SPLICE_EVAL_NEARBY_SITE_RADIUS_BP,
        "selection_policy": "Requested target boundaries plus all annotated internal exon boundaries within the scoring radius of each mapped ASO, and its two nearest available boundaries. Transcript terminal ends are not added as annotated splice junctions. Explicit planned sites may also be present.",
        "selected_sites": [{
            "label": site.get("canonical_label") or site.get("label"),
            "site_kind": site.get("site_kind"), "exon_index": site.get("exon_index"),
            "transcript_id": site.get("transcript_id"),
            **{key: (site.get(site.get("site_kind")) or {}).get(key)
               for key in ("chrom", "strand", "position")},
        } for site in sites],
        "coverage": "annotated_transcript_and_planned_sites" if annotated else "planned_sites_only" if planned else "unavailable",
        "interpretation": "Scope of candidate measurement sites, not proof that every site was scored for every ASO. Use each row's recorded deltas and skip reason; unannotated cryptic sites and unsearched transcripts are not exhaustively assessed.",
    }
    return sites, scope


def _record_provided_splice_skip(entry: Dict[str, Any], reason: str) -> None:
    summary = {"splice_eval_status": f"skipped_{reason}", "splice_eval_skip_reason": reason}
    entry["splice_eval_summary"] = summary
    stages = entry.setdefault("stage_results", {})
    stages["splice_eval"] = _splice_stage_from_scored_row(summary)


_PROVIDED_ASO_SCORED_TILE_FIELDS: Tuple[str, ...] = (
    "off_target_observed_gene_ids_by_mismatch",
    "off_target_observed_genes_by_mismatch",
    "off_target_unclassified_alignments",
    "Off_target_1mm_count",
    "Off_target_2mm_count",
    "Off_target_3mm_count",
    "off_target_count_scope",
    "off_target_count_status",
    "off_target_search_status",
    "off_target_reference_coverage",
    "off_target_incomplete_reasons",
    "off_target_query_sequence",
    "off_target_query_role",
    "off_target_observed_gene_count",
    "off_target_mapping_capped",
    "off_target_mapping_count_lower_bound",
    "GC",
    "No_secondary_structure",
    "RNAfold_MFE",
    "RNAfold_structure_dot_bracket",
    "Off_target_transcript_ids",
    "Off_target_gene_ids",
    "Off_target_genes",
    "off_target_transcript_count",
    "off_target_gene_count",
    "Times_mapped_off_target_genes",
    "Off_target_exact_count",
    "off_target_exact_count_unit",
    "knockdown_proxy_rank",
    "knockdown_proxy_score_components",
    "ranking_scope",
    "ranking_status",
    "Off_target_total_upto_mismatch_count",
    "Off_target_mismatch_budget",
    "Off_target_weighted_risk_score",
    "Off_target_0mm_gene_ids",
    "Off_target_0mm_genes",
    "Off_target_gene_ids_by_mismatch",
    "Off_target_genes_by_mismatch",
    "Off_target_expression_sum",
    "Off_target_expression_tissue",
    "Target_gene_expression",
    "Off_target_expression_ratio",
    "Off_target_expression_details",
    "off_target_expression_details",
    "Off_target_expression_sum_0mm",
    "Off_target_expression_sum_1mm",
    "Off_target_expression_sum_2mm",
    "Off_target_expression_sum_3mm",
    "Off_target_expression_weighted_risk",
    "isoform_uniqueness_labels",
    "isoform_uniqueness_count",
    "isoform_hit_count",
    "isoform_uniqueness_score",
    "target_isoform_match_count",
    "target_isoform_matches",
    "beneficial_isoform_match_count",
    "beneficial_isoform_matches",
    "pathogenic_isoform_match_count",
    "pathogenic_isoform_matches",
    "other_isoform_match_count",
    "other_isoform_matches",
    "isoform_uniqueness_class",
    "isoform_role_resolution",
    "isoform_group_definitions",
    "isoform_ranking_status",
    "target_isoform_catalog_size",
    "target_group_coverage_fraction",
    "unclassified_isoform_match_count",
    "unclassified_isoform_matches",
    "isoform_catalog_size",
    "isoform_coverage_fraction",
    "isoform_score_definition",
    "selection_rank",
    "selection_score_components",
)


def _maybe_resolve_eval_gene_id(
    eval_goal: Dict[str, Any],
    runtime: Any,
) -> Dict[str, Any]:
    if str(eval_goal.get("gene_id") or "").strip():
        return {"status": "already_available", "gene_id": str(eval_goal.get("gene_id") or "").strip()}
    if not str(eval_goal.get("gene_symbol") or "").strip():
        return {"status": "not_run", "reason": "gene_symbol_missing"}
    resolve_gene_id = getattr(runtime, "_resolve_gene_id", None)
    if not callable(resolve_gene_id):
        return {"status": "not_run", "reason": "runtime_gene_resolver_missing"}
    final_payload: Dict[str, Any] = {}
    try:
        resolved = resolve_gene_id(eval_goal, final_payload, allow_interactive=False)
    except Exception as exc:
        return {"status": "error", "error": f"gene_resolution_failed:{exc}"}
    resolved_text = str(resolved or eval_goal.get("gene_id") or final_payload.get("gene_id") or "").strip()
    if not resolved_text:
        return {"status": "not_resolved", "reason": "gene_id_lookup_empty"}
    if isinstance(final_payload.get("gene_id_resolution"), dict) and not isinstance(eval_goal.get("gene_id_resolution"), dict):
        eval_goal["gene_id_resolution"] = deepcopy(final_payload["gene_id_resolution"])
    eval_goal["gene_id"] = resolved_text
    return {"status": "resolved", "gene_id": resolved_text}


def _provided_aso_scoring_sequence(entry: Dict[str, Any]) -> str:
    role = interpret_orientation(entry).get("provided_sequence_role")
    if role in {"antisense_oligo_sequence", "target_site_sequence"}:
        sequence = str(provided_inputs._normalize_aso_sequence(entry.get("sequence")).get("sequence") or "")
        if sequence:
            return file_inventory._dna_reverse_complement(sequence) if role == "antisense_oligo_sequence" else sequence
    for field in ("comparison_sequence", "normalized_sequence", "target_sequence", "sequence"):
        sequence = provided_inputs._normalize_aso_sequence(entry.get(field)).get("sequence")
        text = str(sequence or "").strip().upper()
        if text:
            return text
    return ""


def _build_provided_aso_scoring_tiles(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    tile_rows: List[Dict[str, Any]] = []
    row_by_index: Dict[int, Dict[str, Any]] = {}
    for idx, entry in enumerate(rows):
        if not isinstance(entry, dict):
            continue
        sequence = _provided_aso_scoring_sequence(entry)
        if not sequence:
            continue
        name = str(entry.get("name") or entry.get("aso_id") or f"provided_aso_{idx + 1:02d}").strip()
        seq_payload = provided_inputs._normalize_aso_sequence(sequence)
        genomic_span = entry.get("genomic_span") if isinstance(entry.get("genomic_span"), dict) else {}
        chrom = str(genomic_span.get("chrom") or "").strip()
        start = _optional_int(genomic_span.get("start"))
        end = _optional_int(genomic_span.get("end"))
        role = interpret_orientation(entry).get("provided_sequence_role")
        query_role = (
            "Transcript-oriented reverse complement of the supplied antisense molecule; an exact binding site need not be established."
            if role == "antisense_oligo_sequence" else
            "Supplied transcript-oriented target-site sequence."
            if role == "target_site_sequence" else
            "Input role unresolved; junction interpretation is conditional on the recorded query's orientation."
        )
        tile_row: Dict[str, Any] = {
            "id": f"provided_{idx + 1:05d}",
            "Name": name or f"provided_aso_{idx + 1:02d}",
            "name": name or f"provided_aso_{idx + 1:02d}",
            "provided_row_index": idx,
            "provided_input_sequence": entry.get("sequence"),
            "Sequence": sequence,
            "off_target_query_role": query_role,
            "GC": seq_payload.get("gc_fraction"),
            "source": "provided_aso_evaluation",
            "mapping_status": entry.get("mapping_status"),
            "mapping_scope": entry.get("mapping_scope"),
            "transcript_id": entry.get("transcript_id"),
            "isoform_label": entry.get("isoform_label"),
        }
        if entry.get("chemistry") not in (None, "", [], {}):
            tile_row["Chemistry"] = entry.get("chemistry")
        if entry.get("source_file") not in (None, "", [], {}):
            tile_row["source_file"] = entry.get("source_file")
        if entry.get("source_row") not in (None, "", [], {}):
            tile_row["source_row"] = entry.get("source_row")
        if chrom:
            tile_row["Chrom"] = chrom
        if start is not None:
            tile_row["Start"] = max(0, int(start) - 1)
        if end is not None:
            tile_row["End"] = int(end)
        if entry.get("strand") not in (None, "", [], {}):
            tile_row["Strand"] = entry.get("strand")
        if entry.get("phastcons") is not None:
            tile_row["Phastcon"] = entry.get("phastcons")
        if entry.get("phylop") is not None:
            tile_row["PhyloP"] = entry.get("phylop")
        tile_rows.append(tile_row)
        row_by_index[idx] = entry
    return tile_rows, row_by_index


def _write_provided_aso_tiles_json(
    *,
    output_dir: Path,
    tile_rows: List[Dict[str, Any]],
) -> Path:
    columns: Dict[str, str] = {
        "id": "string",
        "Name": "string",
        "name": "string",
        "provided_row_index": "integer",
        "provided_input_sequence": "string",
        "Sequence": "string",
        "off_target_query_role": "string",
        "GC": "number",
        "source": "string",
        "mapping_status": "string",
        "mapping_scope": "string",
        "transcript_id": "string",
        "isoform_label": "string",
        "Chemistry": "string",
        "source_file": "string",
        "source_row": "integer",
        "Chrom": "string",
        "Start": "integer",
        "End": "integer",
        "Strand": "string",
        "Phastcon": "number",
        "PhyloP": "number",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "provided_aso_scoring_tiles.json"
    payload = {
        "schema": {
            "table": "provided_aso_scoring_tiles",
            "primary_key": "id",
            "columns": columns,
            "notes": "Synthetic tile table built from user-provided ASOs for generic scoring stages.",
        },
        "rows": tile_rows,
    }
    write_tile_table(path, payload)
    return path


def _enrich_exact_off_target_bins_for_tiles(tiles_json_path: str, count_scope=None) -> Dict[str, Any]:
    from ..mismatch_screening import annotate_mismatch_bins, reference_incomplete_reasons
    path = Path(str(tiles_json_path or ""))
    if not path.exists():
        return {"status": "not_run", "error": "tiles_json_missing"}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"status": "error", "error": f"tiles_json_read_failed:{exc}"}
    rows = payload.get("rows") if isinstance(payload, dict) else []
    if not isinstance(rows, list):
        return {"status": "error", "error": "tiles_json_rows_invalid"}
    updated = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        gene_ids = task_dependencies._normalize_text_list(row.get("Off_target_gene_ids") or row.get("off_target_gene_ids"))
        gene_names = task_dependencies._normalize_text_list(row.get("Off_target_genes") or row.get("off_target_genes"))
        gene_count = _optional_int(row.get("off_target_gene_count"))
        junction = (count_scope or {}).get("junction_search_summary") or {}
        reasons = list(row.get("off_target_incomplete_reasons") or [])
        reasons.extend(reference_incomplete_reasons(junction, row.get("Sequence"), row.get("off_target_reference_coverage")))
        if row.get("off_target_mapping_capped"):
            reasons.append("alignment_limit_exceeded")
        if row.get("off_target_unclassified_alignments"):
            reasons.append("alignment_assignment_incomplete")
        if not reasons and row.get("off_target_count_status") in {"incomplete", "unavailable", "not_run"}:
            reasons.append("search_incomplete")
        reasons = list(dict.fromkeys(reasons))
        row["off_target_incomplete_reasons"] = reasons
        incomplete = bool(reasons)
        budget = (count_scope or {}).get("mismatch_budget", 0)
        if budget:
            annotate_mismatch_bins(row, budget, incomplete)
            row["off_target_query_sequence"] = row.get("Sequence")
            row["off_target_count_scope"] = deepcopy(count_scope)
            updated += 1
            continue
        if gene_count is not None or "off_target_observed_gene_count" not in row:
            row["off_target_observed_gene_count"] = gene_count
        row["off_target_count_status"] = "incomplete" if incomplete else "complete_within_declared_scope" if gene_count is not None else "unavailable"
        row["off_target_search_status"] = "incomplete" if incomplete else "complete" if gene_count is not None else "unavailable"
        if incomplete:
            gene_count = None
            row["off_target_gene_count"] = None
            row["Times_mapped_off_target_genes"] = None
        row["Off_target_exact_count"] = gene_count
        row["off_target_exact_count_unit"] = "genes"
        row["Off_target_total_upto_mismatch_count"] = gene_count
        row["Off_target_mismatch_budget"] = 0
        row["Off_target_weighted_risk_score"] = float(gene_count) if gene_count is not None else None
        row["Off_target_0mm_gene_ids"] = gene_ids
        row["Off_target_0mm_genes"] = gene_names
        row["Off_target_gene_ids_by_mismatch"] = {"0mm": gene_ids, "1mm": None, "2mm": None, "3mm": None}
        row["Off_target_genes_by_mismatch"] = {"0mm": gene_names, "1mm": None, "2mm": None, "3mm": None}
        row["off_target_query_sequence"] = row.get("Sequence")
        row.setdefault("off_target_query_role", "Mapped transcript-oriented target site when available; otherwise the supplied sequence as received. Genomic matching tests both strands; junction interpretation is conditional on the recorded query's role.")
        if count_scope:
            row["off_target_count_scope"] = deepcopy(count_scope)
        updated += 1
    schema = payload.setdefault("schema", {})
    columns = schema.setdefault("columns", {})
    if isinstance(columns, dict):
        columns["Off_target_exact_count"] = "number"
        columns["Off_target_total_upto_mismatch_count"] = "number"
        columns["Off_target_mismatch_budget"] = "number"
        columns["Off_target_weighted_risk_score"] = "number"
        columns["Off_target_0mm_gene_ids"] = "string"
        columns["Off_target_0mm_genes"] = "string"
        columns["Off_target_gene_ids_by_mismatch"] = "object"
        columns["Off_target_genes_by_mismatch"] = "object"
        columns["off_target_count_scope"] = "object"
        columns["off_target_count_status"] = "string"
        columns["off_target_query_sequence"] = "string"
        columns["off_target_query_role"] = "string"
        columns["off_target_observed_gene_count"] = "number"
        for mm in (1, 2, 3):
            columns[f"Off_target_{mm}mm_count"] = "number"
    try:
        write_tile_table(path, payload)
    except Exception as exc:
        return {"status": "error", "error": f"tiles_json_write_failed:{exc}"}
    return {"status": "complete", "updated_rows": updated}


def _merge_scored_tiles_into_provided_asos(
    rows: List[Dict[str, Any]],
    scored_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    by_index: Dict[int, Dict[str, Any]] = {}
    for scored in scored_rows:
        if not isinstance(scored, dict):
            continue
        idx = _optional_int(scored.get("provided_row_index"))
        if idx is None:
            continue
        by_index[int(idx)] = scored

    merged = 0
    ranked = 0
    off_target_scored = 0
    uniqueness_scored = 0
    for idx, entry in enumerate(rows):
        if not isinstance(entry, dict):
            continue
        scored = by_index.get(idx)
        if not scored:
            continue
        for field in _PROVIDED_ASO_SCORED_TILE_FIELDS:
            if (scored.get(field) not in (None, "", [], {}) or
                    (field in {"off_target_incomplete_reasons", "off_target_reference_coverage"}
                     or field.startswith(('isoform_', 'target_isoform_', 'target_group_', 'beneficial_isoform_',
                                          'pathogenic_isoform_', 'other_isoform_', 'unclassified_isoform_'))) and field in scored):
                entry[field] = deepcopy(scored[field])
        if scored.get("off_target_count_status") in {"incomplete", "unavailable", "not_run"}:
            for field in ("off_target_gene_count", "Off_target_exact_count", "Times_mapped_off_target_genes",
                          "Off_target_total_upto_mismatch_count", "Off_target_weighted_risk_score",
                          "Off_target_1mm_count", "Off_target_2mm_count", "Off_target_3mm_count"):
                entry[field] = None
        if scored.get("off_target_gene_count") is not None or scored.get("Off_target_exact_count") is not None:
            off_target_scored += 1
        if scored.get("isoform_uniqueness_score") is not None or scored.get("isoform_uniqueness_count") is not None:
            uniqueness_scored += 1
        if scored.get("selection_rank") is not None:
            ranked += 1
        stage_results = entry.get("stage_results") if isinstance(entry.get("stage_results"), dict) else {}
        if scored.get("off_target_gene_count") is not None or scored.get("Off_target_exact_count") is not None:
            stage_results["off_target_mapping"] = {
                "status": "pass",
                "reason_code": "provided_aso_scoped_offtarget",
                "method": "ungapped_genome_exon_junction_mapping",
                "mismatch_budget": scored.get("Off_target_mismatch_budget", 0),
            }
        elif scored.get("off_target_count_status") == "not_run":
            stage_results["off_target_mapping"] = {
                "status": "not_run", "reason_code": "excluded_by_task_scope"}
        elif scored.get("off_target_count_status") in {"incomplete", "unavailable"}:
            stage_results["off_target_mapping"] = {"status": scored["off_target_count_status"],
                "reason_code": "count_search_incomplete_or_unavailable", "method": "ungapped_genome_exon_junction_mapping"}
        if scored.get("isoform_uniqueness_score") is not None or scored.get("isoform_uniqueness_count") is not None:
            stage_results["uniqueness_scoring"] = {
                "status": "pass",
                "reason_code": "provided_aso_isoform_uniqueness",
            }
        if scored.get('isoform_ranking_status') in {'unresolved_group_sequence_and_risk_only', 'sequence_matches_unavailable'}:
            stage_results['uniqueness_scoring'] = {
                'status': 'unavailable', 'reason_code': scored['isoform_ranking_status']}
        elif scored.get('isoform_ranking_status') == 'group_selectivity_lower_bound':
            stage_results['uniqueness_scoring']['reason_code'] = 'provided_aso_group_selectivity_lower_bound'
        if scored.get("selection_rank") is not None:
            stage_results["ranking"] = {
                "status": "pass",
                "reason_code": "provided_aso_selection_rank",
                "method": "lexicographic_required_evidence_then_offtarget_then_uniqueness_then_sequence_proxies",
            }
        entry["stage_results"] = stage_results
        merged += 1
    return {
        "merged_rows": merged,
        "off_target_scored_rows": off_target_scored,
        "uniqueness_scored_rows": uniqueness_scored,
        "ranked_rows": ranked,
    }


def _splice_summary_from_scored_row(scored_row: Dict[str, Any]) -> Dict[str, Any]:
    """Keep each prediction under its recorded metric and reference identity.

    Primary/selected deltas can describe an individual donor or acceptor. They
    are not substitutes for an absent paired exon-inclusion proxy. Preserve
    the per-site records so report composition can resolve that distinction.
    """
    from ..splice_prediction_records import METHOD_FIELDS
    summary: Dict[str, Any] = {
        "delta_inclusion_deletion": scored_row.get("delta_inclusion_deletion"),
        "delta_inclusion_replacement": scored_row.get("delta_inclusion_replacement"),
        "delta_names": scored_row.get("delta_names"),
        "delta_deletion": scored_row.get("delta_deletion"),
        "delta_replacement": scored_row.get("delta_replacement"),
        "shared_context_label": scored_row.get("shared_context_label"),
        "shared_context_delta": scored_row.get("shared_context_delta"),
    }
    for key in (
        *METHOD_FIELDS,
        "supplied_variant_overlap",
        "population_variant_screen",
        "splice_site_deltas",
        "primary_label",
        "primary_direction",
        "primary_delta_deletion",
        "primary_delta_replacement",
        "selected_label",
        "selected_direction",
        "selected_site_kind",
        "selected_site_position",
        "selected_delta_deletion",
        "selected_delta_replacement",
        "splice_eval_status",
        "splice_eval_skip_reason",
        "nearest_splice_site_distance_bp",
        "nearest_splice_site_kind",
        "nearest_splice_site_position",
        "nearest_splice_site_label",
        "nearest_splice_site_exon_index",
        "nearest_splice_site_isoform_label",
        "aso_mid",
        "aso_start",
        "aso_end",
    ):
        if scored_row.get(key) not in (None, "", [], {}):
            summary[key] = deepcopy(scored_row[key])
    return summary


def _splice_stage_from_scored_row(scored_row: Dict[str, Any]) -> Dict[str, Any]:
    status = str(scored_row.get("splice_eval_status") or "").strip().lower()
    if status.startswith("skipped"):
        stage: Dict[str, Any] = {
            "status": "skipped",
            "reason_code": status,
        }
        reason = str(scored_row.get("splice_eval_skip_reason") or "").strip()
        if reason:
            stage["details"] = reason
        return stage
    if status in {"failed", "error"}:
        return {"status": "fail", "reason_code": status}
    from ..splice_coverage import recorded_delta
    if recorded_delta(scored_row):
        return {"status": "pass", "reason_code": "splice_eval_scored"}
    return {"status": "not_run"}


def _scope_splice_proxy_ranks(rows):
    for row in rows:
        for old, new in (("selection_rank", "knockdown_proxy_rank"), ("selection_score_components", "knockdown_proxy_score_components")):
            if old in row:
                row[new] = row.pop(old)
        row["ranking_scope"] = "knockdown_proxy_only; not a splice efficacy ranking"


def _score_provided_asos_with_existing_pipeline(
    *,
    rows: List[Dict[str, Any]],
    eval_goal: Dict[str, Any],
    cdna_map: Dict[str, str],
    iso_label: Optional[str],
    runtime: Any,
    run_dir: str,
    task_id: str,
    splice_related: bool = False,
    reference_transcript_id: Optional[str] = None,
) -> Dict[str, Any]:
    scoring_summary: Dict[str, Any] = {
        "status": "not_run",
        "method": "provided_sequence_measurements_with_chemistry_scoped_ranking",
        "notes": [
            "Sequences are scored using their mapped transcript-oriented target-site sequence when available.",
            "Gene-screening counts combine exon-contained genomic matches and adjacent annotated junction matches at the recorded substitution budget under off_target_count_scope. The entire target gene is excluded. Higher mismatch budgets, indels and intronic-only selectivity are not established; this is not a genome-wide binding count.",
        ],
    }
    if not rows:
        scoring_summary["reason"] = "no_rows"
        return scoring_summary

    output_dir = task_results._task_output_dir(run_dir, task_id) / "provided_aso_scoring"
    tile_rows, _row_lookup = _build_provided_aso_scoring_tiles(rows)
    if not tile_rows:
        scoring_summary["reason"] = "no_scoring_sequences"
        return scoring_summary
    screen_off_targets = eval_goal.get("off_target_screening") != "disabled"
    if not screen_off_targets:
        scoring_summary["notes"] = [
            "External off-target gene screening is excluded by this task's explicit scope. "
            "Unsearched counts are unknown, not zero; requested reference matching is separate."
        ]
        for row in tile_rows:
            row["off_target_count_status"] = "not_run"
            for field in ("off_target_gene_count", "Off_target_exact_count", "Times_mapped_off_target_genes",
                          "Off_target_total_upto_mismatch_count", "Off_target_weighted_risk_score",
                          "Off_target_1mm_count", "Off_target_2mm_count", "Off_target_3mm_count"):
                row[field] = None
    try:
        annotate_rnafold = getattr(runtime, "_annotate_tile_rows_with_rnafold", None)
        if callable(annotate_rnafold):
            scoring_summary["rnafold_annotation"] = {"annotated_rows": annotate_rnafold(tile_rows)}
    except Exception as exc:
        scoring_summary["rnafold_annotation"] = {"error": f"rnafold_failed:{exc}"}

    tiles_path = _write_provided_aso_tiles_json(output_dir=output_dir, tile_rows=tile_rows)
    scoring_summary["tiles_json_path"] = str(tiles_path)
    scoring_summary["row_count"] = len(tile_rows)

    gene_resolution = (_maybe_resolve_eval_gene_id(eval_goal, runtime) if screen_off_targets else
                       {"status": "not_run", "reason": "excluded_by_task_scope"})
    scoring_summary["gene_resolution"] = gene_resolution

    parameter_constraints = eval_goal.get("constraints") if isinstance(eval_goal.get("constraints"), dict) else None
    off_target_summary: Optional[Dict[str, Any]] = None
    annotate_off_targets = getattr(runtime, "_annotate_gapmer_off_targets", None)
    if not screen_off_targets:
        off_target_summary = {"status": "not_run", "reason": "excluded_by_task_scope"}
    elif callable(annotate_off_targets):
        try:
            off_target_summary = annotate_off_targets(str(tiles_path), eval_goal, parameter_constraints)
        except Exception as exc:
            off_target_summary = {"error": f"off_target_annotation_failed:{exc}"}
    else:
        off_target_summary = {"error": "runtime_off_target_annotator_missing"}
    if isinstance(off_target_summary, dict):
        scoring_summary["off_target_mapping"] = off_target_summary
        if screen_off_targets and not off_target_summary.get("error"):
            count_scope = runtime_services.exact_gene_count_scope(
                runtime_services.get_species_config(normalize_species(eval_goal.get("species"))),
                eval_goal.get("gene_id"), off_target_summary,
            )
            scoring_summary["off_target_count_scope"] = count_scope
            scoring_summary["exact_off_target_bins"] = _enrich_exact_off_target_bins_for_tiles(str(tiles_path), count_scope)

    expression_summary: Optional[Dict[str, Any]] = None
    if not screen_off_targets:
        expression_summary = {"status": "not_run", "reason": "off_target_screening_not_run"}
    elif isinstance(off_target_summary, dict) and not off_target_summary.get("error") and int(off_target_summary.get("rows_with_hits") or 0) > 0:
        try:
            expression_summary = runtime_services.annotate_off_target_expression(
                initial_filter_json_path=str(tiles_path),
                structured_goal_json=json.dumps(eval_goal, ensure_ascii=False),
            )
        except ProviderInterruption:
            raise
        except Exception as exc:
            expression_summary = {"error": f"off_target_expression_failed: {type(exc).__name__}"}
    elif isinstance(off_target_summary, dict) and not off_target_summary.get("error"):
        expression_summary = {"status": "not_run", "reason": "no_off_target_hits_within_recorded_scope"}
    if isinstance(expression_summary, dict):
        scoring_summary["off_target_expression"] = expression_summary

    scored_path = str(tiles_path)
    lengths = sorted(
        {
            int(len(str(row.get("Sequence") or "")))
            for row in tile_rows
            if isinstance(row, dict) and str(row.get("Sequence") or "")
        }
    )
    build_kmer_index = getattr(runtime, "_build_gapmer_kmer_index_by_len", None)
    annotate_uniqueness = getattr(runtime, "_annotate_gapmer_uniqueness", None)
    if callable(build_kmer_index) and callable(annotate_uniqueness) and isinstance(cdna_map, dict) and cdna_map and lengths:
        try:
            kmer_index_by_len = build_kmer_index(cdna_map, lengths)
            uniqueness_context = {}
            resolve_uniqueness_context = getattr(runtime, "_resolve_gapmer_uniqueness_context", None)
            if callable(resolve_uniqueness_context):
                uniqueness_context = resolve_uniqueness_context(eval_goal, iso_label) or {}
            target_label_for_uniqueness = uniqueness_context.get("target_label") if isinstance(uniqueness_context, dict) else iso_label
            if isinstance(uniqueness_context, dict):
                scoring_summary["isoform_uniqueness_context"] = {
                    "mode": uniqueness_context.get("mode"),
                    "target_label": target_label_for_uniqueness,
                    "beneficial_labels": uniqueness_context.get("beneficial_labels") or [],
                    "pathogenic_labels": uniqueness_context.get("pathogenic_labels") or [],
                }
            uniq_path = annotate_uniqueness(
                str(tiles_path),
                kmer_index_by_len,
                target_label_for_uniqueness,
                total_isoforms=len(cdna_map),
                beneficial_isoform_labels=(
                    uniqueness_context.get("beneficial_labels") if isinstance(uniqueness_context, dict) else None
                ),
                pathogenic_isoform_labels=(
                    uniqueness_context.get("pathogenic_labels") if isinstance(uniqueness_context, dict) else None
                ),
                output_name="provided_aso_scored_uniqueness.json",
                transcript_catalog={label: (eval_goal.get('all_transcripts_full') or {}).get(label)
                                    or (eval_goal.get('isoform_transcripts') or {}).get(label) or {}
                                    for label in cdna_map},
                resolved_transcripts=eval_goal.get('isoform_transcripts') or {},
                structured_goal=eval_goal,
            )
            if uniq_path:
                scored_path = str(uniq_path)
                scoring_summary["isoform_uniqueness"] = {
                    "status": "complete",
                    "scored_tiles_path": scored_path,
                    "target_label": target_label_for_uniqueness,
                    "mode": uniqueness_context.get("mode") if isinstance(uniqueness_context, dict) else None,
                    "isoform_count": len(cdna_map),
                }
            else:
                scoring_summary["isoform_uniqueness"] = {"error": "uniqueness_output_missing"}
        except Exception as exc:
            scoring_summary["isoform_uniqueness"] = {"error": f"uniqueness_failed:{exc}"}
    else:
        scoring_summary["isoform_uniqueness"] = {
            "status": "not_run",
            "reason": "cdna_kmer_context_or_runtime_annotator_missing",
        }

    from ..provided_aso_ranking import evaluation_ranking_policy, suppress_incomparable_ranks
    ranking_policy = evaluation_ranking_policy(rows)
    scoring_summary["ranking_policy"] = ranking_policy
    ranker = getattr(runtime, "_annotate_gapmer_selection_ranks", None)
    if ranking_policy["allow_shared_ranking"] and callable(ranker) and scored_path:
        try:
            scoring_summary["selection_ranking"] = ranker(scored_path)
        except Exception as exc:
            scoring_summary["selection_ranking"] = {"error": f"selection_ranking_failed:{exc}"}

    try:
        scored_payload = json.loads(Path(scored_path).read_text(encoding="utf-8"))
        scored_rows = scored_payload.get("rows") if isinstance(scored_payload, dict) else []
    except Exception as exc:
        scoring_summary["merge"] = {"error": f"scored_tiles_read_failed:{exc}"}
        return scoring_summary
    if not isinstance(scored_rows, list):
        scoring_summary["merge"] = {"error": "scored_tiles_rows_invalid"}
        return scoring_summary
    if not splice_related and ranking_policy["allow_shared_ranking"]:
        from ..provided_aso_ranking import rank_scored_provided_rows
        old_ranking = scoring_summary.get("selection_ranking")
        binding_ranking = rank_scored_provided_rows(
            scored_rows, rows, str(reference_transcript_id or ""))
        if binding_ranking.get("status") == "complete":
            binding_ranking["secondary_generic_ranking"] = old_ranking
            scoring_summary["selection_ranking"] = binding_ranking
            Path(scored_path).write_text(
                json.dumps(scored_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if not ranking_policy["allow_shared_ranking"]:
        for path in output_dir.glob("provided_aso*.json"):
            artifact = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(artifact, dict) or not isinstance(artifact.get("rows"), list):
                continue
            suppress_incomparable_ranks(artifact["rows"], ranking_policy)
            columns = (artifact.get("schema") or {}).get("columns", artifact.get("columns"))
            if isinstance(columns, dict):
                for key in ("selection_rank", "knockdown_proxy_rank"):
                    columns.pop(key, None)
                columns.update(ranking_scope="string", ranking_status="string")
            path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
        suppress_incomparable_ranks(scored_rows, ranking_policy)
        suppress_incomparable_ranks(rows, ranking_policy)
        scoring_summary["selection_ranking"] = {"status": "not_run", "reason": ranking_policy["reason"]}
        scoring_summary["selection_ranking_scope"] = ranking_policy["scope"]
    elif splice_related:
        for path in output_dir.glob("provided_aso*.json"):
            artifact = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(artifact, dict) or not isinstance(artifact.get("rows"), list):
                continue
            _scope_splice_proxy_ranks(artifact["rows"])
            columns = artifact.get("columns")
            if isinstance(columns, dict):
                for old, new in (("selection_rank", "knockdown_proxy_rank"), ("selection_score_components", "knockdown_proxy_score_components")):
                    if old in columns:
                        columns[new] = columns.pop(old)
            path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
        _scope_splice_proxy_ranks(scored_rows)
        _scope_splice_proxy_ranks(rows)
        scoring_summary["selection_ranking_scope"] = "knockdown_proxy_only; task-specific splice assessment is in model_assessment"
    scoring_summary["merge"] = _merge_scored_tiles_into_provided_asos(rows, scored_rows)
    scoring_summary["scored_tiles_path"] = scored_path
    scoring_summary["status"] = "complete"
    return scoring_summary


def _generated_evaluation_inputs(state: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    """Bind a downstream evaluation to its declared design outputs, in ASO orientation."""
    tasks = {str(task.get("task_id")): task for task in task_results._task_graph_tasks(state)}
    task = tasks.get(task_id) or {}
    dependencies = set(task_dependencies._task_depends_on(task))
    envelope = state.get("request_envelope") or {}
    for edge in envelope.get("task_dependencies") or []:
        if edge.get("downstream_task_id") == task_id:
            dependencies.add(edge.get("upstream_task_id"))
    rows = []
    for upstream in sorted(dependencies):
        if (tasks.get(upstream) or {}).get("task_type") != "design_new_asos":
            continue
        path = set_comparison._generated_aso_set_path_for_task(state, upstream)
        if path is None:
            return {"error": "upstream_design_candidates_unavailable", "source_task_id": upstream}
        source_rows = set_comparison._load_generated_aso_set_rows(path)
        if not source_rows:
            return {"error": "upstream_design_candidates_empty", "source_task_id": upstream}
        for index, row in enumerate(source_rows, 1):
            identity = generated_sequence_fields(row)
            molecule = identity.get("synthesized_antisense_sequence")
            if not molecule:
                return {"error": "upstream_candidate_synthesis_identity_unresolved", "source_task_id": upstream,
                        "source_file": str(path), "source_row": index}
            annotations = row.get("source_annotations") or {}
            rows.append({"name": f"{upstream}_{index}", "sequence": molecule,
                         "chemistry": row.get("chemistry") or row.get("IDT") or annotations.get("IDT") or annotations.get("chemistry_idt"),
                         "source_task_id": upstream, "source_file": str(path), "source_row": index,
                         "source_sequence_identity": identity})
    return {"rows": rows}
