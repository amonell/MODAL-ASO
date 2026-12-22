"""Read genomic annotations and reconcile off-target records."""

import gzip
import json
import os
import pickle
import subprocess
from Bio.Seq import Seq
from functools import lru_cache
from pathlib import Path
from pyfaidx import Fasta
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    catalog as reference_sequences, exports as report_exports, motifs as motif_rules, services,
    strategy as strategy_rules,
)
from .normalization import _coerce_positive_int
from aso_agents.parameter_constraints import _word_to_int
from aso_agents.species_config import normalize_species
from aso_agents.tile_table import write_tile_table


_GTF_EXON_BIN_SIZE = 10000
_GTF_EXON_CACHE_VERSION = 1
_GTF_TRANSCRIPT_CACHE_VERSION = 2


def _parse_gtf_attributes(attr_text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for chunk in (attr_text or "").strip().split(";"):
        item = chunk.strip()
        if not item:
            continue
        if " " not in item:
            key = item
            val = ""
        else:
            key, val = item.split(" ", 1)
            val = val.strip().strip('"')
        if key:
            out[key] = val
    return out


def _gtf_cache_dir() -> Path:
    from aso_agents.paths import cache_root
    cache_dir = cache_root() / "annotation"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _build_gtf_exon_bins(
    gtf_path: Path,
    bin_size: int = _GTF_EXON_BIN_SIZE,
) -> Dict[str, Any]:
    chrom_bins: Dict[str, Dict[int, List[Tuple[int, int, str, str, str, str]]]] = {}
    transcript_gene_map: Dict[str, Dict[str, str]] = {}
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    with opener(gtf_path, "rt", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            feature = parts[2]
            if feature != "exon":
                continue
            chrom = parts[0]
            try:
                start = int(parts[3])
                end = int(parts[4])
            except Exception:
                continue
            strand = parts[6] if len(parts) > 6 else "."
            attrs = _parse_gtf_attributes(parts[8])
            transcript_id_raw = attrs.get("transcript_id")
            gene_id_raw = attrs.get("gene_id")
            if not transcript_id_raw or not gene_id_raw:
                continue
            transcript_id = reference_sequences._strip_ensembl_version(transcript_id_raw)
            gene_id = reference_sequences._strip_ensembl_version(gene_id_raw)
            gene_name = attrs.get("gene_name") or attrs.get("gene") or gene_id
            if not transcript_id or not gene_id:
                continue
            transcript_gene_map.setdefault(
                transcript_id,
                {
                    "gene_id": gene_id,
                    "gene_name": gene_name,
                    "strand": strand,
                },
            )
            start0 = max(0, start - 1)
            end0 = max(start0 + 1, end)
            bin_start = start0 // bin_size
            bin_end = (end0 - 1) // bin_size
            chrom_bins.setdefault(chrom, {})
            exon_tuple = (start0, end0, transcript_id, gene_id, gene_name, strand)
            for b in range(bin_start, bin_end + 1):
                chrom_bins[chrom].setdefault(b, []).append(exon_tuple)
    return {
        "bin_size": bin_size,
        "chrom_bins": chrom_bins,
        "transcript_gene_map": transcript_gene_map,
    }


def _build_gtf_transcript_exons(gtf_path: Path) -> Dict[str, Any]:
    transcripts: Dict[str, Dict[str, Any]] = {}
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    with opener(gtf_path, "rt", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            feature = parts[2]
            if feature != "exon":
                continue
            chrom = parts[0]
            try:
                start = int(parts[3])
                end = int(parts[4])
            except Exception:
                continue
            strand = parts[6] if len(parts) > 6 else "."
            attrs = _parse_gtf_attributes(parts[8])
            transcript_id_raw = attrs.get("transcript_id")
            gene_id_raw = attrs.get("gene_id")
            if not transcript_id_raw or not gene_id_raw:
                continue
            transcript_id = reference_sequences._strip_ensembl_version(transcript_id_raw)
            gene_id = reference_sequences._strip_ensembl_version(gene_id_raw)
            gene_name = attrs.get("gene_name") or attrs.get("gene") or gene_id
            if not transcript_id or not gene_id:
                continue
            entry = transcripts.setdefault(
                transcript_id,
                {
                    "chrom": chrom,
                    "strand": strand,
                    "gene_id": gene_id,
                    "gene_name": gene_name,
                    "transcript_id_version": transcript_id_raw,
                    "gene_id_version": gene_id_raw,
                    "exons": [],
                },
            )
            if not entry.get("chrom"):
                entry["chrom"] = chrom
            if not entry.get("strand"):
                entry["strand"] = strand
            start0 = max(0, start - 1)
            end0 = max(start0 + 1, end)
            entry["exons"].append((start0, end0))
    return {"transcripts": transcripts}


def _load_gtf_transcript_exons(species_key: str) -> Optional[Dict[str, Any]]:
    species_cfg = services.get_species_config(species_key)
    gtf_path = Path(species_cfg.gtf_path)
    if not gtf_path.exists():
        return None
    cache_path = _gtf_cache_dir() / f"gtf_transcripts_{species_key}.pkl"
    gtf_mtime = gtf_path.stat().st_mtime
    if cache_path.exists():
        try:
            with open(cache_path, "rb") as handle:
                cached = pickle.load(handle)
            if (
                isinstance(cached, dict)
                and cached.get("gtf_mtime") == gtf_mtime
                and cached.get("version") == _GTF_TRANSCRIPT_CACHE_VERSION
                and isinstance(cached.get("payload"), dict)
            ):
                return cached["payload"]
        except Exception:
            pass
    payload = _build_gtf_transcript_exons(gtf_path)
    try:
        with open(cache_path, "wb") as handle:
            pickle.dump(
                {
                    "version": _GTF_TRANSCRIPT_CACHE_VERSION,
                    "gtf_mtime": gtf_mtime,
                    "payload": payload,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
    except Exception:
        pass
    return payload


def _load_gtf_exon_bins(species_key: str) -> Optional[Dict[str, Any]]:
    species_cfg = services.get_species_config(species_key)
    gtf_path = Path(species_cfg.gtf_path)
    if not gtf_path.exists():
        return None
    cache_path = _gtf_cache_dir() / f"gtf_exon_bins_{species_key}.pkl"
    gtf_mtime = gtf_path.stat().st_mtime
    if cache_path.exists():
        try:
            with open(cache_path, "rb") as handle:
                cached = pickle.load(handle)
            if (
                isinstance(cached, dict)
                and cached.get("gtf_mtime") == gtf_mtime
                and cached.get("version") == _GTF_EXON_CACHE_VERSION
                and isinstance(cached.get("payload"), dict)
            ):
                return cached["payload"]
        except Exception:
            pass
    payload = _build_gtf_exon_bins(gtf_path, bin_size=_GTF_EXON_BIN_SIZE)
    try:
        with open(cache_path, "wb") as handle:
            pickle.dump(
                {
                    "version": _GTF_EXON_CACHE_VERSION,
                    "gtf_mtime": gtf_mtime,
                    "payload": payload,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
    except Exception:
        pass
    return payload


def _build_gapmer_kmer_index_by_len(cdna_map: Dict[str, str], lengths: List[int]) -> Dict[int, Dict[str, Set[str]]]:
    """Index kmers across isoforms, keyed by k-mer length."""
    out: Dict[int, Dict[str, Set[str]]] = {}
    lengths_unique = sorted({l for l in lengths if isinstance(l, int) and l > 0})
    if not lengths_unique:
        return out
    for iso_label, seq in cdna_map.items():
        if not seq:
            continue
        for k in lengths_unique:
            if len(seq) < k:
                continue
            index = out.setdefault(k, {})
            for i in range(len(seq) - k + 1):
                kmer = seq[i : i + k]
                if not kmer:
                    continue
                index.setdefault(kmer, set()).add(iso_label)
    return out


def _resolve_chrom_bins(
    chrom_bins: Dict[str, Dict[int, List[Tuple[int, int, str, str, str, str]]]],
    chrom: str,
) -> Optional[Dict[int, List[Tuple[int, int, str, str, str, str]]]]:
    if chrom in chrom_bins:
        return chrom_bins[chrom]
    if chrom.startswith("chr"):
        alt = chrom[3:]
    else:
        alt = f"chr{chrom}"
    return chrom_bins.get(alt)


def _fetch_genome_slice(
    genome: Fasta,
    chrom: str,
    start0: int,
    end0: int,
) -> Optional[str]:
    if start0 < 0 or end0 <= start0:
        return None
    try:
        return str(genome[chrom][start0:end0]).upper()
    except Exception:
        pass
    short, pref = motif_rules._normalize_chromosome_label(chrom)
    for alt in (pref, short):
        if not alt:
            continue
        try:
            return str(genome[alt][start0:end0]).upper()
        except Exception:
            continue
    return None


def _collect_junction_off_targets(
    sequences: List[str],
    species_key: str,
    target_gene_id: Optional[str],
    max_mismatches: int = 0,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    from aso_agents.mismatch_screening import MismatchQueryIndex, empty_hits, add_hit
    from aso_agents.reference_gap_recovery import load_transcript_sequences, recover_exons
    unique_seqs = sorted({seq.upper() for seq in sequences if isinstance(seq, str) and seq})
    lengths = sorted({len(seq) for seq in unique_seqs if len(seq) > 1})
    summary: Dict[str, Any] = {
        "queries": len(unique_seqs), "lengths": lengths, "mismatch_budget": max_mismatches,
        "junctions_scanned": 0, "matched_queries": 0, "matched_transcripts": 0,
        "recovered_exon_windows": 0,
    }
    if not unique_seqs or not lengths:
        return {}, {**summary, "error": "junction_no_sequences"}
    query_index = MismatchQueryIndex(unique_seqs, max_mismatches)
    genome = strategy_rules._load_genome_fasta(species_key)
    if not genome:
        return {}, {**summary, "error": "junction_genome_missing"}
    hits = {seq: empty_hits(max_mismatches) for seq in unique_seqs}
    coverage = {seq: {"version": 1, "query": seq, "mismatch_budget": max_mismatches,
                      "checked": False, "unresolved_possible_matches": 0, "unresolved_genes": []}
                for seq in unique_seqs}

    @lru_cache(maxsize=65536)
    def exon_sequence(chrom, start, end, strand):
        sequence = _fetch_genome_slice(genome, chrom, start, end) or ""
        if len(sequence) != end - start:
            return ""
        return str(Seq(sequence).reverse_complement()) if strand in {"-", "-1"} else sequence

    @lru_cache(maxsize=65536)
    def matches(sequence):
        return query_index.matches(sequence)

    @lru_cache(maxsize=1024)
    def possible_matches(sequence):
        return query_index.possible_matches(sequence)

    def screen_window(sequence, tx_id, entry):
        gene_id = reference_sequences._strip_ensembl_version(entry["gene_id"])
        gene_name = entry.get("gene_name") or gene_id
        if sequence.strip("ACGT"):
            summary["skipped_ambiguous_windows"] = summary.get("skipped_ambiguous_windows", 0) + 1
            for query, _ in possible_matches(sequence):
                evidence = coverage[query]
                evidence["unresolved_possible_matches"] += 1
                if gene_id not in evidence["unresolved_genes"] and len(evidence["unresolved_genes"]) < 20:
                    evidence["unresolved_genes"].append(gene_id)
            return
        for query, mismatches in matches(sequence):
            add_hit(hits[query], tx_id, gene_id, str(gene_name), mismatches)
            summary["matched_transcripts"] += 1

    def screen_junctions(exon_sequences, tx_id, entry):
        for left, right in zip(exon_sequences, exon_sequences[1:]):
            summary["junctions_scanned"] += 1
            for length in lengths:
                for k in range(max(1, length - len(right)), min(len(left), length - 1) + 1):
                    screen_window(left[-k:] + right[:length - k], tx_id, entry)

    try:
        payload = _load_gtf_transcript_exons(species_key)
        transcripts = payload.get("transcripts") if isinstance(payload, dict) else None
        if not transcripts:
            return {}, {**summary, "error": "junction_gtf_missing"}
        deferred = {}
        for tx_id, entry in transcripts.items():
            if not isinstance(entry, dict) or not entry.get("exons"):
                continue
            gene_id = reference_sequences._strip_ensembl_version(entry.get("gene_id") or "")
            if target_gene_id and gene_id == target_gene_id:
                continue
            if not gene_id or not entry.get("chrom"):
                summary["error"] = "transcript_annotation_incomplete"
                continue
            strand = str(entry.get("strand"))
            if strand not in {"+", "-", "1", "-1"}:
                summary["skipped_unresolved_strand"] = summary.get("skipped_unresolved_strand", 0) + 1
                continue
            exons = sorted(entry["exons"], key=lambda exon: exon[0], reverse=strand in {"-", "-1"})
            exon_sequences = [exon_sequence(entry["chrom"], int(start), int(end), strand) for start, end in exons]
            if any(not sequence or sequence.strip("ACGT") for sequence in exon_sequences):
                deferred[tx_id] = (entry, exons, exon_sequences)
            else:
                screen_junctions(exon_sequences, tx_id, entry)

        if deferred:
            summary["transcripts_with_reference_gaps"] = len(deferred)
            try:
                recovered, reference = load_transcript_sequences(species_key, {tx: data[0] for tx, data in deferred.items()})
                summary["supplemental_transcript_reference"] = reference
            except Exception as exc:
                recovered = {}
                summary["transcript_recovery_error"] = str(exc)[:500]
            recovery_failures = []
            for tx_id, (entry, exons, originals) in deferred.items():
                exon_lengths = [end - start for start, end in exons]
                try:
                    repaired = recover_exons(recovered.get(tx_id, ""), originals, exon_lengths)
                    summary["recovered_transcripts"] = summary.get("recovered_transcripts", 0) + 1
                except ValueError as exc:
                    repaired = [sequence or "N" * length for sequence, length in zip(originals, exon_lengths)]
                    if len(recovery_failures) < 10:
                        recovery_failures.append({"transcript": tx_id, "reason": str(exc)})
                # Bowtie cannot report windows across masked genomic bases.
                # Re-screen those exon windows as well as the exon junctions.
                for original, sequence in zip(originals, repaired):
                    if original and not original.strip("ACGT"):
                        continue
                    for length in lengths:
                        for start in range(max(0, len(sequence) - length + 1)):
                            if not original or original[start:start + length].strip("ACGT"):
                                window = sequence[start:start + length]
                                if not window.strip("ACGT"):
                                    summary["recovered_exon_windows"] += 1
                                screen_window(window, tx_id, entry)
                screen_junctions(repaired, tx_id, entry)
            if recovery_failures:
                summary["transcript_recovery_failures"] = recovery_failures
        for query, evidence in coverage.items():
            evidence["checked"] = True
            hits[query]["reference_coverage"] = evidence
        summary["matched_queries"] = sum(bool(hit["gene_ids"]) for hit in hits.values())
        summary["queries_with_unresolved_reference"] = sum(
            bool(evidence["unresolved_possible_matches"]) for evidence in coverage.values())
        return hits, summary
    finally:
        if callable(getattr(genome, "close", None)):
            genome.close()


def _annotate_gapmer_off_targets(
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
    parameter_constraints: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    from aso_agents.mismatch_screening import (
        MismatchQueryIndex, empty_hits, add_hit, sam_substitution_count,
        annotate_mismatch_bins, reference_incomplete_reasons, GENOMIC_TRANSCRIPT_STRAND_POLICY,
    )
    from aso_agents.tiling_agent import _resolve_num_mismatches
    mismatch_goal = dict(structured_goal)
    if not isinstance(mismatch_goal.get("constraints"), dict) and isinstance(parameter_constraints, dict):
        mismatch_goal["constraints"] = parameter_constraints
    mismatch_budget = _resolve_num_mismatches(mismatch_goal, default=2)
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

    species_key = normalize_species(structured_goal.get("species"))
    exon_index = _load_gtf_exon_bins(species_key)
    if not exon_index:
        return {"error": "gtf_exon_index_missing"}
    chrom_bins = exon_index.get("chrom_bins") or {}
    bin_size = _coerce_positive_int(exon_index.get("bin_size")) or _GTF_EXON_BIN_SIZE

    target_gene_id = reference_sequences._strip_ensembl_version(structured_goal.get("gene_id") or "")

    sequences: List[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        seq = str(
            row.get("Sequence")
            or row.get("sequence")
            or row.get("Seq")
            or row.get("seq")
            or ""
        ).upper()
        if seq:
            sequences.append(seq)
    if not sequences:
        return {"error": "off_target_no_sequences"}

    unique_seqs = sorted({seq for seq in sequences if seq})
    MismatchQueryIndex(unique_seqs, mismatch_budget)  # Validate before launching a search.
    qname_to_seq: Dict[str, str] = {}
    artifact_stem = Path(tiles_json_path).stem
    fasta_path = os.path.join(os.path.dirname(tiles_json_path), artifact_stem + ".offtarget_queries.fasta")
    try:
        with open(fasta_path, "w", encoding="utf-8") as handle:
            for idx, seq in enumerate(unique_seqs, 1):
                qname = f"q{idx}"
                qname_to_seq[qname] = seq
                handle.write(f">{qname}\n{seq}\n")
    except Exception as exc:
        return {"error": f"off_target_fasta_write_failed: {exc}"}

    min_len = min((len(seq) for seq in unique_seqs), default=0)
    seed_len = min_len if min_len > 0 else None
    requested_limit = report_exports._extract_requested_binding_limit(structured_goal)
    if requested_limit is None and isinstance(parameter_constraints, dict):
        requested_limit = _word_to_int(
            parameter_constraints.get("max_binding_sites")
            or (parameter_constraints.get("binding_sites") or {}).get("max")
        )
    # Bowtie -m suppresses every alignment for a query above the threshold.
    # The user constraint therefore cannot be used as this mapper cap: doing
    # so would make highly mapped queries appear to have zero off-targets.
    mapper_alignment_cap = 2000
    overmapped_path = os.path.join(os.path.dirname(tiles_json_path), artifact_stem + ".offtarget_overmapped.fasta")
    try:
        # Some Bowtie versions open --max only when a query exceeds the cap.
        # A repeated search must not inherit an older search's overflow list.
        with open(overmapped_path, "w", encoding="utf-8"):
            pass
    except OSError as exc:
        return {"error": f"off_target_overflow_receipt_init_failed: {exc}"}

    species_config = services.get_species_config(species_key)
    bowtie_index = os.fspath(species_config.bowtie_prefix)
    cmd = [
        "bowtie",
        "-a",
        "-f",
        "-v",
        str(mismatch_budget),
        "-y",
        "-m",
        str(mapper_alignment_cap),
        "--max",
        overmapped_path,
    ]
    if seed_len:
        cmd += ["-l", str(seed_len)]
    cmd += ["--sam", "--sam-nohead", "--no-unal", "--seed", "1", bowtie_index, fasta_path]

    seq_hits: Dict[str, Dict[str, Set[str]]] = {
        seq: empty_hits(mismatch_budget) for seq in unique_seqs
    }
    total_alignments = 0
    unclassified_queries: Set[str] = set()
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except Exception as exc:
        return {"error": f"bowtie_launch_failed: {exc}"}

    assert process.stdout is not None
    for line in process.stdout:
        if not line or line.startswith("@"):
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 11:
            continue
        qname = parts[0]
        rname = parts[2]
        if rname == "*" or not rname:
            continue
        try:
            pos = int(parts[3])
        except Exception:
            continue
        if pos <= 0:
            continue
        seq = qname_to_seq.get(qname)
        if not seq:
            continue
        try:
            flag = int(parts[1])
            if not 0 <= flag <= 65535:
                raise ValueError("SAM FLAG outside its unsigned 16-bit range")
        except ValueError:
            unclassified_queries.add(seq)
            continue
        if flag & 4:  # Unmapped records can still carry a reference position.
            continue
        alignment_strand = "-" if flag & 16 else "+"
        mismatches = sam_substitution_count(parts, mismatch_budget) if mismatch_budget else 0
        if mismatches is None:
            unclassified_queries.add(seq)
            continue
        chrom_bucket = _resolve_chrom_bins(chrom_bins, rname)
        if not chrom_bucket:
            continue
        start0 = pos - 1
        end0 = start0 + len(seq)
        if end0 <= start0:
            continue
        bin_start = start0 // bin_size
        bin_end = (end0 - 1) // bin_size
        for b in range(bin_start, bin_end + 1):
            for exon in chrom_bucket.get(b, []):
                exon_start, exon_end, tid, gid, gname, exon_strand = exon
                if exon_start <= start0 and exon_end >= end0:
                    if target_gene_id and gid == target_gene_id:
                        continue
                    if exon_strand not in {"+", "-"}:
                        unclassified_queries.add(seq)
                        continue
                    # Sequence is the target RNA, not the physical antisense
                    # oligo. A genomic overlap on the other strand is not a
                    # match in that exon’s transcript-oriented sequence.
                    if alignment_strand != exon_strand:
                        continue
                    add_hit(seq_hits[seq], tid, gid, gname, mismatches)
        total_alignments += 1

    stderr = process.stderr.read() if process.stderr else ""
    retcode = process.wait()
    if retcode != 0:
        return {"error": f"bowtie_failed: {stderr.strip()}"}

    overmapped_sequences: Set[str] = set()
    if os.path.exists(overmapped_path):
        try:
            with open(overmapped_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.startswith(">"):
                        continue
                    qname = line[1:].strip().split()[0]
                    seq = qname_to_seq.get(qname)
                    if seq:
                        overmapped_sequences.add(seq)
        except OSError as exc:
            return {"error": f"off_target_overflow_receipt_read_failed: {exc}"}

    junction_hits, junction_summary = _collect_junction_off_targets(
        unique_seqs,
        species_key,
        target_gene_id,
        **({"max_mismatches": mismatch_budget} if mismatch_budget else {}),
    )
    if junction_hits:
        for seq, hits in junction_hits.items():
            if not hits:
                continue
            seq_bucket = seq_hits.setdefault(
                seq, {"transcripts": set(), "gene_ids": set(), "gene_names": set()}
            )
            seq_bucket["transcripts"].update(hits.get("transcripts", set()))
            seq_bucket["gene_ids"].update(hits.get("gene_ids", set()))
            seq_bucket["gene_names"].update(hits.get("gene_names", set()))
            if mismatch_budget:
                for mm, bucket in (hits.get("by_mismatch") or {}).items():
                    for kind in ("transcripts", "gene_ids", "gene_names"):
                        seq_bucket["by_mismatch"][mm][kind].update(bucket.get(kind, set()))

    columns = (tiles.get("schema") or {}).get("columns") or {}
    updated_rows: List[Dict[str, Any]] = []
    rows_with_hits = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        seq = str(
            row.get("Sequence")
            or row.get("sequence")
            or row.get("Seq")
            or row.get("seq")
            or ""
        ).upper()
        hits = seq_hits.get(seq)
        if not hits:
            updated_rows.append(row)
            continue
        # Every search replaces older identities, whose strand/mismatch scope
        # may differ. Empty current lists must also replace legacy aliases.
        gene_ids, gene_names, transcripts = [sorted(hits[k]) for k in ("gene_ids", "gene_names", "transcripts")]
        bins = hits.get("by_mismatch") or {"0": hits}
        row["off_target_observed_gene_ids_by_mismatch"] = {
            f"{mm}mm": sorted(bucket["gene_ids"]) for mm, bucket in bins.items()}
        row["off_target_observed_genes_by_mismatch"] = {
            f"{mm}mm": sorted(bucket["gene_names"]) for mm, bucket in bins.items()}
        row["off_target_unclassified_alignments"] = seq in unclassified_queries
        row["Off_target_transcript_ids"] = transcripts
        row["Off_target_gene_ids"] = gene_ids
        row["Off_target_genes"] = gene_names
        for alias, values in (("off_target_transcript_ids", transcripts),
                              ("off_target_gene_ids", gene_ids), ("off_target_genes", gene_names)):
            if alias in row:
                row[alias] = list(values)
        row["off_target_transcript_count"] = len(transcripts)
        row["off_target_gene_count"] = len(gene_ids)
        row["Times_mapped_off_target_genes"] = len(gene_ids)
        row["off_target_mapping_capped"] = seq in overmapped_sequences
        row["off_target_mapping_count_lower_bound"] = None
        if seq in overmapped_sequences:
            row["off_target_mapping_count_lower_bound"] = mapper_alignment_cap + 1
            row["off_target_mapping_capped"] = True
        row["off_target_reference_coverage"] = (junction_hits.get(seq) or {}).get("reference_coverage")
        reasons = reference_incomplete_reasons(junction_summary, seq, row["off_target_reference_coverage"])
        if seq in overmapped_sequences:
            reasons.append("alignment_limit_exceeded")
        if seq in unclassified_queries:
            reasons.append("alignment_assignment_incomplete")
        row["off_target_incomplete_reasons"] = reasons
        row["off_target_query_sequence"] = seq
        annotate_mismatch_bins(row, mismatch_budget, bool(reasons))
        if transcripts or gene_ids or gene_names:
            rows_with_hits += 1
        updated_rows.append(row)

    columns.setdefault("Off_target_transcript_ids", "string")
    columns.setdefault("Off_target_gene_ids", "string")
    columns.setdefault("Off_target_genes", "string")
    columns.setdefault("off_target_transcript_count", "number")
    columns.setdefault("off_target_gene_count", "number")
    columns.setdefault("Times_mapped_off_target_genes", "number")
    columns.setdefault("off_target_mapping_count_lower_bound", "number")
    columns.setdefault("off_target_mapping_capped", "boolean")
    columns["off_target_observed_gene_ids_by_mismatch"] = "object"
    columns["off_target_observed_genes_by_mismatch"] = "object"
    columns["Off_target_mismatch_budget"] = "integer"
    columns["off_target_unclassified_alignments"] = "boolean"
    columns["off_target_count_status"] = "string"
    columns["off_target_search_status"] = "string"
    columns["off_target_reference_coverage"] = "object"
    columns["off_target_incomplete_reasons"] = "array"
    columns["off_target_observed_gene_count"] = "number"
    for mm in (0, 1, 2, 3):
        columns[f"Off_target_{'exact' if mm == 0 else str(mm) + 'mm'}_count"] = "number"
    columns["Off_target_gene_ids_by_mismatch"] = "object"
    columns["Off_target_genes_by_mismatch"] = "object"
    tiles["rows"] = updated_rows
    tiles.setdefault("schema", {})["columns"] = columns

    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"off_target_json_write_failed: {exc}"}

    return {
        "queries": len(unique_seqs),
        "alignments": total_alignments,
        "rows": len(updated_rows),
        "rows_with_hits": rows_with_hits,
        "requested_max_binding_sites": requested_limit,
        "mapper_alignment_cap": mapper_alignment_cap,
        "overmapped_queries": len(overmapped_sequences),
        "mismatch_budget": mismatch_budget,
        "unclassified_query_count": len(unclassified_queries),
        "junction_mapping": junction_summary,
        "search_provenance": {
            "species": species_key,
            "assembly": species_config.ensembl_assembly,
            "genomic_index": bowtie_index,
            "exon_annotation": os.fspath(species_config.gtf_path),
            "genomic_search": f"Bowtie ungapped alignments with up to {mismatch_budget} substitutions, all reported alignments up to mapper cap",
            "genomic_strand_policy": GENOMIC_TRANSCRIPT_STRAND_POLICY,
            "junction_search": (
                "annotated transcript exon junctions from genome FASTA and GTF"
                if not junction_summary.get("error") else "unavailable"
            ),
            "junction_reference_fasta": (
                os.fspath(species_config.genome_fasta)
                if not junction_summary.get("error") else None
            ),
            "supplemental_transcript_reference": junction_summary.get("supplemental_transcript_reference"),
            "target_gene_excluded_from_off_target_counts": bool(target_gene_id),
        },
    }
