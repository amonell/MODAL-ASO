"""Pause after native enumeration. Map only records from the approved FASTA."""
import gzip
from pathlib import Path
import re
from secrets import token_hex
from shlex import quote

from .. import design_review


def preview_path(config):
    sample = Path(config["bed_path"]).stem
    return Path(config["output_dir"]) / "pipeline_outputs" / (sample + ".fasta.gz")


def reviewed_command(command, config, group, goal, reviewer):
    from Bio import SeqIO, bgzf
    path = preview_path(config)
    records = []
    with gzip.open(path, "rt") as handle:
        for record in SeqIO.parse(handle, "fasta"):
            marker = re.search(r"\|pos=([^|]+):(\d+)-(\d+):([+-])\|gc=([\d.]+)\|", record.id)
            if not marker:
                raise design_review.ReviewStop("failed")
            chrom, left, right, strand, gc = marker.groups()
            records.append(dict(id=str(len(records)+1), Start=int(left), End=int(right), GC=float(gc),
                                Synthesis=str(record.seq.reverse_complement()), key=(chrom, strand), record=record))
    if not records:
        raise design_review.ReviewStop("failed")
    selected = set()
    for chrom, strand in dict.fromkeys(row["key"] for row in records):
        matches = [entry for entry in (goal.get("isoform_transcripts") or {}).values()
                   if str(entry.get("chrom", "")).removeprefix("chr") == chrom.removeprefix("chr")]
        entry = matches[0] if len(matches) == 1 else {}
        axis = " · ".join(filter(None, (design_review.label(chrom), strand + " strand", "genomic",
                                        design_review.reference(entry))))
        keep = reviewer.choose([row for row in records if row["key"] == (chrom, strand)],
                               title="Steric ASOs", axis=axis, entry=entry, cdna=False,
                               profile=design_review.label(group.get("chemistry_label")))
        selected.update(row["id"] for row in keep)
    # Use a unique external input which cannot match the raw tile output rule.
    # Re-running this workflow can never regenerate the unapproved set.
    approved = Path(config["bed_path"]).parent / ("approved-" + token_hex(12) + ".fasta.gz")
    with bgzf.BgzfWriter(str(approved), "wb") as handle:
        SeqIO.write((row["record"] for row in records if row["id"] in selected), handle, "fasta")
    return command + " --forceall --config APPROVED_TILES=" + quote(str(approved))
