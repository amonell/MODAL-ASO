"""Check submitted physical coordinates against an operator-supplied locus.

All input endpoints are genomic, one-based and inclusive. No site search,
prediction, ranking, reference repair or inference of a patient's genotype.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path

from Bio.Seq import reverse_complement
from pyfaidx import Fasta

from .artifact_io import file_sha256
from .coordinate_conversion import assembly_name
from .mapping_evidence import compare_antisense_target
from .spliced_coordinates import SplicedSequenceCoordinates
from .structured_model_output import load_model_json
from .supplied_snv import _records


class ResearchReference:
    """A locked catalog of transcripts for one gene and a plus-strand FASTA."""

    def __init__(self, catalog, fetch, *, assembly, annotation, variant=None):
        if not all(isinstance(s, str) and s.strip() for s in (assembly, annotation)):
            raise ValueError("Specify the assembly and annotation.")
        if not isinstance(catalog, dict) or not catalog:
            raise ValueError("Supply a transcript catalog for one gene.")
        self.assembly = assembly.strip()
        self.annotation = annotation.strip()
        self.catalog = {}
        loci = set()
        for name, row in catalog.items():
            if (not isinstance(name, str) or not name.strip() or not isinstance(row, dict)
                    or not isinstance(row.get("gene"), str) or not row["gene"].strip()
                    or not isinstance(row.get("exons"), (tuple, list))):
                raise ValueError("Supply named transcripts with a gene and exon pairs.")
            try:
                geometry = SplicedSequenceCoordinates(
                    chromosome=row.get("chrom"), strand=row.get("strand"), exons=row["exons"])
            except TypeError as exc:
                raise ValueError(f"Invalid exon coordinates for {name}.") from exc
            self.catalog[name] = geometry
            loci.add((row["gene"], geometry.chromosome, geometry.strand))
        if len(loci) != 1:
            raise ValueError("Use a single gene, chromosome and strand per research panel.")
        self.gene, self.chrom, self.strand = loci.pop()
        self.start = min(a for tx in self.catalog.values() for a, _ in tx.exons)
        self.end = max(b for tx in self.catalog.values() for _, b in tx.exons)
        self.fetch = fetch
        self.variant = variant
        if variant:
            chrom, pos, ref, alt = variant
            if (chrom != self.chrom or type(pos) is not int or not self.start <= pos <= self.end
                    or ref not in set("ACGT") or alt not in set("ACGT") or ref == alt
                    or self._read(pos, pos) != ref):
                raise ValueError("The substitution must match this locus and the plus-strand FASTA.")

    def _read(self, start, end):
        bases = self.fetch(self.chrom, start, end).upper()
        if len(bases) != end - start + 1 or set(bases) - set("ACGT"):
            raise ValueError("Reference bases are incomplete or ambiguous.")
        return bases

    def context(self):
        return {"gene": self.gene, "assembly": self.assembly, "annotation": self.annotation,
                "chrom": self.chrom, "strand": self.strand, "start1": self.start, "end1": self.end,
                "transcripts": len(self.catalog), "supplied_substitution": self.variant}

    def check(self, row):
        """Check one *declared* coordinate. Never move an entry to a better match."""
        tx = self.catalog.get(row["transcript_id"])
        if tx is None:
            raise ValueError("Use the exact transcript accession from the supplied annotation.")
        if row["chrom"] != self.chrom or row["target_strand"] != self.strand:
            raise ValueError("Chromosome or target RNA strand disagrees with the named transcript.")
        blocks = [(b["start1"], b["end1"]) for b in row["blocks"]]
        if not blocks or any(type(a) is not int or type(b) is not int or
                             not self.start <= a <= b <= self.end for a, b in blocks):
            raise ValueError("Use ascending, one-based inclusive endpoints within the locus.")
        if sum(b - a + 1 for a, b in blocks) != len(row["antisense_5to3"]):
            raise ValueError("The total block length differs from the submitted sequence length.")
        ordered = sorted(blocks)
        if blocks != ordered or any(end >= start for (_, end), (start, _) in zip(blocks, blocks[1:])):
            raise ValueError("List non-overlapping blocks in ascending genomic order on either strand.")
        outer = min(a for a, _ in tx.exons), max(b for _, b in tx.exons)
        if blocks[0][0] < outer[0] or blocks[-1][1] > outer[1]:
            raise ValueError("Binding interval lies outside the named transcript.")
        if len(blocks) > 1:
            try:
                limits = sorted([tx.to_mature(blocks[0][0]), tx.to_mature(blocks[-1][1])])
                projected = sorted((r["genomic_start1"], r["genomic_end1"])
                                   for r in tx.project_interval(*limits))
            except ValueError:
                projected = []
            if projected != blocks:
                raise ValueError("The split interval is not a contiguous segment of the named "
                                 "annotated transcript. Keep unannotated hypotheses separate.")
        # Read only these bases. A variant can be tested only if supplied by
        # the operator, independently checked and covered by the interval.
        alternate = row["allele"] == "supplied_alternate"
        if row["allele"] not in {"reference", "supplied_alternate"}:
            raise ValueError("Specify the sequence reference for the binding site.")
        parts = []
        overlaps = False
        for a, b in blocks:
            bases = self._read(a, b)
            if self.variant and a <= self.variant[1] <= b:
                overlaps = True
                if alternate:
                    _, pos, ref, alt = self.variant
                    if bases[pos - a] != ref:
                        raise ValueError("The reference changed after the allele check.")
                    bases = bases[:pos - a] + alt + bases[pos - a + 1:]
            parts.append(bases)
        if alternate and not overlaps:
            raise ValueError("A supplied alternate base must be inside the submitted blocks. "
                             "For unchanged bases use reference.")
        target = "".join(parts)
        if self.strand == "-":
            target = reverse_complement(target)
        match = compare_antisense_target(row["antisense_5to3"], target)
        if match["mismatch_count"]:
            raise ValueError("Antisense sequence disagrees with the stated blocks, strand or allele.")
        return {"overlaps_supplied_substitution": overlaps,
                "target_sha256": hashlib.sha256(target.encode()).hexdigest(),
                "coordinate_basis": "annotated_junction" if len(blocks) > 1 else "genomic_interval"}


def _variant(path, assembly):
    from itertools import islice
    import gzip
    path = Path(path)
    opener = gzip.open if path.suffix.lower() in {".gz", ".bgz", ".bgzf"} else open
    digest = file_sha256(path)
    references = set()
    with opener(path, "rt", encoding="utf-8") as handle:
        rows = list(islice(_records(handle, references), 2))
    if (len(rows) != 1 or {assembly_name(a) for a in references} != {assembly_name(assembly)}
            or rows[0][-1] not in {".", "PASS"} or file_sha256(path) != digest):
        raise ValueError("Supply one passing single-base substitution and a matching VCF reference header.")
    chrom, pos, _, ref, alt, _ = rows[0]
    return (chrom, pos, ref, alt), digest


@contextmanager
def open_reference(*, transcripts, fasta, assembly, annotation, vcf=None):
    """Only trusted callers can choose the files. The model cannot supply paths."""
    raw = Path(transcripts).read_bytes()
    catalog = load_model_json(raw.decode("utf-8"))
    variant, variant_digest = _variant(vcf, assembly) if vcf else (None, None)
    index = Path(str(fasta) + ".fai")
    if not index.is_file():
        raise ValueError("Supply a pre-indexed FASTA with its .fai file.")
    sources = {"catalog_sha256": hashlib.sha256(raw).hexdigest(), "index_sha256": file_sha256(index),
               "vcf_sha256": variant_digest, "fasta": Path(fasta).name}
    with Fasta(str(fasta), as_raw=True, build_index=False, rebuild=False, strict_bounds=True) as genome:
        def fetch(chrom, a, b):
            return genome[chrom][a - 1:b]

        ref = ResearchReference(catalog, fetch, assembly=assembly, annotation=annotation, variant=variant)
        if ref.chrom not in genome or ref.end > len(genome[ref.chrom]):
            raise ValueError("The locus exceeds the supplied FASTA.")
        yield ref, sources
