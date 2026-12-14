"""Display only a stated copy count or a matching diploid call for one sample."""

import gzip
import json
from pathlib import Path
import re
import zlib


_MAX_BYTES = 128_000
_VCF_COLUMNS = "#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT".split()
_LEGACY_DEFINITIONS = {
    '##INFO=<ID=NS,Number=1,Type=Integer,Description="Number of Samples With Data">',
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
}
_EXPLICIT = {
    "homozygous": 2, "1/1": 2, "1|1": 2,
    "heterozygous": 1, "0/1": 1, "1/0": 1, "0|1": 1, "1|0": 1,
}


def _local_lines(root, source):
    """A report may read a small call file in its own run, never the whole genome."""
    if not source:
        return []
    path = Path(source).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file() or path.stat().st_size >= _MAX_BYTES:
        return []
    opener = gzip.open if path.suffix.lower() in {".gz", ".bgz", ".bgzf"} else open
    with opener(path, "rb") as stream:
        data = stream.read(_MAX_BYTES)
    if len(data) >= _MAX_BYTES:
        return []
    return data.decode("utf-8").splitlines()


def _matching_copies(lines, variant):
    # The old writer assigned 1/1 to every constructed allele. Do not treat
    # these files as sample calls, even after moving or renaming the file.
    if "##modal_aso_record_type=constructed_reference_variants" in lines:
        return None
    if _LEGACY_DEFINITIONS.issubset(lines) and any(s.startswith("##reference=") for s in lines):
        if any(s.endswith("\tPASS\tNS=1\tGT\t1/1") for s in lines):
            return None
    chrom = str(variant.get("chr") or "").removeprefix("chr")
    pos = str(variant.get("pos") or "")
    ref = str(variant.get("ref") or "").upper()
    alt = str(variant.get("alt") or "").upper()
    if not chrom or not pos.isascii() or not pos.isdigit() or int(pos) < 1 or not ref or not alt or ref == alt:
        return None

    header = False
    counts = set()
    for line in lines:
        if not line or (not header and line.startswith("##")):
            continue
        fields = line.split("\t")
        if len(fields) != 10:
            return None
        if not header:
            if fields[:9] != _VCF_COLUMNS or not fields[9].strip():
                return None
            header = True
            continue
        if line.startswith("#") or not fields[1].isdigit() or int(fields[1]) < 1:
            return None
        if (fields[0].removeprefix("chr") != chrom or fields[1] != pos or fields[3].upper() != ref):
            continue
        alternatives = fields[4].upper().split(",")
        if alt not in alternatives:
            continue
        keys = fields[8].split(":")
        sample = fields[9].split(":")
        if (fields[6] not in {".", "PASS"} or keys.count("GT") != 1
                or len(keys) != len(set(keys)) or len(sample) > len(keys)
                or len(alternatives) != len(set(alternatives)) or ref in alternatives):
            return None
        values = dict(zip(keys, sample))
        gt = values.get("GT", "")
        if values.get("FT", ".") not in {".", "PASS"} or not re.fullmatch(r"[0-9]+[/|][0-9]+", gt):
            return None
        alleles = [int(n) for n in re.split(r"[/|]", gt)]
        if max(alleles) > len(alternatives):
            return None
        counts.add(alleles.count(alternatives.index(alt) + 1))
    return next(iter(counts)) if len(counts) == 1 else None


def copy_label(root, reference, variant):
    """A variant description is useful even if copy count cannot be resolved."""
    counts = [_EXPLICIT.get(str(variant[k]).strip().lower()) for k in ("zygosity", "genotype")
              if variant.get(k)]
    if counts:
        copies = counts[0] if len(set(counts)) == 1 else None
    else:
        source = reference.get("vcf_path") if isinstance(reference, dict) else None
        try:
            copies = _matching_copies(_local_lines(root, source), variant)
        except (OSError, EOFError, RuntimeError, ValueError, TypeError, zlib.error):
            return None
    return {1: "one copy", 2: "both copies"}.get(copies)


_REASONS = {
    "no_supplied_variant_calls": "No list of substitutions was available for this check.",
    "tile_interval_unavailable": "The record does not identify one continuous genomic interval.",
    "ambiguous_chromosome_labels": "The file uses more than one label for this chromosome.",
    "supplied_variant_calls_unreadable": "The supplied file could not be read.",
    "multiple_request_variant_files": "The request names more than one variant file. Specify a single input VCF.",
    "request_variant_assembly_unverified": "The file and the run need a matching, declared genome assembly.",
    "request_variant_assembly_conflict": "The file and the run give inconsistent genome assemblies.",
}


def _substitution(item):
    if not isinstance(item, dict):
        return None
    chrom, pos = item.get("chrom"), item.get("pos_1based")
    ref, alt = item.get("ref"), item.get("alt")
    if (not isinstance(chrom, str) or not chrom.strip() or type(pos) is not int or pos < 1
            or ref not in ("A", "C", "G", "T") or alt not in ("A", "C", "G", "T") or ref == alt):
        return None
    return f"{chrom}:{pos:,} {ref}→{alt}"


def overlap_display(record):
    """Use the saved file check only. The report never opens a new variant database."""
    if record is None:
        return None
    if isinstance(record, str):
        try:
            record = json.loads(record)
        except ValueError:
            record = {}
    if not isinstance(record, dict):
        record = {}
    status = str(record.get("status") or "")
    matches = record.get("matches")
    label = "" if status == "no_supplied_variant_calls" else "Check unavailable"
    detail = _REASONS.get(status, "The saved variant check could not be interpreted.")
    if status == "assessed_against_listed_snvs" and isinstance(matches, list):
        values = [_substitution(item) for item in matches]
        if all(values):
            if values:
                label = f"{len(values)} listed substitution" + ("s" if len(values) != 1 else "")
                detail = ", ".join(values) + ". Only the supplied file was checked."
            else:
                label = "No listed overlap"
                detail = "No listed single-base substitution in the supplied file overlaps this interval."
            detail += " This check does not search a population database."
            if record.get("source_kind") == "request_vcf":
                detail += " The request names the source file. This check makes no genotype inference."
    return {"label": label, "detail": detail, "source_sha256": record.get("source_sha256")}
