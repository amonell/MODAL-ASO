"""Check one contiguous genomic interval against the listed single-base variants."""
from bisect import bisect_left
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import zlib


_VCF_HEADER = "#CHROM POS ID REF ALT QUAL FILTER INFO".split()
_BASES = frozenset("ACGT")
_COORDINATES = {"bed0_half_open": 0, "0based_half_open": 0, "genomic_0based_half_open": 0,
                "1based_inclusive": 1, "genomic_1based_inclusive": 1}


def _chromosome(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("Missing chromosome")
    label = str(value)
    if label in {"", "."} or any(char.isspace() for char in label):
        raise ValueError("Invalid chromosome")
    return label


def _number(value):
    if not re.fullmatch(r"[0-9]+", str(value)):
        raise ValueError("Expected an unsigned coordinate")
    return int(value)


def _single(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, tuple)) or len(value) != 1:
        raise ValueError("Expected one contiguous interval")
    return value[0]


_INTERVAL_KEYS = {"chrom": "chrom", "chr": "chrom", "chromosome": "chrom",
                  "start": "start", "chromstart": "start", "end": "end", "chromend": "end"}


def _tile_fields(row):
    fields = {}
    for name, value in row.items():
        key = _INTERVAL_KEYS.get(str(name).lower())
        if key is None or value is None:
            continue
        converted = _chromosome(value) if key == "chrom" else _number(value)
        if fields.setdefault(key, converted) != converted:
            raise ValueError("Conflicting coordinate fields")
    return fields


def _tile_interval(row):
    """Prefer recorded segments. A genomic span across a gap is not a binding interval."""
    if not isinstance(row, dict) or any(row.get(k) is not None for k in
            ("Genomic_chrom_2", "Genomic_start_2", "Genomic_end_2")):
        raise ValueError("Missing or segmented interval")
    physical = set()
    if row.get("binding_intervals_bed0_half_open") is not None:
        item = _single(row["binding_intervals_bed0_half_open"])
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            raise ValueError("Invalid BED interval")
        physical.add((_chromosome(item[0]), _number(item[1]), _number(item[2])))
    for key in ("Genomic_segments", "genomic_segments"):
        if row.get(key) is not None:
            item = _single(row[key])
            if not isinstance(item, dict):
                raise ValueError("Invalid genomic segment")
            physical.add((_chromosome(item.get("chrom")), _number(item.get("start"))-1, _number(item.get("end"))))
    if physical:
        (interval,) = physical
        chrom, start, end = interval
    else:
        origins = {_COORDINATES[row[key]] for key in ("coordinate_system", "genomic_coordinate_system")
                   if row.get(key) is not None}
        if len(origins) > 1:
            raise ValueError("Conflicting coordinate systems")
        fields = _tile_fields(row)
        chrom = fields["chrom"]
        start = fields["start"] - next(iter(origins), 0)
        end = fields["end"]
    if start < 0 or end <= start:
        raise ValueError("Invalid interval")
    return chrom, start, end


def _records(stream, references=None):
    count = None
    for line in stream:
        if count is None and references is not None and line.startswith("##reference="):
            references.add(line.partition("=")[2].strip())
        if not line.strip() or (count is None and line.startswith("##")):
            continue
        fields = line.rstrip("\r\n").split("\t")
        if count is None:
            if fields[:8] != _VCF_HEADER or (len(fields) > 8 and (len(fields) < 10 or fields[8] != "FORMAT")):
                raise ValueError("Invalid variant file header")
            count = len(fields)
            continue
        if line.startswith("#") or len(fields) != count or not all(fields[:8]):
            raise ValueError("Invalid variant file row")
        chrom, coord, variant_id, ref, alt, _, quality = fields[:7]
        pos = _number(coord)
        if pos < 1:
            raise ValueError("Invalid variant position")
        yield _chromosome(chrom), pos, variant_id, ref.upper(), alt.upper(), quality
    if count is None:
        raise ValueError("Missing variant file header")


class SuppliedSNVs:
    def __init__(self, patient_reference):
        self.status = "no_supplied_variant_calls"
        self.digest = None
        self.by_chrom = {}
        self.positions = {}
        self.contigs = set()
        self.references = set()
        filename = patient_reference.get("vcf_path") if isinstance(patient_reference, dict) else None
        if not filename:
            return
        entries = defaultdict(list)
        try:
            path = Path(filename)
            if not path.is_file():
                raise ValueError("Variant input is not a regular file")
            original = path.stat()
            with path.open("rb") as f:
                self.digest = hashlib.file_digest(f, "sha256").hexdigest()
            opener = gzip.open if path.suffix.lower() in {".gz", ".bgz", ".bgzf"} else open
            with opener(path, "rt", encoding="utf-8") as stream:
                for chrom, pos, variant_id, ref, alt, quality in _records(stream, self.references):
                    self.contigs.add(chrom)
                    if quality not in {".", "PASS"} or ref not in _BASES:
                        continue
                    for base in alt.split(","):
                        if base in _BASES and base != ref:
                            entries[chrom].append((pos, ref, base, variant_id))
            current = path.stat()
            if (original.st_dev, original.st_ino, original.st_size, original.st_ctime_ns) != (
                    current.st_dev, current.st_ino, current.st_size, current.st_ctime_ns):
                self.digest = None
                raise ValueError("Variant input changed while reading")
        except (OSError, TypeError, ValueError, EOFError, zlib.error):
            self.status = "supplied_variant_calls_unreadable"
            return
        self.status = "assessed_against_listed_snvs"
        self.by_chrom = {chrom: sorted(set(items)) for chrom, items in entries.items()}
        self.positions = {chrom: [row[0] for row in items] for chrom, items in self.by_chrom.items()}

    def annotate(self, row):
        result = {"status": self.status, "matches": None, "source_sha256": self.digest}
        if self.status != "assessed_against_listed_snvs":
            return result
        try:
            chrom, start, end = _tile_interval(row)
        except (KeyError, TypeError, ValueError):
            return {**result, "status": "tile_interval_unavailable"}
        # Only resolve a standard chromosome prefix within the same supplied
        # reference. Never combine two labels used separately in a source.
        if re.fullmatch(r"(?:chr)?(?:[1-9][0-9]*|X|Y)", chrom):
            bare = chrom.removeprefix("chr")
            labels = {bare, "chr" + bare} & self.contigs
            if len(labels) > 1:
                return {**result, "status": "ambiguous_chromosome_labels"}
            if labels:
                chrom = labels.pop()
        positions = self.positions.get(chrom, [])
        items = self.by_chrom.get(chrom, [])[bisect_left(positions, start+1):bisect_left(positions, end+1)]
        result["matches"] = [{"chrom": chrom, "pos_1based": pos, "ref": ref, "alt": alt, "id": vid}
                             for pos, ref, alt, vid in items]
        return result
