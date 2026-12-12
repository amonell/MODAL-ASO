"""Annotate contiguous scored BED intervals against SNVs called in the supplied record."""
from bisect import bisect_left
from collections import defaultdict
import gzip
import hashlib
from pathlib import Path


class SuppliedSNVs:
    def __init__(self, patient_reference):
        self.status = "no_supplied_variant_calls"
        self.digest = None
        self.by_chrom = {}
        self.positions = {}
        filename = patient_reference.get("vcf_path") if isinstance(patient_reference, dict) else None
        if not filename:
            return
        path = Path(filename)
        entries = defaultdict(list)
        try:
            with path.open("rb") as f:
                self.digest = hashlib.file_digest(f, "sha256").hexdigest()
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path,"rt",encoding="utf-8") as f:
                header = False
                for line in f:
                    if line.startswith("#CHROM\tPOS\tID\tREF\tALT\t"):
                        header = True
                    if line.startswith("#") or not line.strip():
                        continue
                    fields = line.rstrip().split("\t")
                    if len(fields)<8 or not header:
                        raise ValueError("invalid VCF")
                    chrom, coord, variant_id, ref, alt, _, quality = fields[:7]
                    pos = int(coord)
                    if pos < 1:
                        raise ValueError("invalid VCF position")
                    if quality not in {".","PASS"} or ref.upper() not in {"A","C","G","T"}:
                        continue
                    for base in alt.upper().split(","):
                        if base in {"A","C","G","T"} and base != ref.upper():
                            entries[chrom].append((pos,ref.upper(),base,variant_id))
                if not header:
                    raise ValueError("missing VCF header")
        except (OSError,ValueError,EOFError):
            self.status="supplied_variant_calls_unreadable"
            return
        self.status="assessed_against_listed_snvs"
        self.by_chrom={chrom:sorted(set(items)) for chrom,items in entries.items()}
        self.positions={chrom:[row[0] for row in items] for chrom,items in self.by_chrom.items()}

    def annotate(self, row):
        if self.status != "assessed_against_listed_snvs":
            return {"status":self.status,"matches":None,"source_sha256":self.digest}
        fields={str(k).casefold():v for k,v in row.items()}
        chrom=fields.get("chrom") or fields.get("chr") or fields.get("chromosome")
        start=fields.get("start",fields.get("chromstart"))
        end=fields.get("end",fields.get("chromend"))
        try:
            start0,end0=int(str(start)),int(str(end))
            if not chrom or start0<0 or end0<=start0:
                raise ValueError()
        except (TypeError,ValueError):
            return {"status":"tile_interval_unavailable","matches":None,"source_sha256":self.digest}
        positions=self.positions.get(str(chrom),[])
        items=self.by_chrom.get(str(chrom),[])[bisect_left(positions,start0+1):bisect_left(positions,end0+1)]
        return {"status":self.status,"source_sha256":self.digest,
                "matches":[{"chrom":chrom,"pos_1based":pos,"ref":ref,"alt":alt,"id":vid} for pos,ref,alt,vid in items]}
