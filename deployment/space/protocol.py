"""Limits shared by the private Space and its outbound worker."""
import base64
import binascii
import re
from xml.etree import ElementTree

MAX_DNA = 5 * 1024 * 1024
MAX_ENCODED = 4 * ((MAX_DNA + 2) // 3)
MAX_HISTORY = 512
MAX_LINE = 240


class UploadError(ValueError):
    """Only fixed, browser-safe messages belong here."""


def decode_dna(encoded):
    """Check the SnapGene cookie and packet framing before staging any bytes."""
    if not isinstance(encoded, str) or not encoded:
        raise UploadError("The attachment is empty. Choose a SnapGene .dna file.")
    if len(encoded) > MAX_ENCODED:
        raise UploadError("The SnapGene file exceeds 5 MiB.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise UploadError("The upload was incomplete. Choose the file again.") from None
    if len(data) > MAX_DNA:
        raise UploadError("The SnapGene file exceeds 5 MiB.")
    if len(data) < 19 or data[:15] != b"\x09\x00\x00\x00\x0eSnapGene\x00\x01":
        raise UploadError("This file lacks a valid SnapGene DNA header.")
    offset = 19
    sequence = False
    notes = exon = False
    while offset < len(data):
        kind = data[offset]
        size = int.from_bytes(data[offset + 1:offset + 5], "big")
        offset += 5
        if offset + size > len(data):
            raise UploadError("The SnapGene file is truncated. Export it again.")
        if kind == 0:
            if sequence or size < 2 or not re.fullmatch(rb"[ACGTRYSWKMBDHVNU]+", data[offset + 1:offset + size], re.I):
                raise UploadError("The SnapGene DNA sequence is missing or invalid.")
            sequence = True
        elif kind in (6, 10):
            try:
                payload = data[offset:offset + size].decode("utf-8")
                if "<!DOCTYPE" in payload or "<!ENTITY" in payload:
                    raise ValueError
                root = ElementTree.fromstring(payload)
                if root.tag != ("Features" if kind == 10 else "Notes"):
                    raise ValueError
                # The installed SnapGene reader expects a notes mapping. File
                # intake also needs at least one named exon with a location.
                if kind == 6:
                    notes = bool(len(root) or root.attrib)
                else:
                    features = root.findall("Feature")
                    if not features:
                        raise ValueError
                    for feature in features:
                        segments = feature.findall("Segment")
                        if (not feature.get("name") or not feature.get("type") or not segments
                                or not segments[0].get("color")
                                or not all(re.fullmatch(r"\d+-\d+", s.get("range", "")) for s in segments)):
                            raise ValueError
                        exon |= feature.get("name").strip().lower().startswith("exon")
            except (ValueError, LookupError, ElementTree.ParseError):
                raise UploadError("The SnapGene annotations could not be read. Export the file again.") from None
        offset += size
    if not sequence:
        raise UploadError("No readable DNA sequence was found in this SnapGene file.")
    if not notes:
        raise UploadError("The SnapGene reader needs file notes. Export the file with its metadata.")
    if not exon:
        raise UploadError("The file needs at least one annotation whose name starts with Exon.")
    return data


def public_line(line):
    """Additional boundary check for the short CLI activity labels."""
    return (isinstance(line, str) and 0 < len(line) <= MAX_LINE and line.isprintable()
            and not re.search(r"[/\\{}<>\[\]@=]|sk-|hf_|bearer |api.?key|token:|password|credential|[ACGTN]{14}", line, re.I))


def valid_selection(encoded, count):
    if not isinstance(encoded, str):
        return False
    try:
        bits = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        return False
    return (len(bits) == (count + 7) // 8
            and not (count % 8 and bits[-1] >> (count % 8)))


def valid_review(item):
    """Keep paths, raw tools and unbounded free text out of the review protocol."""
    def short(value, limit=200):
        return (isinstance(value, str) and len(value) <= limit and value.isprintable()
                and not re.search(r"[/\\]|sk-|hf_|https?:|bearer |api.?key|password", value, re.I))

    def interval(a, b):
        return type(a) is type(b) is int and 0 < a <= b < 2**53

    if not isinstance(item, dict):
        return False
    if item.get("kind") == "plan":
        fields = item.get("fields")
        return (set(item) == {"kind", "fields"} and isinstance(fields, list) and 0 < len(fields) <= 2048
                and all(isinstance(pair, list) and len(pair) == 2 and short(pair[0], 50)
                        and short(pair[1], 1500) and pair[1] for pair in fields))
    if (item.get("kind") != "candidates" or
            set(item) != {"kind", "title", "profile", "axis", "first", "total", "retained", "rows", "exons"}
            or not all(short(item[key], 300) for key in ("title", "profile", "axis"))
            or not all(type(item[key]) is int for key in ("first", "total", "retained"))):
        return False
    rows, exons = item["rows"], item["exons"]
    if not (isinstance(rows, list) and 1 <= len(rows) <= 10_000
            and 0 <= item["retained"] <= item["first"] <= item["total"] - len(rows)
            and isinstance(exons, list) and len(exons) <= 10_000):
        return False
    for block in exons:
        if not (isinstance(block, list) and len(block) == 3 and interval(*block[:2]) and short(block[2])):
            return False
    for row in rows:
        if not isinstance(row, list) or len(row) != 5:
            return False
        name, start, end, seq, gc = row
        if not (short(name) and (interval(start, end) if item["axis"] else start is end is None)
                and short(seq, 500) and (gc is None or type(gc) in (float, int) and 0 <= gc <= 100)):
            return False
    return True
