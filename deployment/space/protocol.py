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
