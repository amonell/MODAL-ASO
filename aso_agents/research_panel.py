"""A research shortlist is a verified table plus the model's separate interpretation."""
import csv
import json
import re
from pathlib import Path

from jsonschema import Draft7Validator

from .artifact_io import atomic_text, file_sha256, write_json


def _object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def _text(description):
    return {"type": "string", "description": description, "minLength": 1, "pattern": r"\S"}


_NUMBER = {"type": "integer", "minimum": 1}
_ENTRY = _object(
    rank=_NUMBER,
    antisense_5to3=_text("Only unmodified base letters, in physical ASO order."),
    chrom=_text("Exact chromosome label from the reference."),
    target_strand={"type": "string", "enum": ["+", "-"]},
    transcript_id=_text("Exact catalog ID defining this binding context, including version."),
    blocks={"type": "array", "minItems": 1, "items": _object(start1=_NUMBER, end1=_NUMBER),
            "description": "One-based inclusive genomic binding blocks, in ascending genomic order. "
                           "Use one block unless spanning an annotated junction."},
    allele={"type": "string", "enum": ["reference", "supplied_alternate"],
            "description": "Use supplied_alternate only when the molecule incorporates the supplied change."},
    site=_text("The physical binding site and its relationship to the relevant feature."),
    rationale=_text("Why rank it here? Connect evidence for this site to the requested outcome."),
    preservation=_text("How could this affect other products? State the evidence and remaining uncertainty."),
)
PANEL_SCHEMA = _object(
    count_quote=_text("Copy the exact requested number of entries alone, as a word or integer."),
    length_quote=_text("Copy the exact requested length alone, as a word or integer."),
    chemistry=_text("Copy the full chemistry specification verbatim as one substring of the request."),
    entries={"type": "array", "items": _ENTRY, "minItems": 1},
    decision=_text("Explain your preferred site, its reference context and the strongest alternative."),
    limitations=_text("Identify the analyses actually run, uncertainties and missing evidence."),
)
_VALIDATOR = Draft7Validator(PANEL_SCHEMA)
_WORDS = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
         "sixteen seventeen eighteen nineteen twenty"
_NUMBERS = {name: n for n, name in enumerate(_WORDS.split(), 1)}
_NUMBERS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
                 "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100})


def _number(request, quote):
    if not re.search(r"(?<!\w)" + re.escape(quote) + r"(?!\w)", request):
        raise ValueError(f"Use an exact number from the request, not {quote!r}.")
    if re.fullmatch("[1-9][0-9]*", quote):
        return int(quote)
    parts = re.split(r"[- ]", quote.lower())
    if len(parts) == 1 and parts[0] in _NUMBERS and parts[0] != "hundred":
        return _NUMBERS[parts[0]]
    if len(parts) == 2:
        tens, units = (_NUMBERS.get(part, 0) for part in parts)
        if tens in range(20, 100, 10) and 0 < units < 10:
            return tens + units
    raise ValueError("Supply the exact single number in digits or English words.")


def check_panel(request, reference, draft):
    """Return all actionable discrepancies before the model spends another turn."""
    errors = []
    for error in _VALIDATOR.iter_errors(draft):
        errors.append(f"{error.json_path} violates {error.validator}: {str(error.message)[:160]}")
    if errors:
        return errors, []
    try:
        count = _number(request, draft["count_quote"])
        length = _number(request, draft["length_quote"])
    except ValueError as exc:
        return [str(exc)], []
    # An accession number or a count of controls must not silently replace a
    # clearly stated length or panel size. Do not infer counts in complex prose.
    lengths = re.findall(r"(?<![\w.])([1-9]\d*)[ -]?(?:bases?|nt|nucleotides?|mers?)\b", request, re.I)
    if len(set(lengths)) == 1 and int(lengths[0]) != length:
        errors.append("The quoted length conflicts with the explicit length and unit in the request.")
    counts = re.findall(r"\b(?:select|rank|list|design|return|provide|choose|show)\s+"
                        r"(?:exactly\s+)?([a-z]+|[1-9]\d*)\s+"
                        r"(?=(?:distinct|ranked|unique|ASOs?|oligos?|entries|candidates?|sequences?)\b)",
                        request, re.I)
    sizes = {int(word) if word.isdigit() else _NUMBERS[word.lower()] for word in counts
             if word.isdigit() or word.lower() in _NUMBERS}
    if len(sizes) == 1 and count not in sizes:
        errors.append("The quoted count conflicts with the requested panel size.")
    chemistry = draft["chemistry"]
    if chemistry not in request or chemistry.strip() != chemistry:
        errors.append("Use the complete literal chemistry from the request, with original punctuation.")
    entries = draft["entries"]
    if len(entries) != count:
        errors.append(f"Expected {count} ranked entries, received {len(entries)}.")
    verified, sequences = [], set()
    for index, row in enumerate(entries, 1):
        issues = []
        if type(row["rank"]) is not int or row["rank"] != index:
            issues.append("Use successive integer ranks in table order starting at 1.")
        seq = row["antisense_5to3"].upper().replace("U", "T")
        if len(seq) != length:
            issues.append(f"Expected {length} bases, received {len(seq)}.")
        if seq in sequences:
            issues.append("This sequence duplicates a prior entry.")
        sequences.add(seq)
        try:
            receipt = reference.check(row)
        except ValueError as exc:
            issues.append(str(exc))
        else:
            verified.append(receipt)
        errors.extend(f"Entry {index}. {e}" for e in issues)
    return errors, verified if not errors else []


def _table_row(row, ref, chemistry, proof):
    blocks = row["blocks"]
    # Never present the bounding box of a split binding site as a contiguous site.
    flat = blocks[0] if len(blocks) == 1 else {}
    return {
        "rank": row["rank"], "antisense_5to3": row["antisense_5to3"],
        "chemistry": chemistry, "assembly": ref.assembly, "annotation": ref.annotation,
        "gene": ref.gene, "transcript_id": row["transcript_id"], "chrom": row["chrom"],
        "start_1based_inclusive": flat.get("start1"), "end_1based_inclusive": flat.get("end1"),
        "target_rna_strand": row["target_strand"], "allele": row["allele"],
        "binding_blocks_1based_inclusive": json.dumps([[b["start1"], b["end1"]] for b in blocks]),
        "physical_binding_intervals_bed0": json.dumps(
            [[row["chrom"], b["start1"] - 1, b["end1"]] for b in blocks]),
        "site": row["site"], "rationale": row["rationale"], "preservation": row["preservation"],
        **proof,
    }


def _csv_cell(value):
    # Rationale and other text originate with the model. A bare strand sign is data.
    if isinstance(value, str) and value not in ("+", "-") and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def publish(directory, draft, reference, proofs):
    """Write only the accepted draft, in a fresh, controller-owned directory."""
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    table = root / "candidates" / "recommended_shortlist.csv"
    table.parent.mkdir()
    report = root / "report.md"
    rows = [_table_row(row, reference, draft["chemistry"], proof)
            for row, proof in zip(draft["entries"], proofs, strict=True)]
    with atomic_text(table) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(v) for k, v in row.items()})
    with atomic_text(report) as handle:
        handle.write(f"# {reference.gene} research shortlist\n\n{draft['decision']}\n\n")
        handle.write(f"## Evidence and open questions\n\n{draft['limitations']}\n\n")
        handle.write(f"## Ranked hypotheses\n\n{draft['chemistry']}\n\n")
        for row in rows:
            handle.write(f"### Rank {row['rank']} · {row['transcript_id']}\n\n"
                         f"{row['site']}\n\n{row['rationale']}\n\n{row['preservation']}\n\n")
        handle.write("## Checks performed\n\n"
                     f"Each sequence matches the stated strand and binding blocks in {reference.assembly} "
                     f"using the supplied {reference.annotation} catalog and the indicated sequence allele. "
                     "The [table](candidates/recommended_shortlist.csv) gives one-based inclusive coordinates "
                     "and separate blocks for split sites. Chemistry is quoted from the request. "
                     "Rank and biological interpretation are model judgments. Sequence agreement alone "
                     "cannot establish activity, product preservation or selectivity. "
                     "This research mode does not run the full pipeline's independent review.\n")
    receipt = {"table": str(table), "report": str(report),
               "table_sha256": file_sha256(table), "report_sha256": file_sha256(report)}
    write_json(root / "delivery.json", {**receipt, "table": table.relative_to(root).as_posix(),
                                        "report": report.name})
    return receipt
