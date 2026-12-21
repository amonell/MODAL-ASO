"""A research shortlist is a verified table plus the model's separate interpretation."""
import csv
from itertools import chain
import json
import re
from pathlib import Path

from jsonschema import Draft7Validator

from .artifact_io import atomic_text, file_sha256, write_json
from .research_context import binding_context, exon_overlap_text, intron_location, junction_report, product_report
from .research_evidence import (boundary_coverage, boundary_note, boundary_role_check, coverage_report,
                                lead_junction_report, prediction_report, trace_intervals)
from .research_measurements import (input_warning, measurement_rows, prediction_coverage, prediction_detail,
                                    summary as measurement_summary)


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
    site=_text("Name the binding feature briefly. Omit coordinate ranges and offsets. "
               "The controller provides the exact location from the submitted blocks."),
    rationale=_text("In one or two sentences, connect evidence for this rank to the requested outcome."),
    preservation=_text("In one or two sentences, explain the evidence and remaining risk to other products."),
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


def _chemistry_quote(request, quote):
    """Require the full clause when the request explicitly groups the chemistry."""
    if (quote.strip() != quote or not re.search(r"\w", quote)
            or not re.search(r"(?<!\w)" + re.escape(quote) + r"(?!\w)", request)):
        return False
    clauses = re.findall(
        r"\b(?:ASOs?|oligonucleotides?|oligos?|chemistry)\s*\(([^()\n]+)\)", request, re.I)
    clauses += re.findall(r"\bchemistry\s*[:=]\s*([^.;\n]+)", request, re.I)
    if len(clauses) == 1 and clauses[0].strip() not in quote:
        return False
    return quote.lower() not in {"the", "an", "a", "and", "for", "use", "of", "as", "chemistry",
                                 "aso", "asos", "oligo", "oligos", "oligonucleotide", "oligonucleotides"}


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
    if not _chemistry_quote(request, chemistry):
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
            if intron_location(row, reference) and re.search(
                    r"\d[\d,]*\s*[-–—]\s*\+?\d[\d,]*\s*(?:nt|nucleotides?|bases?|bp)\b",
                    row["site"], re.I):
                issues.append("Describe the intronic feature without a base range in the site field. "
                              "Positions in this intron are calculated from the submitted blocks.")
        errors.extend(f"Entry {index}. {e}" for e in issues)
    return errors, verified if not errors else []


def _table_row(row, ref, chemistry, proof, context):
    blocks = row["blocks"]
    # Never present the bounding box of a split binding site as a contiguous site.
    flat = blocks[0] if len(blocks) == 1 else {}
    intron = context["intron"] or {}
    return {
        "rank": row["rank"], "antisense_5to3": row["antisense_5to3"],
        "chemistry": chemistry, "assembly": ref.assembly, "annotation": ref.annotation,
        "gene": ref.gene, "transcript_id": row["transcript_id"], "chrom": row["chrom"],
        "start_1based_inclusive": flat.get("start1"), "end_1based_inclusive": flat.get("end1"),
        "target_rna_strand": row["target_strand"], "allele": row["allele"],
        "intron_after_exon": intron.get("after_exon"),
        "last_exonic_base_1based": intron.get("last_exonic_base1"),
        "intron_first_1based": intron.get("first1"), "intron_last_1based": intron.get("last1"),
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


def _location(entry, context):
    spans = ", ".join(f"{b['start1']}–{b['end1']}" for b in entry["blocks"])
    text = f"{entry['chrom']} {spans} ({entry['target_strand']} strand, {entry['allele'].replace('_', ' ')})."
    intron = context["intron"]
    if intron:
        text += (f" Bases {intron['first1']}–{intron['last1']} of the intron after exon "
                 f"{intron['after_exon']}, counting from 1 after genomic base {intron['last_exonic_base1']} "
                 "in RNA order.")
    return text


def publish(directory, draft, reference, proofs, *, context=None, observations=()):
    """Write only the accepted draft, in a fresh, controller-owned directory."""
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    table = root / "candidates" / "recommended_shortlist.csv"
    table.parent.mkdir()
    report = root / "report.md"
    evidence = root / "evidence.json"
    measurements = root / "splice_measurements.csv"
    coverage = [binding_context(entry, reference, context) for entry in draft["entries"]]
    predictions = trace_intervals(draft["entries"], observations, reference=reference)
    write_json(evidence, {"reference": reference.context(), "transcript_comparison": context or {},
                          "binding_blocks": coverage, "splice_predictions": predictions})
    rows = [_table_row(row, reference, draft["chemistry"], proof, item)
            for row, proof, item in zip(draft["entries"], proofs, coverage, strict=True)]
    runs = {run["call"]: run for run in predictions["runs"]}
    for row, item, trace in zip(rows, coverage, predictions["ranked"], strict=True):
        row["boundary_check"] = boundary_note(boundary_role_check(item, trace["observations"]))
        row["exon_overlap"] = exon_overlap_text(item)
        row.update(measurement_summary(trace))
        row["prediction_coverage"] = prediction_coverage(trace, runs) if runs else "No recorded splice predictions."
    for path, records in ((table, iter(rows)), (measurements, measurement_rows(draft["entries"], predictions))):
        first = next(records)
        with atomic_text(path) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(first))
            writer.writeheader()
            for record in chain((first,), records):
                writer.writerow({k: _csv_cell(v) for k, v in record.items()})
    with atomic_text(report) as handle:
        warning = ""
        if rows[0]["boundary_check"]:
            warning = ("**Boundary check for the first choice.** A calculation used the opposite "
                       "splice-site label at an annotated boundary. See the calls and rows below. "
                       "Those values cannot establish preservation of that boundary.\n\n")
        if runs and (note := boundary_coverage(coverage[0], predictions["ranked"][0])):
            warning += note + "\n\n"
        if check := input_warning(predictions["ranked"][0]):
            warning += f"**Input check for the first choice.** {check}\n\n"
        handle.write(f"# {reference.gene} research shortlist\n\n"
                     f"All {len(rows)} ranked sequences match their stated binding blocks on "
                     f"{reference.assembly} ({reference.annotation}). {coverage_report(predictions)} "
                     "Activity and selectivity remain unconfirmed.\n\n"
                     f"{warning}"
                     f"## Preferred site and alternative\n\n{draft['decision']}\n\n")
        handle.write(f"## Evidence and open questions\n\n{draft['limitations']}\n\n")
        if runs:
            detail = prediction_detail(predictions["ranked"][0], runs)
            handle.write("## Splice predictions for the first choice\n\n" + detail + "\n\n")
            first_calls = sorted({item["call"] for item in predictions["ranked"][0]["observations"]})
            if 0 < len(first_calls) <= 4:
                for call in first_calls:
                    handle.write(f"* Call {call} used "
                                 + " / ".join(runs[call]["method"]["labels"]) + ".\n")
                handle.write("\n")
            handle.write("This summary shows paired changes only for windows at the two edges of one internal "
                         "exon or immediately adjacent to them. The simulations appear in the stated order. "
                         "A dash means no value was recorded. Check individual junctions and missing results "
                         "in the [measurement table](splice_measurements.csv). These predictions cannot "
                         "establish preservation of normal splicing.\n\n")
        handle.write(f"## Ranked hypotheses\n\n{draft['chemistry']}\n\n")
        for entry, item, row, trace in zip(draft["entries"], coverage, rows, predictions["ranked"], strict=True):
            handle.write(f"### Rank {row['rank']} · {row['transcript_id']}\n\n"
                         f"{_location(entry, item)}\n\n"
                         f"{row['site']}\n\n{row['rationale']}\n\n{row['preservation']}\n\n")
            if row["rank"] != 1 and row["boundary_check"]:
                handle.write(f"**Boundary check.** {row['boundary_check']}\n\n")
            if row["rank"] != 1 and (check := input_warning(trace)):
                handle.write(f"**Input check.** {check}\n\n")
        handle.write(product_report(context))
        handle.write("## Where the submitted blocks occur\n\n"
                     "An exact match requires the same genomic blocks to form one continuous "
                     "segment after splicing. Other transcripts can include some of those bases "
                     "or arrange the same bases differently. Intronic sites may occur in precursor RNA. "
                     "These counts describe the [supplied annotation](evidence.json). They cannot "
                     "show which products a tissue expresses or how much RNA remains.\n\n")
        for row in rows:
            handle.write(f"* Rank {row['rank']} · {row['exon_overlap']}\n")
        handle.write("\n" + prediction_report(predictions))
        handle.write("The [measurement table](splice_measurements.csv) lists each call, input row and site "
                     "for each rank. Blank measurements mean no value was recorded. "
                     "A zero is a recorded prediction.\n\n")
        for row in rows:
            count = row["pairs_at_transcript_ends"]
            if count:
                handle.write(f"**Rank {row['rank']}** has {count} paired "
                             + ("score" if count == 1 else "scores")
                             + " involving a transcript end. Such a pair cannot show whether two splice junctions "
                             "are preserved. Check the individual boundary values in the measurement table.\n\n")
        handle.write(lead_junction_report(coverage, predictions))
        handle.write(junction_report(coverage))
        handle.write("## Checks performed\n\n"
                     f"Each sequence matches the stated strand and binding blocks in {reference.assembly} "
                     f"using the supplied {reference.annotation} catalog and the indicated sequence allele. "
                     "The [table](candidates/recommended_shortlist.csv) gives one-based inclusive coordinates "
                     "and separate blocks for split sites. Chemistry is quoted from the request. "
                     "Rank and biological interpretation are model judgments. Sequence agreement alone "
                     "cannot establish activity, product preservation or selectivity. "
                     "This research mode does not run the full pipeline's independent review.\n")
    receipt = {"table": str(table), "report": str(report),
               "measurements": str(measurements), "measurements_sha256": file_sha256(measurements),
               "evidence": str(evidence), "evidence_sha256": file_sha256(evidence),
               "table_sha256": file_sha256(table), "report_sha256": file_sha256(report)}
    write_json(root / "delivery.json", {**receipt, "table": table.relative_to(root).as_posix(),
                                        "report": report.name, "evidence": evidence.name,
                                        "measurements": measurements.name})
    return receipt
