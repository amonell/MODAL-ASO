"""Validate splice tool submissions and keep every result tied to its input row."""
import re
from typing import NamedTuple, Optional

from .splice_coverage import align_results, measured_row, measured_site


class Tile(NamedTuple):
    index: int
    name: Optional[str]
    chrom: str
    start: int
    end: int
    strand: str
    length: int


# Only explicit antisense aliases. A target sequence or a 3' to 5' string
# describes a different quantity. Neither can stand in for this field.
_BASE_NAMES = (
    "sequence",
    "seq",
    "oligo",
    "aso",
    "antisense",
    "asosequence",
    "asoseq",
    "antisensesequence",
    "antisenseseq",
)
_DIRECTIONS = (
    "",
    "5p",
    "5prime",
    "fiveprime",
    "5to3",
    "5p3p",
    "5pto3p",
    "5prime3prime",
    "5primeto3prime",
    "fiveprimetothreeprime",
)
_SEQUENCE_HEADERS = {
    label
    for name in _BASE_NAMES
    for direction in _DIRECTIONS
    for label in (direction + name, name + direction)
}


def _name(row):
    if isinstance(row, dict):
        fields = {str(k).lower(): v for k, v in row.items()}
        for key in ("name", "id", "label"):
            if fields.get(key) is not None:
                return str(fields[key])
    return None


def _field(row, keys, normalize):
    values = [normalize(value) for key, value in row.items() if str(key).lower() in keys]
    if not values or not values[0]:
        raise ValueError(f"Missing {keys[0]} field.")
    if len(set(values)) != 1:
        raise ValueError(f"Conflicting {keys[0]} fields.")
    return values[0]


def _text(value):
    return str(value).strip() if type(value) in (str, int) else ""


def _coordinate(value):
    text = _text(value)
    if not re.fullmatch(r"[0-9]+", text):
        raise ValueError("Start and end must be non-negative integers.")
    return str(int(text))


def _strand(value):
    if type(value) is float and value in (-1.0, 0.0, 1.0):
        value = int(value)
    text = _text(value).lower()
    if text in ("+", "1", "plus", "+1"):
        return "+"
    if text in ("-", "-1", "minus", "0"):
        return "-"
    raise ValueError("Missing or invalid strand. Specify + or -.")


def _sequence_length(row):
    sequences = set()
    for key, value in row.items():
        header = re.sub(r"[\s_'’′-]+", "", str(key).lower())
        if header not in _SEQUENCE_HEADERS or value is None:
            continue
        if not isinstance(value, str) or re.search(r"\s", value.strip()):
            raise ValueError("Provide the antisense sequence as a single string without spaces.")
        if value.strip():
            sequences.add(value.strip().upper())
    if not sequences:
        raise ValueError("Missing antisense sequence. Use the sequence field.")
    if len(sequences) != 1:
        raise ValueError("Conflicting antisense sequence fields. Supply one consistent sequence.")
    return len(sequences.pop())


def skipped(index, name, reason, status="skipped_invalid_input"):
    return {
        "row_index": index,
        "name": name,
        "splice_eval_status": status,
        "splice_eval_skip_reason": reason,
        "delta_inclusion_deletion": None,
        "delta_inclusion_replacement": None,
    }


def prepare_rows(rows):
    """Split before model loading. Indices always refer to the original input."""
    valid, rejected = [], []
    for index, row in enumerate(rows, 1):
        name = _name(row)
        try:
            if not isinstance(row, dict):
                raise ValueError("Each row must be a JSON object.")
            chrom = _field(row, ("chrom", "chromosome", "seq_region_name"), _text)
            start = int(_field(row, ("start", "chromstart"), _coordinate))
            end = int(_field(row, ("end", "chromend"), _coordinate))
            strand = _field(row, ("strand",), _strand)
            length = _sequence_length(row)
            if end <= start:
                raise ValueError("End must be greater than start.")
            if length != end - start:
                raise ValueError(
                    f"Sequence length {length} differs from end minus start ({end - start}). "
                    "Use a zero-based start and an exclusive end."
                )
            valid.append(Tile(index, name, chrom, start, end, strand, length))
        except ValueError as exc:
            rejected.append(skipped(index, name, str(exc)))
    return valid, rejected


def account_rows(rows, results):
    """Include invalid, skipped and missing rows without inventing observations."""
    ordered = []
    evaluated = 0
    for index, result in enumerate(align_results(rows, results), 1):
        entry = dict(result, row_index=index)
        if isinstance(entry.get("splice_site_deltas"), list):
            entry["splice_site_deltas"] = [
                dict(site, evaluation_status="unavailable")
                if isinstance(site, dict)
                and site.get("evaluation_status") == "evaluated"
                and not measured_site(site)
                else site
                for site in entry["splice_site_deltas"]
            ]
        if measured_row(entry):
            evaluated += 1
        else:
            status = str(entry.get("splice_eval_status") or "")
            if not status.startswith("skipped"):
                status = "skipped_no_measurement"
            reason = entry.get("splice_eval_skip_reason") or "No numeric prediction was returned."
            entry.update(skipped(index, entry.get("name") or _name(rows[index - 1]), reason, status))
        ordered.append(entry)
    return {
        "count": len(rows),
        "evaluated_count": evaluated,
        "skipped_count": len(rows) - evaluated,
        "results": ordered,
    }
