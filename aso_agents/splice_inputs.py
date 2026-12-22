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


# Generic Sequence in a native tile can be the binding strand. Other names
# below identify the antisense strand. A target context may be much longer
# than the interval, so target_sequence is not a substitute for either.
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
    "synthesizedantisensesequence",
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
_BASE_PAIRS = str.maketrans("ACGTRYMKWSBDHVN", "TGCAYRKMWSVHDBN")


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


def _site_coordinate(value):
    if type(value) is float and value.is_integer():
        value = int(value)
    pos = int(_coordinate(value))
    if pos < 1:
        raise ValueError("Splice coordinates are one-based.")
    return pos


def site_position(point):
    """Accept an explicit center or the existing interval convention. Never drop a bad center."""
    if not isinstance(point, dict):
        raise ValueError("Each site needs both an acceptor object and a donor object.")
    keys = ("position", "pos", "coordinate", "bp")
    try:
        centers = {_site_coordinate(point[k]) for k in keys if k in point}
        start = _site_coordinate(point["start"]) if "start" in point else None
        end = _site_coordinate(point["end"]) if "end" in point else None
    except (ValueError, OverflowError):
        raise ValueError("Use positive one-based integers for splice positions.") from None
    if len(centers) > 1 or (start and end and start > end):
        raise ValueError("Splice coordinates disagree.")
    if centers:
        center = centers.pop()
        if (start and center < start) or (end and center > end):
            raise ValueError("The splice position is outside the supplied window.")
        return center
    if start and end:
        return int(round((start + end) / 2))
    if not (start or end):
        raise ValueError("Each acceptor and donor must specify a position.")
    return start or end


def explicit_sites(payload):
    """An explicit list is one request. Reject the whole list if a record is unusable."""
    if isinstance(payload, dict):
        payload = payload.get("sites", [payload])
    if not isinstance(payload, list) or not payload:
        raise ValueError("Supply a nonempty list of sites with both acceptor and donor objects. "
                         "Omit splice_sites_json to use the default exon selection.")
    validated = []
    for index, site in enumerate(payload, 1):
        try:
            if not isinstance(site, dict):
                raise ValueError("Each site must be an object with an acceptor and a donor.")
            acceptor = site.get("acceptor") or site.get("acceptor_site")
            donor = site.get("donor") or site.get("donor_site")
            validated.append((site, acceptor, donor, site_position(acceptor), site_position(donor)))
        except ValueError as exc:
            raise ValueError(f"Splice site {index}. {exc} No sites were evaluated. "
                             "Correct the list before resubmitting.") from None
    return validated


def _strand(value):
    if type(value) is float and value in (-1.0, 0.0, 1.0):
        value = int(value)
    text = _text(value).lower()
    if text in ("+", "1", "plus", "+1"):
        return "+"
    if text in ("-", "-1", "minus", "0"):
        return "-"
    raise ValueError("Missing or invalid strand. Specify + or -.")


_TARGET_ROLES = {"target_site_sequence", "target_binding_sequence", "target"}
_ANTISENSE_ROLES = {"antisense_oligo_sequence", "antisense", "aso"}


def input_sequence_field(row, span):
    """Validate length and return the literal field and role for reporting.

    The predictors use the interval, not this text, to read the reference.
    Never infer which allele was evaluated from the sequence field.
    """
    tile, antisense = set(), set()
    for key, value in row.items():
        header = re.sub(r"[\s_'’′-]+", "", str(key).lower())
        if header not in _SEQUENCE_HEADERS or value is None:
            continue
        if not isinstance(value, str):
            raise ValueError("Provide the sequence as a string.")
        sequence = value.strip().upper().replace("U", "T")
        if not sequence:
            continue
        if not re.fullmatch(r"[ACGTRYMKWSBDHVN]+", sequence):
            raise ValueError(
                "Use plain nucleotide letters for the sequence and put chemistry in a separate field."
            )
        if len(sequence) != span:
            raise ValueError(
                f"Sequence length {len(sequence)} differs from end minus start ({span}). "
                "Use a zero-based start and an exclusive end."
            )
        group = tile if header in {"sequence", "seq"} else antisense
        group.add(sequence)
    if not tile and not antisense:
        raise ValueError("Missing sequence. Use the sequence or antisense field.")
    if len(antisense) > 1 or len(tile) > 1:
        raise ValueError("Conflicting sequence fields for the same strand.")
    roles = {
        str(value).lower().strip()
        for key, value in row.items()
        if str(key).lower() in {"sequence_role", "declared_sequence_role"}
    }
    target_role = bool(roles & _TARGET_ROLES)
    antisense_role = bool(roles & _ANTISENSE_ROLES)
    if tile and antisense:
        left, right = next(iter(tile)), next(iter(antisense))
        same = left == right and not target_role
        opposite = not antisense_role and left == right.translate(_BASE_PAIRS)[::-1]
        if not (same or opposite):
            raise ValueError(
                "Conflicting tile and antisense sequence fields. Check strand and sequence_role."
            )
    if antisense:
        return next(iter(antisense)), "antisense"
    if target_role and antisense_role:
        return next(iter(tile)), "unverified"
    role = "target" if target_role else "antisense" if antisense_role else "unspecified"
    return next(iter(tile)), role


def skipped(index, name, reason, status="skipped_invalid_input"):
    return {
        "row_index": index,
        "name": name,
        "splice_eval_status": status,
        "splice_eval_skip_reason": reason,
        "delta_inclusion_deletion": None,
        "delta_inclusion_replacement": None,
    }


def tile_coordinates(row):
    """Normalize a tool input or output to chromosome, BED endpoints and strand."""
    if not isinstance(row, dict):
        raise ValueError("Each row must be a JSON object.")
    chrom = _field(row, ("chrom", "chromosome", "seq_region_name"), _text)
    start = int(_field(row, ("start", "chromstart"), _coordinate))
    end = int(_field(row, ("end", "chromend"), _coordinate))
    strand = _field(row, ("strand",), _strand)
    if end <= start:
        raise ValueError("End must be greater than start.")
    return chrom, start, end, strand


def prepare_rows(rows):
    """Split before model loading. Indices always refer to the original input."""
    valid, rejected = [], []
    for index, row in enumerate(rows, 1):
        name = _name(row)
        try:
            chrom, start, end, strand = tile_coordinates(row)
            input_sequence_field(row, end - start)
            valid.append(Tile(index, name, chrom, start, end, strand, end - start))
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
