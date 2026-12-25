"""Human decisions at the boundary between design, enumeration and evaluation.

Only the dedicated, single-request Space controller installs a reviewer. The
controller may dispatch work on another thread, so the scope is the process.
"""
from base64 import b64decode
from contextlib import contextmanager
import json
import re
from threading import RLock


class ReviewStop(BaseException):
    """Unwind the run without being converted into a retryable tool error."""

    def __init__(self, action, note=""):
        super().__init__(action)
        self.action, self.note = action, note


_reviewer = None


@contextmanager
def isolated_review(ask):
    global _reviewer
    if _reviewer is not None:
        raise RuntimeError("A review needs its own controller.")
    _reviewer = reviewer = Reviewer(ask)
    try:
        yield reviewer
    finally:
        _reviewer = None


def current():
    return _reviewer


def label(value):
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        return ""
    text = " ".join(str(value).split())
    if (len(text) > 200 or not text.isprintable()
            or re.search(r"[/\\]|sk-|hf_|https?:|bearer |api.?key|password|[ACGTU]{15,}", text, re.I)):
        return ""
    return text


def chemistry(value):
    if not isinstance(value, dict):
        return label(value)
    rec = value.get("recommendation") or value
    if not isinstance(rec, dict):
        return ""
    name = label(rec.get("CHEMISTRY") or rec.get("chemistry") or rec.get("profile") or rec.get("name"))
    length = label(rec.get("length"))
    return " · ".join(filter(None, (name, length + " nt" if length else "")))


def reference(entry):
    return label((entry.get("metadata") or {}).get("versioned_id") or entry.get("transcript_id") or entry.get("id"))


def cdna_axis(entry, fallback):
    return " · ".join(filter(None, (reference(entry) or label(fallback), "cDNA")))


def plan_fields(goal, supplied=False):
    """Only display resolved fields. Never relay the raw planning object."""
    fields = []

    def add(name, *parts):
        text = " · ".join(dict.fromkeys(filter(None, parts)))
        if text and [name, text] not in fields:
            fields.append([name, text])

    def phrase(value):
        return label(value).replace("_", " ")

    def location(item):
        if not item.get("start") or not item.get("end"):
            return ""
        return " ".join(filter(None, (label(item.get("chrom")), label(item.get("start")) + "–" + label(item.get("end")),
            phrase(item.get("coordinate_space")), phrase(item.get("coordinate_convention")))))

    add("Target", *(label(goal.get(k)) for k in ("gene_symbol", "species", "assembly", "assembly_name")))
    add("Goal", phrase(goal.get("intent")), phrase(goal.get("desired_outcome")))
    catalog = goal.get("isoform_transcripts") or {}
    entries = [v for v in catalog.values() if isinstance(v, dict)]
    accessions = list(dict.fromkeys(filter(None, map(reference, entries))))
    if not (goal.get("assembly") or goal.get("assembly_name")):
        for entry in entries:
            add("Assembly", label((entry.get("metadata") or {}).get("assembly_name")))
    if accessions:
        for start in range(0, len(accessions), 4):
            add("References", *accessions[start:start+4])
    else:
        add("Reference", label(goal.get("transcript_id")))
    programs = goal.get("design_programs") or []
    for item in [goal, *programs]:
        if not isinstance(item, dict):
            continue
        add("Approach", phrase(item.get("modality")), phrase(item.get("label") or item.get("objective")),
            chemistry(item.get("chemistry")), label(item.get("isoform_label")),
            label(item.get("transcript_id")) if item is not goal else "")
        if item.get("exon_label"):
            add("Exon", label(item["exon_label"]), label(item.get("transcript_id")))
        add("Panel size", label(item.get("candidate_limit")))
        add("Per site", label(item.get("candidate_limit_per_site") or item.get("per_site_candidate_limit")))
        region = item.get("target_region")
        add("Region", location(region) if isinstance(region, dict) else phrase(region), location(item))
        for target in item.get("preservation_targets") or []:
            if isinstance(target, dict):
                add("Preserve", label(target.get("transcript_id")), label(target.get("isoform_label")),
                    phrase(target.get("site_kind")), location(target))
        for target in item.get("splice_isoform_objectives") or []:
            if isinstance(target, dict):
                add("RNA outcome", phrase(target.get("desired_abundance")), label(target.get("transcript_id")),
                    label(target.get("isoform_label")))
        for target in item.get("explicit_splice_targets") or []:
            if isinstance(target, dict):
                add("Site", *(label(target.get(k)) for k in
                              ("transcript_id", "exon", "site_kind", "site", "position", "desired_outcome")))
    params = goal.get("parameter_constraints") or {}
    if isinstance(params, dict):
        for key, name in (("max_mismatches", "Mismatch limit"), ("homopolymer_max_run", "Maximum base repeat"),
                          ("candidate_count", "Requested count"), ("aso_length", "Length in nt")):
            add(name, label(params.get(key)))
    add("Next step", "Review the supplied list before mapping and evaluation." if supplied else
        "Prepare the target regions and list candidates. You’ll review each set before screening.")
    return fields


def exon_track(entry, cdna):
    """The catalog is in transcript order. Genomic coordinates stay on their own axis."""
    blocks, offset = [], 0
    for exon in entry.get("exons_tx") or []:
        left, right = exon.get("start"), exon.get("end")
        if not isinstance(left, int) or not isinstance(right, int) or not 0 < left <= right:
            return []
        if cdna:
            left, right = offset + 1, offset + right - left + 1
            offset = right
        blocks.append([left, right, label(exon.get("index"))])
    return blocks


class Reviewer:
    def __init__(self, ask):
        self.ask = ask
        self.lock = RLock()
        self.plans = {}
        self.receipts = []
        self.stopped = None
        self.deferred = {}

    def decide(self, proposal):
        if self.stopped:
            raise self.stopped
        try:
            decision = self.ask(proposal)
            action = decision["action"]
            if action == "approve":
                return decision
            if action in ("revise", "deny"):
                self.stopped = ReviewStop(action, decision.get("note", ""))
                raise self.stopped
        except Exception as exc:
            self.stopped = ReviewStop("failed")
            raise self.stopped from exc
        raise ReviewStop("failed")

    def plan(self, directory, goal, *, supplied=False):
        key = (str(directory), supplied)
        with self.lock:
            fields = plan_fields(goal, supplied)
            if self.plans.get(key) != fields:
                self.decide({"kind": "plan", "fields": fields})
                self.plans[key] = fields

    def choose(self, rows, *, title, axis="", entry=None, cdna=True, profile=""):
        """Indices refer only to this immutable ordered list. No row comes from the browser."""
        if not rows:
            return rows
        with self.lock:
            if not self.plans:
                raise ReviewStop("failed")
            selected = []
            first = 0
            exons = exon_track(entry or {}, cdna)
            while first < len(rows):
                batch = rows[first:first+10_000]
                items = []
                for i, row in enumerate(batch, first+1):
                    gc = row.get("GC")
                    name = label(row.get("id") or row.get("name") or row.get("label"))
                    seq = str(row.get("Synthesis") or row.get("sequence") or "")
                    items.append([name or str(i), row.get("Start") if axis else None, row.get("End") if axis else None, seq,
                                  round(100 * float(gc), 2) if gc is not None else None])
                proposal = dict(kind="candidates", title=title, profile=label(profile), axis=axis,
                                exons=exons, rows=items,
                                first=first, total=len(rows), retained=len(selected))
                # Leave room for the worker ticket and envelope in the existing
                # 3.1 MB pipe/HTTP limits, even for long or non-ASCII labels.
                while len(json.dumps(proposal, ensure_ascii=False).encode()) > 3_000_000:
                    if len(batch) == 1:
                        raise ReviewStop("failed")
                    batch = batch[:len(batch)//2]
                    proposal["rows"] = items[:len(batch)]
                response = self.decide(proposal)
                bits = b64decode(response["selection"], validate=True)
                if len(bits) != (len(batch)+7)//8 or (len(batch)%8 and bits[-1] >> (len(batch)%8)):
                    raise ReviewStop("failed")
                selected.extend(row for i, row in enumerate(batch) if bits[i//8] & (1 << (i%8)))
                first += len(batch)
            if not selected:
                raise ReviewStop("failed")
            self.receipts.append((title, len(selected), len(rows)))
            return selected

    def defer(self, source, annotate):
        self.deferred[str(source)] = annotate

    def gapmers(self, path, entry, profile, source):
        from pathlib import Path
        from .intake.tile_files import _write_tiles_json_payload

        annotate = self.deferred.pop(str(source), None)
        if annotate is None:
            raise ReviewStop("failed")
        table = json.loads(Path(path).read_text(encoding="utf8"))
        rows = table["rows"]
        if not rows:
            return 0
        selected = self.choose(rows, title="Gapmers", profile=chemistry(profile),
                               axis=cdna_axis(entry, rows[0].get("Chrom")), entry=entry)
        annotate(selected)
        schema = table["schema"]
        _write_tiles_json_payload(selected, str(Path(path).parent), schema["table"], schema["notes"])
        return len(selected)

    def summary(self):
        if not self.receipts:
            return ""
        lines = ["## Candidate review", "", "Each listed count is the number approved for screening. "
                 "Later checks can exclude additional candidates.", ""]
        for title, count, total in self.receipts:
            lines.append(f"- {title} — {count} of {total} approved, {total-count} excluded by the user.")
        return "\n".join(lines) + "\n\n"
