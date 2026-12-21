"""Describe the exact annotation used for a product or binding interval."""
from collections import defaultdict
import re

from .research_reference import contiguous_on_transcript


def requested_transcripts(request, reference):
    """Resolve only verbatim accessions or unique, unversioned stems in the catalog."""
    by_name = defaultdict(set)
    for name in reference.catalog:
        by_name[name].add(name)
        by_name[re.sub(r"\.\d+$", "", name)].add(name)
    result = []
    for match in re.finditer(r"[\w-]+(?:\.\d+)?", request):
        names = by_name.get(match.group(), set())
        if len(names) == 1:
            name, = names
            if name not in result:
                result.append(name)
    return result


def product_context(request, reference):
    """Compact exact exon differences, with orientation and terminal positions.

    The model still chooses the comparison and evaluates the evidence. A
    different exon boundary does not by itself establish a different function.
    """
    names = requested_transcripts(request, reference)
    if not 2 <= len(names) <= 8:
        return {}
    products = {name: reference.catalog[name].exons for name in names}
    shared = set.intersection(*(set(exons) for exons in products.values()))
    differences = {}
    for name, exons in products.items():
        other = [[i, left, right] for i, (left, right) in enumerate(exons, 1)
                 if (left, right) not in shared]
        if len(other) > 24:
            return {}  # Do not silently truncate a comparison.
        differences[name] = {"exon_count": len(exons), "other_exons": other}
    return {"shared_exact_exons": len(shared),
            "other_exons_format": ["ordinal_in_RNA_order", "start1", "end1"],
            "products": differences}


def product_report(context):
    if not context:
        return ""
    lines = [
        "## Transcripts named in the request",
        "",
        f"The supplied annotations share {context['shared_exact_exons']} exact exon intervals. "
        "These are all the remaining intervals, including differences at transcript ends. "
        "Exon numbers follow RNA order. Genomic endpoints are one-based and inclusive.",
        "",
        "| Transcript | Exons | Intervals that differ (exon number and genomic span) |",
        "|---|---:|---|",
    ]
    for name, product in context["products"].items():
        spans = ", ".join(f"{n} ({a}–{b})" for n, a, b in product["other_exons"])
        lines.append(f"| {name} | {product['exon_count']} | {spans or 'None'} |")
    return "\n".join(lines) + "\n\n"


def _junction_edges(tx, blocks):
    """Compare the actual blocks with internal exon edges, in transcript order."""
    result = {}
    for kind in ("donor", "acceptor"):
        positions = []
        for i, (start, end) in enumerate(tx.exons, 1):
            if i == (1 if kind == "acceptor" else len(tx.exons)):
                continue  # transcript ends
            edge = start if (kind == "acceptor") == (tx.strand == "+") else end
            offset = min(max(left - edge, edge - right, 0) for left, right in blocks)
            positions.append((offset, i, edge))
        distance = min((p[0] for p in positions), default=None)
        result[kind] = {"edges_checked": len(positions), "distance_bp": distance,
                        "nearest": [{"exon": i, "base1": edge}
                                    for d, i, edge in positions if d == distance]}
    return result


def binding_context(row, reference, context=None):
    """Compare declared blocks only, without scanning for other occurrences."""
    blocks = [(b["start1"], b["end1"]) for b in row["blocks"]]
    n = sum(right - left + 1 for left, right in blocks)
    names = []
    partial, other, none, outside = {}, [], [], []
    for name, tx in reference.catalog.items():
        if contiguous_on_transcript(tx, blocks):
            names.append(name)
            continue
        # Both lists contain disjoint one-based intervals. A split site
        # excludes the gaps even if another transcript has an exon there.
        covered = sum(max(0, min(b, right) - max(a, left) + 1)
                      for a, b in blocks for left, right in tx.exons)
        if covered == n:
            other.append(name)
        elif covered:
            partial[name] = covered
        else:
            none.append(name)
            start = min(tx.exons[0][0], tx.exons[-1][0])
            stop = max(tx.exons[0][1], tx.exons[-1][1])
            if all(b < start or a > stop for a, b in blocks):
                outside.append(name)
    products = dict.fromkeys([row["transcript_id"], *(context or {}).get("products", {})])
    return {"rank": row["rank"], "transcript_id": row["transcript_id"],
            "junction_edges": {name: _junction_edges(reference.catalog[name], blocks) for name in products},
            "flanking_edges": {name: edges for name in products
                               if (edges := intron_edges(reference.catalog[name], blocks))},
            "intron": intron_location(row, reference),
            "mature_transcripts_with_exact_blocks": names,
            "exon_overlap": {"submitted_bases": n, "partial_bases": partial,
                             "all_bases_other_structure": other, "no_exonic_bases": none,
                             "outside_span": outside},
            "catalog_size": len(reference.catalog)}


def exon_overlap_summary(coverage):
    """Give the writer the counts, and details for the transcripts under review."""
    record = coverage["exon_overlap"]
    exact = set(coverage["mature_transcripts_with_exact_blocks"])
    other = set(record["all_bases_other_structure"])
    partial = record["partial_bases"]
    outside = set(record["outside_span"])
    n = record["submitted_bases"]
    checked = {
        name: {"exonic_bases": n if name in exact or name in other else partial.get(name, 0),
               "exact": name in exact, "outside_span": name in outside}
        for name in coverage["junction_edges"]}
    return {"catalog_size": coverage["catalog_size"], "submitted_bases": n,
            "exact": len(exact), "partial": len(partial), "other_structure": len(other),
            "none": len(record["no_exonic_bases"]), "outside_span": len(outside),
            "checked_transcripts": checked}


def exon_overlap_text(coverage):
    data = exon_overlap_summary(coverage)
    return (f"Across {data['catalog_size']} annotated transcripts we found {data['exact']} with the "
            f"exact blocks, {data['partial']} with partial exon overlap, {data['other_structure']} "
            f"with all bases in another arrangement and {data['none']} with no exon overlap.")


def junction_report(coverage):
    """Report direct overlap as a geometric observation, with no assumed safety margin."""
    lines = [
        "## Do the binding blocks cover an annotated splice boundary?",
        "",
        "For each transcript, distances run from the nearest bound genomic base to the exonic "
        "base at a donor or acceptor. Zero means direct overlap. A distance of one means the "
        "bases are adjacent. A positive distance cannot establish that the junction still works. "
        "The calculation excludes transcript ends and gaps between binding blocks.",
        "",
        "| Rank | Transcript | Junctions checked | Nearest donor | Nearest acceptor |",
        "|---:|---|---:|---|---|",
    ]

    def describe(side):
        if not side["nearest"]:
            return "No annotated junction"
        value = side["distance_bp"]
        label = f"{value} bp" if value else "Overlap"
        bases = ", ".join(f"exon {p['exon']} at {p['base1']}" for p in side["nearest"])
        return f"{label} ({bases})"

    for rank in coverage:
        for name, sides in rank["junction_edges"].items():
            lines.append(f"| {rank['rank']} | {name} | {sides['donor']['edges_checked']} "
                         f"| {describe(sides['donor'])} | {describe(sides['acceptor'])} |")
    return "\n".join(lines) + "\n\n"


def intron_edges(tx, blocks):
    """The two edges of the same intron need not be the two nearest edges."""
    if len(blocks) != 1:
        return None
    (left, right), = blocks
    exons = tx.exons
    for number, (previous, following) in enumerate(zip(exons, exons[1:]), 1):
        if tx.strand == "+" and previous[1] < left <= right < following[0]:
            donor, acceptor = previous[1], following[0]
        elif tx.strand == "-" and following[1] < left <= right < previous[0]:
            donor, acceptor = previous[0], following[1]
        else:
            continue
        return {"donor": {"exon": number, "base1": donor, "distance_bp": min(abs(x - donor) for x in (left, right))},
                "acceptor": {"exon": number + 1, "base1": acceptor,
                             "distance_bp": min(abs(x - acceptor) for x in (left, right))}}
    return None


def intron_location(row, reference):
    """Number bases from 1 within an annotated intron, in transcript order."""
    blocks = [(b["start1"], b["end1"]) for b in row["blocks"]]
    edges = intron_edges(reference.catalog[row["transcript_id"]], blocks)
    if not edges:
        return None
    donor = edges["donor"]
    return {"after_exon": donor["exon"], "last_exonic_base1": donor["base1"],
            "first1": donor["distance_bp"], "last1": donor["distance_bp"] + blocks[0][1] - blocks[0][0]}


def boundary_context(reference, name, point, kind):
    """Compare a recorded window center with a known transcript. Never move the center."""
    if (not isinstance(point, dict) or type(point.get("position")) is not int
            or point.get("strand", reference.strand) != reference.strand
            or point.get("chrom", reference.chrom) != reference.chrom
            or not isinstance(name, str)):
        return None
    if name not in reference.catalog:
        candidates = [k for k in reference.catalog if re.sub(r"\.\d+$", "", k) == name]
        if len(candidates) != 1:
            return None
        name, = candidates
    exons = reference.catalog[name].exons
    # An acceptor precedes an exon in RNA order. A donor follows it.
    acceptor = kind == "acceptor"
    toward_left = acceptor == (reference.strand == "+")
    offset = -1 if toward_left else 1
    for i, exon in enumerate(exons, 1):
        edge = exon[0 if toward_left else 1]
        terminal = i == (1 if acceptor else len(exons))
        distance = (point["position"] - edge) * offset
        if distance == 0:
            match = "transcript end" if terminal else "exon edge"
        elif distance == 1 and not terminal:
            match = "adjacent intronic base"
        else:
            continue
        return {"transcript_id": name, "exon": i, "base1": edge, "match": match}
    return {"transcript_id": name, "match": "other"}
