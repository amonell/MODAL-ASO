"""Explain the two recorded stages of a provisional ranking without changing selection."""
from bisect import bisect_right
from collections import defaultdict
from math import isfinite

from .candidate_assessment import evidence_sort_key, rank_candidates, search_comparison_scope
from .candidate_export_evidence import candidate_context_key
from .candidate_presentation import molecule_key


def _measured_counts(row):
    assessment = row.get("candidate_assessment") or {}
    screen = assessment.get("off_target") or {}
    counts = screen.get("counts_by_mismatch")
    budget = screen.get("mismatch_budget")
    if (
        assessment.get("selection_eligible") is not True
        or screen.get("status") != "complete_within_declared_scope"
        or screen.get("unit") not in ("genes", "loci")
        or not screen.get("references_by_species")
        or type(budget) is not int
        or budget < 0
        or not isinstance(counts, (list, tuple))
        or len(counts) <= budget
        or any(v is not None for v in counts[budget + 1 :])
    ):
        return None
    values = counts[: budget + 1]
    if not all(type(v) in (int, float) and isfinite(v) and v >= 0 and int(v) == v for v in values):
        return None
    return tuple(int(v) for v in values)


def _difference(current, previous, unit):
    for mismatches, (value, other) in enumerate(zip(current, previous, strict=True)):
        if value == other:
            continue
        if value > other:
            return None
        what = "genomic locations" if unit == "loci" else "genes"
        matching = (
            "matching exactly"
            if not mismatches
            else ("with one mismatch" if mismatches == 1 else f"with {mismatches} mismatches")
        )
        return {
            "mismatches": mismatches,
            "count": value,
            "other_count": other,
            "description": f"{what} {matching}",
        }
    return None


def provisional_order(pool, selected, status):
    """Reproduce the comparison within one eligible splice route and search scope.

    Positions here precede panel constraints. Do not infer how a model picked a
    panel, compare unrelated routes, or treat absent measurements as zero.
    """
    if status not in {"unavailable", "skipped", "pending"} or not selected:
        return {}
    wanted = {candidate_context_key(row) for row in selected}
    groups = defaultdict(list)
    for index, row in enumerate(pool):
        # with_native_ranks has already checked the saved numeric ranking key.
        if (
            row.get("native_rank_basis") != "recommendation_key_descending_within_route"
            or type(row.get("native_rank")) is not int
            or not row.get("route_label")
            or not (row.get("job_id") or row.get("ranking_scope"))
            or (row.get("oligoai_evaluation") or {}).get("required_mature_transcripts")
        ):
            continue
        counts = _measured_counts(row)
        if counts is None:
            continue
        groups[(row.get("job_id"), row["route_label"], search_comparison_scope(row))].append(
            (index, row, counts)
        )
    result = {}
    for members in groups.values():
        n = len(members)
        if n < 2 or len({molecule_key(row) for _, row, _ in members}) != n:
            continue
        if len({row["native_rank"] for _, row, _ in members}) != n:
            continue
        if not any(candidate_context_key(row) in wanted for _, row, _ in members):
            continue
        members.sort(key=lambda item: item[1]["native_rank"])
        ordered = rank_candidates([row for _, row, _ in members])
        positions = {id(row): i for i, row in enumerate(ordered, 1)}
        alternatives = defaultdict(list)
        for before, (index, row, counts) in enumerate(members, 1):
            # Cite the highest prediction passed due to the match counts.
            # Keeping only increasing maxima makes this a binary search.
            earlier = alternatives[evidence_sort_key(row)]
            i = bisect_right(earlier, counts, key=lambda item: item[-1])
            other = earlier[i] if i < len(earlier) else None
            if not earlier or counts > earlier[-1][-1]:
                earlier.append((before, index, row, counts))
            key = candidate_context_key(row)
            if key not in wanted:
                continue
            after = positions[id(row)]
            unit = row["candidate_assessment"]["off_target"]["unit"]
            note = (
                f"We compared {n:,} eligible ASOs for this splice site using the same search settings. "
                f"This ASO ranked {before:,} by splice prediction and {after:,} after we considered "
                "the site protections, sequence matches and motif flags. "
                "Both ranks come before we apply the panel requirements."
            )
            record = {
                "prediction_position": before,
                "screen_position": after,
                "comparable_count": n,
                "source_row": index,
                "unit": unit,
                "counts": list(counts),
            }
            # Cite an actual reversal. Earlier criteria have to tie and
            # the first differing count must favor the displayed candidate.
            if other and positions[id(other[2])] > after:
                prior_rank, other_index, _, other_counts = other
                difference = _difference(counts, other_counts, unit)
                if difference:
                    record["comparison"] = {
                        **difference,
                        "source_row": other_index,
                        "prediction_position": prior_rank,
                    }
                    note += (
                        f" It moved ahead of the ASO ranked {prior_rank:,} by prediction because "
                        f"the search found fewer {difference['description']} "
                        f"({difference['count']:,} versus {difference['other_count']:,})."
                    )
            record["explanation"] = note
            result[key] = record
    return result
