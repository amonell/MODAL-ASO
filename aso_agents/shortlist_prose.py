"""Check report language without changing the evidence to satisfy a style preference."""

SUMMARY_LIMIT = "Use at most two sentences and 60 words for the panel summary."
UNCHANGED = (
    "The requested correction left the draft unchanged. "
    "Correct the flagged wording or add the evidence needed to support it."
)


def sentence_count(text):
    return sum(c in ".!?" and (i + 1 == len(text) or text[i + 1].isspace()) for i, c in enumerate(text))


def prose_issue(text, *, summary=False, context=None):
    """Flag internal notation, missing context, overclaims and summary limits."""
    lower = text.casefold()
    for token in text.split():
        word = token.strip(".,;:()[]'\"`").partition("=")[0]
        parts = word.split("_")
        accession = len(parts) == 2 and parts[0].isupper() and parts[1].isdigit()
        if (
            word != (context or {}).get("gene_symbol")
            and len(parts) > 1
            and not accession
            and all(part.isalnum() for part in parts)
        ):
            return "Replace internal field names and status codes with their plain biological meaning; retain the recorded values."
    if summary and (len(text.split()) > 60 or sentence_count(text) > 2):
        return SUMMARY_LIMIT
    if "null" in {word.strip(".,;:()") for word in lower.split()}:
        return "Describe the missing measurement as unavailable; omit the storage value null."
    if any(term in lower for term in ("selection rank", "native rank", "original rank")):
        return (
            "Explain the choice using its biological placement and supporting predictions or measurements. "
            "Keep pre-existing numerical ranks in the detailed data; they do not explain the recommendation."
        )
    # Biological support is checked by the evidence audit. A word such as
    # "selectivity" also occurs in legitimate goals and uncertainty statements;
    # its presence alone cannot establish an unsupported preference.
    if summary and (
        any(
            marker in lower
            for marker in (
                " nt upstream",
                " nt downstream",
                " nucleotides upstream",
                " nucleotides downstream",
                " bases upstream",
                " bases downstream",
                "directional mean",
            )
        )
        or any(
            word.strip(".,;:()").startswith("aso") and word.strip(".,;:()")[3:].isdigit()
            for word in lower.split()
        )
    ):
        return (
            "Keep the panel summary to the shared biological approach and main uncertainty. "
            "Place individual ASO comparisons, numerical scores and positional offsets "
            "in the corresponding candidate details, with their recorded reference points."
        )
    if any(marker in lower for marker in ("donor@", "acceptor@")):
        return (
            "Use the recorded biological splice-site name, or write its position in words. "
            "Keep internal site identifiers out of the explanation."
        )
    if any(
        word.strip(".,;:()").endswith("-mm") and word.strip(".,;:()")[:-3].isdigit()
        for word in lower.split()
    ):
        return "Write the number of sequence mismatches in words instead of using the abbreviation mm."
    if {word.strip(".,;:()") for word in lower.split()} & {
        "unavoidable",
        "inevitable",
        "guaranteed",
        "clean",
    }:
        return (
            "State the recorded sequence match, motif finding or prediction directly. "
            "Describe cellular effects according to measured activity in the evidence, "
            "and leave unmeasured effects unresolved."
        )
    return None


def style_notes(result):
    """Locate optional copy edits in the final report. A note carries no evidence verdict."""
    fields = [("panel", field, result[field]) for field in ("summary", "size_reason")]
    fields.extend(
        (candidate_id, field, row[field])
        for candidate_id, row in result["recommendations"].items()
        for field in ("why_chosen", "tradeoff", "panel_role")
    )
    return [
        {"candidate_id": key, "field": field, "kind": "contrastive_phrasing"}
        for key, field, text in fields
        if any(marker in text.casefold() for marker in (", not ", "; not ", " rather than "))
    ]
