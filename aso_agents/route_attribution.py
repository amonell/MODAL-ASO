"""Keep the model's returned ranking distinct from the order of the execution plan."""

DECISION_FIELDS = ("ranking_source", "model_disposition", "model_exclusion_reason", "llm_route_rank")
COUNT_FIELDS = ("model_ranked_count", "rule_added_count", "unattributed_count")


def exclusion_reasons(rows):
    """Keep the direction in the key. Rejecting the reverse action says nothing about this one."""
    if not isinstance(rows, list):
        return {}
    return {(str(item.get("label") or "").strip(), str(item.get("direction") or "").strip().lower()):
            str(item.get("reason") or "").strip() for item in rows if isinstance(item, dict)}


def model_rank(value):
    """Read the rank as supplied. Do not infer one from a list position."""
    if type(value) is int:
        return value if value > 0 else None
    if isinstance(value, str) and value.strip().isdecimal():
        try:
            rank = int(value)
        except ValueError:
            return None
        return rank if rank > 0 else None
    return None


def record_decision(entry, key, *, ranked, model, exclusions, rank=None):
    """Stamp a newly copied entry. Never carry an old model rank onto a rule-added option."""
    for field in (*DECISION_FIELDS, "ranking_model"):
        entry.pop(field, None)
    if ranked:
        entry.update(ranking_source="model", model_disposition="ranked", ranking_model=model)
        if (assigned := model_rank(rank)) is not None:
            entry["llm_route_rank"] = assigned
    else:
        entry.update(ranking_source="rule", model_disposition="excluded" if key in exclusions else "unranked")
    if exclusions.get(key):
        entry["model_exclusion_reason"] = exclusions[key]


def decision_label(entry):
    """Describe the saved source without inferring one from a model name or a list position."""
    if entry.get("ranking_source") == "rule":
        if entry.get("model_disposition") == "excluded":
            return "Added by MODAL-ASO after the model excluded it"
        return "Added by MODAL-ASO for review"
    if entry.get("ranking_source") == "model":
        rank = entry.get("llm_route_rank")
        return f"Model rank {rank}" if type(rank) is int and rank > 0 else "Ranked by the model"
    return ""


def attribution(goals):
    """Count only the supplied goals, after any filtering or step limit."""
    sources = [g.get("ranking_source") for g in goals if isinstance(g, dict)]
    ranked = sources.count("model")
    added = sources.count("rule")
    unknown = len(sources) - ranked - added
    if not sources or unknown:
        mode = "unknown"
    elif ranked and added:
        mode = "mixed"
    else:
        mode = "llm" if ranked else "rules"
    return {"mode": mode, "model_ranked_count": ranked, "rule_added_count": added,
            "unattributed_count": unknown}


def summary_metadata(goals):
    goals = list(goals)
    counts = attribution(goals)
    mode = counts.pop("mode")
    models = {g.get("ranking_model") for g in goals if isinstance(g, dict)
              and g.get("ranking_source") == "model" and isinstance(g.get("ranking_model"), str)
              and g.get("ranking_model")}
    return {"ranking_mode": mode, **counts,
            "llm_ranked_routes": counts["model_ranked_count"] > 0,
            "ranking_model": next(iter(models)) if len(models) == 1 else None}
