"""Build exploratory windows and check their scope and consistency."""

import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from . import programs as program_rules, runtime as runtime_services
from .runtime import _coerce_bool, _coerce_positive_int


def _collect_exploratory_splice_site_entries(structured_goal: Optional[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    from . import route_sites as routing_sites
    if not isinstance(structured_goal, dict):
        return [], ""

    sources: List[Tuple[str, Any]] = []
    splice_site_plan = structured_goal.get("splice_site_plan")
    if not (isinstance(splice_site_plan, list) and splice_site_plan):
        splice_site_plan = routing_sites._repair_splice_site_plan_from_resolved_isoforms(structured_goal)
    if isinstance(splice_site_plan, list) and splice_site_plan:
        sources.append(("splice_site_plan", splice_site_plan))

    strategy_analysis = (
        structured_goal.get("splice_strategy_analysis")
        if isinstance(structured_goal.get("splice_strategy_analysis"), dict)
        else {}
    )
    context_payload = (
        strategy_analysis.get("context_payload")
        if isinstance(strategy_analysis.get("context_payload"), dict)
        else {}
    )
    strategy_sites: List[Dict[str, Any]] = []
    for key in ("unique_splice_sites", "shared_splice_sites"):
        raw_sites = context_payload.get(key)
        if isinstance(raw_sites, list):
            strategy_sites.extend(site for site in raw_sites if isinstance(site, dict))
    if strategy_sites:
        sources.append(("splice_strategy_analysis", strategy_sites))

    isoform_transcripts = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    if isinstance(isoform_transcripts, dict) and isoform_transcripts:
        transcript_sites: List[Dict[str, Any]] = []
        uniqueness_hint = "unique" if len(isoform_transcripts) == 1 else None
        for iso_label, payload in isoform_transcripts.items():
            if not isinstance(payload, dict):
                continue
            sites = payload.get("sites") if isinstance(payload.get("sites"), list) else []
            chrom_hint = payload.get("chrom") or payload.get("metadata", {}).get("seq_region_name")
            strand_hint = payload.get("strand") or payload.get("metadata", {}).get("strand") or "+"
            for site in sites:
                if not isinstance(site, dict):
                    continue
                chrom = str(site.get("chrom") or chrom_hint or "").strip()
                strand = str(site.get("strand") or strand_hint or "+").strip() or "+"
                exon_index = site.get("exon_index")
                for site_kind in ("acceptor", "donor"):
                    position = site.get(site_kind)
                    if not isinstance(position, int):
                        continue
                    if not bool(site.get(f"{site_kind}_plan_ok", True)):
                        continue
                    transcript_sites.append(
                        {
                            "chrom": chrom,
                            "position": int(position),
                            "site": site_kind,
                            "strand": strand,
                            "label": f"{site_kind}@{int(position)}",
                            "exon_index": exon_index if isinstance(exon_index, int) else None,
                            "uniqueness": uniqueness_hint,
                            "delta_direction": None,
                            "isoform_label": str(iso_label),
                        }
                    )
        if transcript_sites:
            sources.append(("isoform_transcripts", transcript_sites))

    for source_name, raw_entries in sources:
        entries: List[Dict[str, Any]] = []
        seen: Set[Tuple[str, int, str, str]] = set()
        for raw in raw_entries if isinstance(raw_entries, list) else []:
            if not isinstance(raw, dict):
                continue
            chrom = str(raw.get("chrom") or raw.get("chromosome") or "").strip()
            site = str(raw.get("site") or "").strip().lower()
            position = raw.get("position")
            strand = str(raw.get("strand") or "+").strip() or "+"
            if not chrom or site not in {"acceptor", "donor"} or not isinstance(position, int):
                continue
            exon_indices = raw.get("exon_indices") if isinstance(raw.get("exon_indices"), dict) else {}
            exon_values = sorted({int(value) for value in exon_indices.values() if isinstance(value, int)})
            exon_index = raw.get("exon_index")
            if not isinstance(exon_index, int) and len(exon_values) == 1:
                exon_index = exon_values[0]
            key = (chrom, int(position), site, strand)
            if key in seen:
                continue
            seen.add(key)
            entries.append(
                {
                    **{key: deepcopy(raw[key]) for key in (
                        "source", "explicit_start", "explicit_end",
                        "isoform_abundance_objectives", "delta_per_isoform_scope",
                        "directional_evidence_status", "directional_evidence_note",
                    ) if key in raw},
                    "chrom": chrom,
                    "position": int(position),
                    "site": site,
                    "strand": strand,
                    "label": f"{site}@{int(position)}",
                    "exon_index": exon_index if isinstance(exon_index, int) else None,
                    "uniqueness": str(raw.get("uniqueness") or "").strip().lower()
                    or None,
                    "delta_direction": str(raw.get("delta_direction") or "")
                    .strip()
                    .lower()
                    or None,
                    "delta_per_isoform": dict(raw.get("delta_per_isoform"))
                    if isinstance(raw.get("delta_per_isoform"), dict)
                    else {},
                    "present_in": list(raw.get("present_in"))
                    if isinstance(raw.get("present_in"), list)
                    else [],
                    "absent_in": list(raw.get("absent_in"))
                    if isinstance(raw.get("absent_in"), list)
                    else [],
                    "exon_indices": dict(exon_indices) if exon_indices else {},
                    "isoform_label": str(raw.get("isoform_label") or "").strip()
                    or None,
                    "covers_all_isoforms": bool(raw.get("covers_all_isoforms"))
                    if isinstance(raw.get("covers_all_isoforms"), bool)
                    else None,
                    "pathogenic_isoforms": (
                        list(raw.get("pathogenic_isoforms"))
                        if isinstance(raw.get("pathogenic_isoforms"), list)
                        else []
                    ),
                    "beneficial_isoforms": (
                        list(raw.get("beneficial_isoforms"))
                        if isinstance(raw.get("beneficial_isoforms"), list)
                        else []
                    ),
                    "neutral_isoforms": (
                        list(raw.get("neutral_isoforms"))
                        if isinstance(raw.get("neutral_isoforms"), list)
                        else []
                    ),
                    "net_effect_hint": str(raw.get("net_effect_hint") or "")
                    .strip()
                    .lower()
                    or None,
                    "conflict_between_objectives": bool(
                        raw.get("conflict_between_objectives")
                    ),
                    "unique_to_pathogenic": bool(raw.get("unique_to_pathogenic")),
                    "unique_to_beneficial": bool(raw.get("unique_to_beneficial")),
                }
            )
        if entries:
            return entries, source_name
    return [], ""


def _exploratory_site_label(entry: Optional[Dict[str, Any]]) -> str:
    if not isinstance(entry, dict):
        return ""
    label = str(
        entry.get("canonical_label")
        or entry.get("label")
        or entry.get("site_label")
        or entry.get("label_hint")
        or ""
    ).strip()
    if label:
        return label
    site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
    position = entry.get("position")
    if site_kind in {"acceptor", "donor"} and isinstance(position, int):
        return f"{site_kind}@{int(position)}"
    return ""


def _exploratory_relevant_isoforms(structured_goal: Optional[Dict[str, Any]]) -> Set[str]:
    if not isinstance(structured_goal, dict):
        return set()
    labels: List[str] = []
    objectives = (
        structured_goal.get("splice_isoform_objectives")
        if isinstance(structured_goal.get("splice_isoform_objectives"), list)
        else []
    )
    for objective in objectives:
        if not isinstance(objective, dict):
            continue
        label = str(
            objective.get("isoform_label")
            or objective.get("transcript_label")
            or objective.get("transcript_id")
            or ""
        ).strip()
        if label:
            labels.append(label)
    if not labels:
        isoform_transcripts = (
            structured_goal.get("isoform_transcripts")
            if isinstance(structured_goal.get("isoform_transcripts"), dict)
            else {}
        )
        labels.extend(str(label).strip() for label in isoform_transcripts.keys() if str(label).strip())
    return set(labels)


def _exploratory_site_isoforms(entry: Optional[Dict[str, Any]]) -> Set[str]:
    if not isinstance(entry, dict):
        return set()
    labels: Set[str] = set()
    for source in (
        entry.get("present_in"),
        entry.get("absent_in"),
        entry.get("pathogenic_isoforms"),
        entry.get("beneficial_isoforms"),
        entry.get("neutral_isoforms"),
        entry.get("shared_isoforms"),
        entry.get("unique_isoforms"),
    ):
        if not isinstance(source, list):
            continue
        for item in source:
            text = str(item or "").strip()
            if text:
                labels.add(text)
    exon_indices = entry.get("exon_indices")
    if isinstance(exon_indices, dict):
        for iso_label in exon_indices.keys():
            text = str(iso_label or "").strip()
            if text:
                labels.add(text)
    isoform_label = str(entry.get("isoform_label") or "").strip()
    if isoform_label:
        labels.add(isoform_label)
    return labels


def _program_isoform_identity_aliases(
    structured_goal: Optional[Dict[str, Any]],
    base_program: Optional[Dict[str, Any]],
) -> Set[str]:
    """Return exact, typed labels/IDs that identify one intervention branch."""

    if not isinstance(base_program, dict):
        return set()
    aliases = {
        str(base_program.get(field) or "").strip().casefold()
        for field in ("isoform_label", "transcript_id")
        if str(base_program.get(field) or "").strip()
    }
    if not aliases and isinstance(structured_goal, dict):
        reference = structured_goal.get("default_exon_context_reference")
        reference = reference if isinstance(reference, dict) else {}

        def _exon_labels(item: Dict[str, Any]) -> Set[str]:
            labels: Set[str] = set()
            for field in ("exon_label", "exon_labels"):
                raw = item.get(field)
                values = raw if isinstance(raw, (list, tuple)) else [raw]
                labels.update(str(value).strip() for value in values if value is not None)
            return labels

        program_exons = _exon_labels(base_program)
        desired_delta = str(base_program.get("desired_delta") or "").strip().lower()
        objectives = structured_goal.get("splice_isoform_objectives")
        objectives = objectives if isinstance(objectives, list) else []
        default_match = any(
            isinstance(objective, dict)
            and objective.get("objective_scope") == "default_exon_context"
            and program_exons.issubset(_exon_labels(objective))
            and str(objective.get("desired_abundance") or "").strip().lower() == desired_delta
            for objective in objectives
        )
        transcripts = structured_goal.get("isoform_transcripts") or {}
        entry = transcripts.get(reference.get("isoform_label")) if isinstance(transcripts, dict) else None
        if (
            program_exons and desired_delta in {"increase", "decrease"} and default_match
            and program_exons.issubset(_exon_labels(reference))
            and isinstance(entry, dict) and entry.get("transcript_id") == reference.get("transcript_id")
        ):
            aliases.add(str(reference["isoform_label"]).strip().casefold())
    if not aliases or not isinstance(structured_goal, dict):
        return aliases

    transcript_ids = (
        structured_goal.get("isoform_transcript_ids")
        if isinstance(structured_goal.get("isoform_transcript_ids"), dict)
        else {}
    )
    transcripts = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    for raw_label in set(transcript_ids) | set(transcripts):
        label = str(raw_label or "").strip()
        if not label:
            continue
        raw_id = transcript_ids.get(raw_label)
        transcript = transcripts.get(raw_label)
        transcript_id = str(
            raw_id
            or (transcript.get("transcript_id") if isinstance(transcript, dict) else "")
            or ""
        ).strip()
        related = {label.casefold()}
        if transcript_id:
            related.add(transcript_id.casefold())
        # Native reference lookup may key splice evidence by the stable ID
        # while a user-locked program correctly retains its exact version.
        # Bridge only the version attested by this resolved transcript; never
        # strip an arbitrary requested version to make an unsupported match.
        metadata = transcript.get("metadata") if isinstance(transcript, dict) else None
        if isinstance(metadata, dict):
            versioned_id = str(metadata.get("versioned_id") or "").strip()
            if re.fullmatch(r"(?:ENS[A-Z]*T\d+|[NX][MR]_\d+)\.\d+", versioned_id, flags=re.IGNORECASE):
                stable_id, version = versioned_id.rsplit(".", 1)
                attested_ids = {stable_id.casefold(), versioned_id.casefold()}
                metadata_id = str(metadata.get("id") or transcript_id).strip()
                metadata_version = metadata.get("version")
                if (
                    transcript_id.casefold() in attested_ids
                    and metadata_id.casefold() in attested_ids
                    and (metadata_version is None or str(metadata_version) == version)
                ):
                    related.add(versioned_id.casefold())
        if aliases.intersection(related):
            aliases.update(related)
    return aliases


def _exploratory_site_matches_program_scope(
    entry: Optional[Dict[str, Any]],
    *,
    identity_aliases: Set[str],
    desired_delta: str,
) -> bool:
    """Match a resolved splice site to one typed route identity and direction.

    A named route may consume only evidence explicitly attached to that route's
    isoform/transcript.  Unscoped sites remain available to unscoped exploratory
    programs, but are not guessed into a named branch.
    """

    if not isinstance(entry, dict) or not identity_aliases:
        return not identity_aliases

    per_isoform = (
        entry.get("delta_per_isoform")
        if isinstance(entry.get("delta_per_isoform"), dict)
        else {}
    )
    matching_directions = {
        str(direction or "").strip().lower()
        for label, direction in per_isoform.items()
        if str(label or "").strip().casefold() in identity_aliases
    }
    matching_directions.discard("")
    if matching_directions:
        return not desired_delta or desired_delta in matching_directions

    present_identities: Set[str] = set()
    for source in (
        entry.get("present_in"),
        entry.get("pathogenic_isoforms"),
        entry.get("beneficial_isoforms"),
        entry.get("neutral_isoforms"),
    ):
        if isinstance(source, list):
            present_identities.update(
                str(item or "").strip().casefold()
                for item in source
                if str(item or "").strip()
            )
    present_identities.update(
        str(item or "").strip().casefold()
        for item in (
            entry.get("exon_indices").keys()
            if isinstance(entry.get("exon_indices"), dict)
            else []
        )
        if str(item or "").strip()
    )
    isoform_label = str(entry.get("isoform_label") or "").strip()
    if isoform_label:
        present_identities.add(isoform_label.casefold())
    if not identity_aliases.intersection(present_identities):
        return False

    entry_delta = str(entry.get("delta_direction") or "").strip().lower()
    if desired_delta and entry_delta in {"increase", "decrease"}:
        return entry_delta == desired_delta
    return True


def _explicit_target_route_binding(
    entry: Dict[str, Any],
    structured_goal: Dict[str, Any],
    base_program: Dict[str, Any],
    identity_aliases: Set[str],
    desired_delta: str,
) -> Optional[Dict[str, Any]]:
    """Bind a supplied hypothetical feature to its route, not to reference annotation.

    The materializer deliberately gives an altered transcript a distinct identity.
    Its anchors can still serve the user's route when the actual explicit target,
    model provenance, requested feature, coordinates and direction attest the link.
    Do not add the altered model as a general alias for the reference transcript.
    """
    if entry.get("source") != "explicit_splice_target" or not identity_aliases:
        return None
    targets = structured_goal.get("explicit_splice_targets")
    transcripts = structured_goal.get("isoform_transcripts")
    if not isinstance(targets, list) or not isinstance(transcripts, dict):
        return None
    program_labels = set()
    for key in ("exon_label", "exon_labels"):
        value = base_program.get(key)
        values = value if isinstance(value, list) else [value]
        program_labels.update(str(v).strip().casefold() for v in values if v is not None)
    for target in targets:
        if not isinstance(target, dict):
            continue
        model_label = str(target.get("isoform_label") or "").strip()
        model = transcripts.get(model_label)
        metadata = model.get("metadata") if isinstance(model, dict) else None
        if not isinstance(metadata, dict) or metadata.get("explicit_target_modified") is not True:
            continue
        if metadata.get("source") != "explicit_splice_target_modified":
            continue
        base_ids = {str(metadata.get(k) or "").strip().casefold()
                    for k in ("base_transcript_id", "base_isoform_label")}
        target_ids = {str(target.get(k) or "").strip().casefold()
                      for k in ("transcript_id", "base_isoform_label")}
        if not identity_aliases.intersection(base_ids).intersection(target_ids):
            continue
        target_label = target.get("requested_exon_label", target.get("exon_label"))
        if program_labels and str(target_label or "").strip().casefold() not in program_labels:
            continue
        start, end = _coerce_positive_int(target.get("start")), _coerce_positive_int(target.get("end"))
        if start is None or end is None or start == end:
            continue
        start, end = min(start, end), max(start, end)
        strand = str(target.get("strand") or "").strip()
        if strand not in {"+", "-"} or entry.get("strand") != strand:
            continue
        if not (_chrom_aliases(target.get("chrom")) & _chrom_aliases(entry.get("chrom"))):
            continue
        if (entry.get("explicit_start"), entry.get("explicit_end")) != (start, end):
            continue
        anchor = start if (entry.get("site") == "acceptor") == (strand == "+") else end
        if entry.get("position") != anchor:
            continue
        target_delta = str(target.get("desired_delta") or "").strip().lower()
        if desired_delta not in {"increase", "decrease"} or desired_delta != target_delta:
            continue
        if not _exploratory_site_matches_program_scope(
            entry, identity_aliases={model_label.casefold()}, desired_delta=desired_delta,
        ):
            continue
        return {
            "model_identity": model_label,
            "base_transcript_id": metadata.get("base_transcript_id"),
            "requested_feature": target_label,
            "chrom": target.get("chrom"), "start": start, "end": end, "strand": strand,
            "desired_delta": desired_delta,
            "source": "explicit_user_target_in_modified_transcript_model",
            "reference_annotation_verified": False,
        }
    return None


def _program_isoform_abundance_directions(structured_goal, base_program):
    """Keep an isoform's abundance separate from the program's splice event.

    Inclusion of a normal segment may decrease an unwanted shortened isoform.
    The typed outcome attached to that identity controls identity admission;
    the program's event direction is preserved for structural interpretation.
    """
    identities = _program_isoform_identity_aliases(structured_goal, base_program)
    directions = set()
    for objective in structured_goal.get('splice_isoform_objectives') or []:
        if not isinstance(objective, dict) or objective.get('objective_scope') in {'default_exon_context', 'aggregate_class'}:
            continue
        if identities & _program_isoform_identity_aliases(structured_goal, objective):
            value = objective.get('desired_abundance')
            if value in {'increase', 'decrease'}:
                directions.add(value)
    for target in structured_goal.get('evaluation_targets') or []:
        if not isinstance(target, dict) or target.get('target_type') not in {'isoform', 'transcript'}:
            continue
        if identities & _program_isoform_identity_aliases(structured_goal, target):
            value = target.get('desired_delta')
            if value in {'increase', 'decrease'}:
                directions.add(value)
    return directions


def _junction_product_reference_binding(entry, structured_goal, base_program, identity_aliases):
    """Keep a reference-scoped exon program connected to its defined products.

    The reference supplies exon geometry. Product abundance remains attached to
    the product's own identity and never becomes reference-transcript abundance.
    """
    catalog = structured_goal.get("isoform_transcripts") or {}
    requested_exons = set(base_program.get("exon_labels") or [])
    if base_program.get("exon_label") is not None:
        requested_exons.add(base_program["exon_label"])
    if not requested_exons:
        return None
    for objective in structured_goal.get("splice_isoform_objectives") or []:
        if not isinstance(objective, dict) or not objective.get("junction_changes"):
            continue
        label = objective.get("isoform_label")
        product = catalog.get(label) or {}
        metadata = product.get("metadata") or {}
        parent_label = metadata.get("base_isoform_label")
        parent = catalog.get(parent_label) or {}
        reference = objective.get("reference_accession")
        if (metadata.get("source") != "junction_defined_product"
                or metadata.get("parent_reference_accession") != reference
                or metadata.get("junction_changes") != objective["junction_changes"]
                or metadata.get("base_transcript_id") != parent.get("transcript_id")
                or not reference or reference.casefold() not in identity_aliases):
            continue
        ordinals = {target["exon_label"] for target in metadata.get("junction_exon_changes") or []
                    if target.get("requested_exon_label") in requested_exons}
        for model_label, model, direction in (
            (label, product, objective.get("desired_abundance")),
            (parent_label, parent, "context"),
        ):
            if direction not in {"increase", "decrease", "context"}:
                continue
            if not _exploratory_site_matches_program_scope(
                entry, identity_aliases={model_label.casefold()}, desired_delta=direction,
            ):
                continue
            for site in model.get("sites") or []:
                kind = entry.get("site")
                if (kind in {"acceptor", "donor"} and site.get("exon_index") in ordinals
                        and site.get(kind) == entry.get("position")
                        and site.get("strand") == entry.get("strand")
                        and _chrom_aliases(site.get("chrom")) & _chrom_aliases(entry.get("chrom"))):
                    return {"product_identity": label, "parent_reference": reference,
                            "exon_ordinal": site["exon_index"],
                            "source": "typed_junction_product_on_reference_exon"}
    return None


def _scope_exploratory_sites_to_program(
    *,
    structured_goal: Dict[str, Any],
    site_entries: List[Dict[str, Any]],
    base_program: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    identity_aliases = _program_isoform_identity_aliases(
        structured_goal,
        base_program,
    )
    if not identity_aliases:
        return [dict(entry) for entry in site_entries if isinstance(entry, dict)]
    desired_delta = str((base_program or {}).get("desired_delta") or "").strip().lower()
    abundance_directions = _program_isoform_abundance_directions(structured_goal, base_program)
    if len(abundance_directions) > 1:
        return []  # Contradictory outcomes remain unresolved.
    identity_direction = next(iter(abundance_directions), desired_delta)
    scoped = []
    for entry in site_entries:
        if not abundance_directions:
            binding = _junction_product_reference_binding(
                entry, structured_goal, base_program or {}, identity_aliases,
            )
            if binding:
                scoped.append({**entry, "junction_product_reference_binding": binding})
                continue
        if _exploratory_site_matches_program_scope(
            entry,
            identity_aliases=identity_aliases,
            desired_delta=identity_direction,
        ):
            scoped.append(dict(entry))
            continue
        binding = _explicit_target_route_binding(
            entry, structured_goal, base_program or {}, identity_aliases, desired_delta,
        )
        if binding:
            scoped.append({**entry, "explicit_target_route_binding": binding})
    if not scoped and abundance_directions:
        from ..reference_exon_identity import verified_program_reference_site
        linked = verified_program_reference_site(
            structured_goal, base_program or {}, site_entries, abundance_directions,
        )
        if linked:
            scoped.append(linked)
    return scoped


def _chrom_aliases(chrom_value: Any) -> Set[str]:
    text = str(chrom_value or "").strip()
    if not text:
        return set()
    aliases = {text}
    if text.lower().startswith("chr"):
        aliases.add(text[3:])
    else:
        aliases.add(f"chr{text}")
    return {alias for alias in aliases if alias}


def _exploratory_site_is_non_conserved(
    entry: Optional[Dict[str, Any]],
    *,
    relevant_isoforms: Set[str],
) -> bool:
    if not isinstance(entry, dict):
        return False
    if isinstance(entry.get("covers_all_isoforms"), bool):
        return not bool(entry.get("covers_all_isoforms"))

    present_labels = {
        text
        for text in (
            str(item or "").strip()
            for item in (entry.get("present_in") if isinstance(entry.get("present_in"), list) else [])
        )
        if text
    }
    absent_labels = {
        text
        for text in (
            str(item or "").strip()
            for item in (entry.get("absent_in") if isinstance(entry.get("absent_in"), list) else [])
        )
        if text
    }
    if relevant_isoforms:
        if absent_labels & relevant_isoforms:
            return True
        if present_labels:
            return not relevant_isoforms.issubset(present_labels)
        observed_labels = _exploratory_site_isoforms(entry) & relevant_isoforms
        if observed_labels:
            return not relevant_isoforms.issubset(observed_labels)

    uniqueness = str(entry.get("uniqueness") or "").strip().lower()
    if uniqueness == "unique":
        return True
    if str(entry.get("net_effect_hint") or "").strip().lower() in {
        "pathogenic_only",
        "beneficial_only",
        "conflict_between_objectives",
        "shared_with_beneficial",
        "pathogenic_shared",
        "beneficial_shared",
    }:
        return True
    if bool(entry.get("unique_to_pathogenic")) or bool(entry.get("unique_to_beneficial")):
        return True
    return False


def _exploratory_anchor_candidate_entries(
    *,
    structured_goal: Dict[str, Any],
    site_entries: List[Dict[str, Any]],
    base_program: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    from . import route_sites as routing_sites
    relevant_isoforms = _exploratory_relevant_isoforms(structured_goal)
    base_routing_candidates = None
    if (
        isinstance(base_program, dict)
        and not program_rules._program_is_exploratory_steric(base_program)
        and isinstance(base_program.get("routing_candidate_sites"), list)
    ):
        base_routing_candidates = base_program.get("routing_candidate_sites")
    site_entries_by_label = {
        _exploratory_site_label(entry): dict(entry)
        for entry in site_entries
        if isinstance(entry, dict) and _exploratory_site_label(entry)
    }
    named_route = bool(_program_isoform_identity_aliases(structured_goal, base_program))

    focused_anchor_entries: List[Dict[str, Any]] = []
    seen_focused_labels: Set[str] = set()
    for source in (
        base_routing_candidates,
        (
            ((structured_goal.get("splice_strategy_analysis") or {}).get("context_payload") or {}).get("steric_site_candidates")
            if isinstance((structured_goal.get("splice_strategy_analysis") or {}).get("context_payload"), dict)
            else None
        ),
        structured_goal.get("steric_site_candidates") if isinstance(structured_goal.get("steric_site_candidates"), list) else None,
    ):
        if not isinstance(source, list):
            continue
        for raw_entry in source:
            if isinstance(raw_entry, dict):
                label = _exploratory_site_label(raw_entry)
            else:
                label = str(raw_entry or "").strip()
            if not label or label in seen_focused_labels:
                continue
            if named_route and label not in site_entries_by_label:
                # site_entries has already been filtered by the route's typed
                # identity, direction, and site kind. Global strategy candidates
                # must not reintroduce another route's anchors through fallback.
                continue
            candidate = dict(site_entries_by_label.get(label) or (raw_entry if isinstance(raw_entry, dict) else {}))
            if not candidate:
                site_kind, position = routing_sites._routing_label_site_parts(label)
                if site_kind and isinstance(position, int):
                    candidate = {
                        "label": label,
                        "site": site_kind,
                        "position": int(position),
                    }
            if not candidate:
                continue
            candidate.setdefault("label", label)
            if relevant_isoforms and not _exploratory_site_is_non_conserved(candidate, relevant_isoforms=relevant_isoforms):
                continue
            seen_focused_labels.add(label)
            focused_anchor_entries.append(candidate)
    route_signal_entries = [
        dict(entry)
        for entry in site_entries
        if _exploratory_site_is_non_conserved(entry, relevant_isoforms=relevant_isoforms)
        and routing_sites._splice_entry_has_route_signal(entry)
    ]
    if focused_anchor_entries:
        merged_focused = list(focused_anchor_entries)
        added_route_signal = False
        for entry in route_signal_entries:
            label = _exploratory_site_label(entry)
            if not label or label in seen_focused_labels:
                continue
            seen_focused_labels.add(label)
            merged_focused.append(entry)
            added_route_signal = True
        return (
            merged_focused,
            "steric_site_candidates_plus_objective_route_signal_sites" if added_route_signal else "steric_site_candidates",
        )

    if route_signal_entries:
        return route_signal_entries, "objective_route_signal_sites"

    directional_entries = [
        dict(entry)
        for entry in site_entries
        if str(entry.get("delta_direction") or "").strip().lower() in {"increase", "decrease"}
    ]
    if directional_entries:
        return directional_entries, "directional_splice_sites"

    non_conserved_entries = [
        dict(entry)
        for entry in site_entries
        if _exploratory_site_is_non_conserved(entry, relevant_isoforms=relevant_isoforms)
    ]
    if non_conserved_entries:
        return non_conserved_entries[:3], "non_conserved_context_splice_sites"

    return [dict(entry) for entry in site_entries if isinstance(entry, dict)], "all_splice_sites"


def _exploratory_entry_overlaps_window(entry: Optional[Dict[str, Any]], window: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(entry, dict) or not isinstance(window, dict):
        return False
    chrom = str(entry.get("chrom") or "").strip()
    window_chrom = str(window.get("chrom") or "").strip()
    position = entry.get("position")
    if not chrom or not window_chrom or not isinstance(position, int):
        return False
    if not (_chrom_aliases(chrom) & _chrom_aliases(window_chrom)):
        return False
    try:
        start = int(window.get("start") or 0)
        end = int(window.get("end") or 0)
    except Exception:
        return False
    return start <= int(position) <= end


def _expand_exploratory_windows_with_local_sites(
    windows: List[Dict[str, Any]],
    site_entries: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    expanded: List[Dict[str, Any]] = []
    for window in windows:
        if not isinstance(window, dict):
            continue
        anchor_entries = window.get("site_entries") if isinstance(window.get("site_entries"), list) else []
        overlapping_entries = [
            dict(entry)
            for entry in site_entries
            if _exploratory_entry_overlaps_window(entry, window)
        ]
        if not overlapping_entries:
            overlapping_entries = [dict(entry) for entry in anchor_entries if isinstance(entry, dict)]
        overlapping_entries.sort(
            key=lambda entry: (
                int(entry.get("position") or 0),
                str(entry.get("site") or entry.get("site_kind") or ""),
                _exploratory_site_label(entry),
            )
        )
        window_copy = dict(window)
        window_copy["anchor_site_entries"] = [dict(entry) for entry in anchor_entries if isinstance(entry, dict)]
        window_copy["site_entries"] = overlapping_entries
        expanded.append(window_copy)
    return expanded


def _exploratory_window_flanks(
    *,
    structured_goal: Dict[str, Any],
    base_program: Optional[Dict[str, Any]] = None,
    default_bp: int = 200,
) -> Tuple[int, int]:
    for source in (
        base_program.get("flanks") if isinstance(base_program, dict) else None,
        structured_goal.get("flanks"),
    ):
        if not isinstance(source, dict):
            continue
        up_val = _coerce_positive_int(source.get("up"))
        down_val = _coerce_positive_int(source.get("down"))
        if up_val is not None or down_val is not None:
            return max(1, up_val or default_bp), max(1, down_val or default_bp)
    return default_bp, default_bp


def _merge_exploratory_site_windows(
    site_entries: List[Dict[str, Any]],
    *,
    up_bp: int,
    down_bp: int,
) -> List[Dict[str, Any]]:
    windows_by_chrom: Dict[str, List[Dict[str, Any]]] = {}
    for entry in site_entries:
        if not isinstance(entry, dict):
            continue
        chrom = str(entry.get("chrom") or "").strip()
        position = entry.get("position")
        if not chrom or not isinstance(position, int):
            continue
        start = max(1, int(position) - up_bp)
        end = max(start + 1, int(position) + down_bp)
        windows_by_chrom.setdefault(chrom, []).append(
            {
                "chrom": chrom,
                "start": start,
                "end": end,
                "strand_set": {str(entry.get("strand") or "+").strip() or "+"},
                "site_entries": [dict(entry)],
            }
        )

    merged_windows: List[Dict[str, Any]] = []
    for chrom, windows in windows_by_chrom.items():
        windows.sort(key=lambda item: (int(item["start"]), int(item["end"])))
        current: Optional[Dict[str, Any]] = None
        for window in windows:
            if current is None:
                current = window
                continue
            if int(window["start"]) <= int(current["end"]):
                current["end"] = max(int(current["end"]), int(window["end"]))
                current["strand_set"] = set(current["strand_set"]).union(set(window["strand_set"]))
                current["site_entries"].extend(window["site_entries"])
            else:
                merged_windows.append(current)
                current = window
        if current is not None:
            merged_windows.append(current)

    for idx, window in enumerate(merged_windows, start=1):
        site_entries_window = window.get("site_entries") if isinstance(window.get("site_entries"), list) else []
        site_labels = [
            str(entry.get("label") or f"{entry.get('site')}@{entry.get('position')}")
            for entry in site_entries_window
            if isinstance(entry, dict)
        ]
        site_kinds = sorted(
            {
                str(entry.get("site") or "").strip().lower()
                for entry in site_entries_window
                if isinstance(entry, dict) and str(entry.get("site") or "").strip().lower() in {"acceptor", "donor"}
            }
        )
        if site_kinds == ["acceptor"]:
            site_kind = "acceptor"
        elif site_kinds == ["donor"]:
            site_kind = "donor"
        else:
            site_kind = "both"
        strand_set = set(window.get("strand_set") or set())
        strand = next(iter(strand_set)) if len(strand_set) == 1 else "."
        window["window_index"] = idx
        window["site_labels"] = site_labels
        window["site_kind"] = site_kind
        window["strand"] = strand or "+"
    return merged_windows


def _derive_exploratory_steric_programs(
    *,
    structured_goal: Dict[str, Any],
    base_program: Optional[Dict[str, Any]] = None,
    delegated_site_choice: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    from . import jobs as design_jobs, route_planning
    all_site_entries, source_name = _collect_exploratory_splice_site_entries(
        structured_goal
    )
    site_entries = list(all_site_entries)
    site_entries = _scope_exploratory_sites_to_program(
        structured_goal=structured_goal,
        site_entries=site_entries,
        base_program=base_program,
    )
    matches_before_site_type = len(site_entries)
    requested_site_kind = program_rules._infer_design_program_site_kind(base_program) if isinstance(base_program, dict) else ""
    compared_sites = None
    if delegated_site_choice:
        from ..delegated_site_choice import verified_alternatives
        verified = verified_alternatives(structured_goal, base_program, site_entries, requested_site_kind)
        if verified:
            site_entries, comparison = verified
            compared_sites = {**comparison, **delegated_site_choice}
            requested_site_kind = "both"
    if requested_site_kind in {"acceptor", "donor"}:
        site_entries = [
            entry
            for entry in site_entries
            if isinstance(entry, dict)
            and str(entry.get("site") or entry.get("site_kind") or "").strip().lower() == requested_site_kind
        ]
    if not site_entries:
        identities = _program_isoform_identity_aliases(
            structured_goal,
            base_program,
        )
        if identities and all_site_entries:
            directions = _program_isoform_abundance_directions(structured_goal, base_program)
            issue = ("conflicting_directions" if len(directions) > 1 else
                     "no_matching_site_type" if matches_before_site_type else "no_matching_entry")
            context_detail = {}
            if issue == "no_matching_entry":
                from ..route_clarification import context_only_scope
                context_detail = context_only_scope(all_site_entries, identities)
            return [], {
                "status": "unresolved_named_route_scope",
                "mapping_issue": issue,
                **context_detail,
                "sites_considered": len(all_site_entries),
                "matches_before_site_type": matches_before_site_type,
                "label": str((base_program or {}).get("label") or "").strip() or None,
                "source": source_name or "splice_context",
                "program_id": str((base_program or {}).get("program_id") or "").strip()
                or None,
                "identities": sorted(identities),
                "desired_delta": str((base_program or {}).get("desired_delta") or "")
                .strip()
                .lower()
                or None,
                "site_kind": requested_site_kind or None,
            }
        return [], {}

    anchor_entries, anchor_source = _exploratory_anchor_candidate_entries(
        structured_goal=structured_goal,
        site_entries=site_entries,
        base_program=base_program,
    )
    if not anchor_entries:
        return [], {}

    anchor_review = None
    if (source_name == "splice_site_plan" and anchor_source == "directional_splice_sites"
            and not delegated_site_choice and structured_goal.get("preservation_targets")):
        from ..exploratory_protection import review_centers
        anchor_review = review_centers(
            structured_goal, base_program, anchor_entries,
            runtime=runtime_services._goal_runtime_module(), direction_for=route_planning._routing_context_expected_site_direction,
        )
        if anchor_review:
            excluded = set(anchor_review["excluded_centers"])
            anchor_entries = [row for row in anchor_entries if _exploratory_site_label(row) not in excluded]

    up_bp, down_bp = _exploratory_window_flanks(structured_goal=structured_goal, base_program=base_program)
    merged_windows = _merge_exploratory_site_windows(anchor_entries, up_bp=up_bp, down_bp=down_bp)
    merged_windows = _expand_exploratory_windows_with_local_sites(merged_windows, site_entries)
    if not merged_windows:
        return [], {}

    base = dict(base_program) if isinstance(base_program, dict) else {}
    base_label = str(
        base.get("label")
        or base.get("objective")
        or structured_goal.get("target_context")
        or "Exploratory steric splice window"
    ).strip()
    base_objective = str(base.get("objective") or "").strip()
    base_program_id = str(base.get("program_id") or "").strip() or "steric_exploratory"
    run_splice_eval = design_jobs._design_request_requires_splice_eval(base, fallback_goal=structured_goal)
    run_splice_router = design_jobs._design_request_requires_splice_router(base, fallback_goal=structured_goal)
    desired_effect = base.get("desired_effect") if base.get("desired_effect") is not None else structured_goal.get("desired_effect")
    exon_label = base.get("exon_label") if isinstance(base.get("exon_label"), int) else structured_goal.get("exon_label")
    focus_exons_only = _coerce_bool(base.get("focus_exons_only"))
    if focus_exons_only is None:
        focus_exons_only = _coerce_bool(structured_goal.get("focus_exons_only"))

    aggregated_rows: List[List[Any]] = []
    aggregated_site_labels: List[str] = []
    site_kind_values: Set[str] = set()
    window_summaries: List[Dict[str, Any]] = []
    for idx, window in enumerate(merged_windows, start=1):
        window_site_entries = window.get("site_entries") if isinstance(window.get("site_entries"), list) else []
        anchor_site_entries = window.get("anchor_site_entries") if isinstance(window.get("anchor_site_entries"), list) else []
        site_labels = list(
            dict.fromkeys(
                _exploratory_site_label(entry)
                for entry in window_site_entries
                if isinstance(entry, dict) and _exploratory_site_label(entry)
            )
        )
        anchor_site_labels = list(
            dict.fromkeys(
                _exploratory_site_label(entry)
                for entry in anchor_site_entries
                if isinstance(entry, dict) and _exploratory_site_label(entry)
            )
        )
        short_site_labels = anchor_site_labels or site_labels
        short_sites = ", ".join(short_site_labels[:3])
        if len(short_site_labels) > 3:
            short_sites = f"{short_sites} +{len(short_site_labels) - 3} more"
        short_sites = short_sites or f"window_{idx:02d}"
        region_label = _slugify_job_id(f"{base_program_id}_explore_{idx:02d}", "steric_region")
        aggregated_rows.append(
            [
                str(window.get("chrom") or ""),
                max(0, int(window.get("start") or 1) - 1),
                int(window.get("end") or 1),
                region_label,
                0,
                str(window.get("strand") or "+"),
            ]
        )
        aggregated_site_labels.extend(str(label) for label in site_labels if str(label).strip())
        window_site_kinds = sorted(
            {
                str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
                for entry in window_site_entries
                if isinstance(entry, dict) and str(entry.get("site") or entry.get("site_kind") or "").strip().lower() in {"acceptor", "donor"}
            }
        )
        if window_site_kinds == ["acceptor"]:
            site_kind = "acceptor"
        elif window_site_kinds == ["donor"]:
            site_kind = "donor"
        else:
            site_kind = "both"
        if site_kind in {"acceptor", "donor", "both"}:
            site_kind_values.add(site_kind)
        window_summaries.append(
            {
                "window_index": idx,
                "label_hint": short_sites,
                "site_labels": list(site_labels),
                "anchor_site_labels": list(anchor_site_labels),
                "site_kind": site_kind or "both",
                "chrom": str(window.get("chrom") or ""),
                "start": int(window.get("start") or 0),
                "end": int(window.get("end") or 0),
                "strand": str(window.get("strand") or "+"),
            }
        )

    if not aggregated_rows:
        return [], {}

    unique_site_labels = list(dict.fromkeys(aggregated_site_labels))
    anchor_site_labels = list(
        dict.fromkeys(
            _exploratory_site_label(entry)
            for entry in anchor_entries
            if isinstance(entry, dict) and _exploratory_site_label(entry)
        )
    )
    anchor_site_records = [
        {
            "chrom": str(entry.get("chrom") or "").strip(),
            "position": int(entry["position"]),
            "site_kind": str(entry.get("site") or entry.get("site_kind") or "")
            .strip()
            .lower(),
            "strand": str(entry.get("strand") or "+").strip() or "+",
        }
        for entry in anchor_entries
        if isinstance(entry, dict)
        and str(entry.get("chrom") or "").strip()
        and isinstance(entry.get("position"), int)
        and str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
        in {"acceptor", "donor"}
    ]
    base_routing_candidates = None
    if not program_rules._program_is_exploratory_steric(base) and isinstance(base.get("routing_candidate_sites"), list):
        base_routing_candidates = base.get("routing_candidate_sites")
    routing_candidate_labels: List[str] = []
    seen_routing_labels: Set[str] = set()
    for source in (
        base_routing_candidates,
        (
            ((structured_goal.get("splice_strategy_analysis") or {}).get("context_payload") or {}).get("steric_site_candidates")
            if isinstance((structured_goal.get("splice_strategy_analysis") or {}).get("context_payload"), dict)
            else None
        ),
        structured_goal.get("steric_site_candidates") if isinstance(structured_goal.get("steric_site_candidates"), list) else None,
    ):
        if not isinstance(source, list):
            continue
        for entry in source:
            if isinstance(entry, dict):
                label = str(
                    entry.get("canonical_label")
                    or entry.get("label")
                    or entry.get("site_label")
                    or entry.get("label_hint")
                    or ""
                ).strip()
            else:
                label = str(entry or "").strip()
            if not label or label in seen_routing_labels or label not in unique_site_labels:
                continue
            seen_routing_labels.add(label)
            routing_candidate_labels.append(label)
    for label in anchor_site_labels:
        if label in seen_routing_labels:
            continue
        if unique_site_labels and label not in unique_site_labels:
            continue
        seen_routing_labels.add(label)
        routing_candidate_labels.append(label)
    if not routing_candidate_labels:
        routing_candidate_labels = list(anchor_site_labels or unique_site_labels)
    if site_kind_values == {"acceptor"}:
        site_kind = "acceptor"
    elif site_kind_values == {"donor"}:
        site_kind = "donor"
    else:
        site_kind = "both"

    window_preview = ", ".join(
        summary.get("label_hint") or f"window_{idx:02d}"
        for idx, summary in enumerate(window_summaries[:3], start=1)
    )
    if len(window_summaries) > 3:
        window_preview = f"{window_preview} +{len(window_summaries) - 3} more"
    objective = base_objective or (
        f"Exploratory steric splice-modulation windows covering {window_preview or len(window_summaries)} regions"
    )
    note_bits = [
        ("Checked site eligibility before choosing search regions. Distant protected sites remain unmeasured."
         if anchor_review else
         "Derived exploratory steric windows from non-conserved splice-site anchors and local overlapping splice sites."),
        f"Source={source_name or 'splice_context'}.",
        f"Anchor_source={anchor_source or 'splice_context'}.",
        f"Window_count={len(window_summaries)}.",
        f"Anchor_sites={', '.join(anchor_site_labels)}." if anchor_site_labels else "",
        f"Candidate_sites={', '.join(unique_site_labels)}." if unique_site_labels else "",
    ]
    # A derived targeting window is still the same requested program. Start
    # from the audited program so derivation cannot erase explicit constraints
    # or semantics; overwrite only fields that this materialization computes.
    derived_program: Dict[str, Any] = deepcopy(base)
    derived_program.update(
        {
            "program_id": f"{base_program_id}_explore",
            "label": base_label,
            "modality": "steric",
            "intent": str(
                base.get("intent")
                or structured_goal.get("intent")
                or "splice_modulation"
            )
            .strip()
            .lower()
            or "splice_modulation",
            "objective": objective,
            "run_splice_eval": run_splice_eval,
            "run_splice_router": run_splice_router,
            "site_kind": site_kind,
            "site_context": "site_window",
            "targeting_policy": "exploratory_derived",
            "region_rows": aggregated_rows,
            "candidate_sites": unique_site_labels,
            "routing_candidate_sites": routing_candidate_labels,
            "anchor_sites": anchor_site_labels,
            "anchor_site_records": anchor_site_records,
            "window_summaries": window_summaries,
            "parent_program_id": str(base.get("program_id") or "").strip() or None,
            "selection_source": source_name or "splice_context",
            "notes": " ".join(bit for bit in note_bits if bit),
        }
    )
    for shared_key in (
        "region_constraints",
        "rbp_binding",
        "motif_tiling",
        "aso_overlap_requirement",
        "strand_mode",
        "target_level",
        "chemistry",
    ):
        shared_value = deepcopy(base.get(shared_key))
        if shared_value in (None, "", [], {}):
            shared_value = deepcopy(structured_goal.get(shared_key))
        if shared_value not in (None, "", [], {}):
            derived_program[shared_key] = shared_value
    if desired_effect:
        derived_program["desired_effect"] = desired_effect
    if isinstance(exon_label, int):
        derived_program["exon_label"] = int(exon_label)
    if focus_exons_only is not None:
        derived_program["focus_exons_only"] = bool(focus_exons_only)

    derivation_meta = {
        "source": source_name or "splice_context",
        "anchor_source": anchor_source or "splice_context",
        **({"anchor_review": anchor_review} if anchor_review else {}),
        "window_count": len(merged_windows),
        "site_count": len(unique_site_labels),
        "site_labels": list(unique_site_labels),
        "anchor_site_count": len(anchor_site_labels),
        "anchor_site_labels": list(anchor_site_labels),
        "anchor_site_records": deepcopy(anchor_site_records),
        "up_bp": up_bp,
        "down_bp": down_bp,
        "parent_program_id": str(base.get("program_id") or "").strip() or None,
        "targeting_policy": "exploratory_derived",
    }
    if compared_sites:
        if site_kind != "both" or len(anchor_site_records) != 2:
            # The anchor stage can apply additional restrictions. Keep the
            # original branch if it did not retain the verified pair.
            return _derive_exploratory_steric_programs(
                structured_goal=structured_goal, base_program=base_program,
            )
        derived_program["label"] = "Acceptor and donor comparison"
        derived_program["objective"] = (
            f"Compare the two boundaries of the same exon for {compared_sites['desired_effect']} "
            f"on {compared_sites['reference_transcript_id']}."
        )
        if derived_program.get("target_type") in ("splice_donor", "splice_acceptor"):
            derived_program.pop("target_type")
        derived_program["delegated_site_comparison"] = {
            key: val for key, val in compared_sites.items() if key != "quote"
        }
        derivation_meta["delegated_site_comparison"] = deepcopy(compared_sites)
    explicit_bindings = []
    for entry in anchor_entries:
        binding = entry.get("explicit_target_route_binding")
        if isinstance(binding, dict) and binding not in explicit_bindings:
            explicit_bindings.append(deepcopy(binding))
    if explicit_bindings:
        derived_program["explicit_target_model_bindings"] = explicit_bindings
        derivation_meta["explicit_target_model_bindings"] = deepcopy(explicit_bindings)
    junction_bindings = []
    for entry in site_entries:
        binding = entry.get("junction_product_reference_binding")
        if binding and binding not in junction_bindings:
            junction_bindings.append(deepcopy(binding))
    if junction_bindings:
        derived_program["junction_product_reference_bindings"] = junction_bindings
        derivation_meta["junction_product_reference_bindings"] = deepcopy(junction_bindings)
    for entry in anchor_entries:
        binding = entry.get("reference_exon_binding")
        if binding:
            derived_program["reference_exon_binding"] = deepcopy(binding)
            derivation_meta["reference_exon_binding"] = deepcopy(binding)
    return [derived_program], derivation_meta


def _canonical_splice_anchor_signature(
    program: Optional[Dict[str, Any]],
) -> Tuple[Tuple[str, int, str, str], ...]:
    """Return the typed splice anchors actually selected for one design route."""

    if not isinstance(program, dict):
        return ()
    raw_records = (
        program.get("anchor_site_records")
        if isinstance(program.get("anchor_site_records"), list)
        else []
    )
    anchors: Set[Tuple[str, int, str, str]] = set()
    for record in raw_records:
        if not isinstance(record, dict):
            continue
        chrom = str(record.get("chrom") or "").strip().casefold()
        if chrom.startswith("chr"):
            chrom = chrom[3:]
        position = record.get("position")
        site_kind = (
            str(record.get("site_kind") or record.get("site") or "").strip().lower()
        )
        strand = str(record.get("strand") or "+").strip() or "+"
        if chrom and isinstance(position, int) and site_kind in {"acceptor", "donor"}:
            anchors.add((chrom, int(position), site_kind, strand))
    return tuple(sorted(anchors))


def _opposing_named_splice_route_collisions(
    structured_goal: Optional[Dict[str, Any]],
    programs: Any,
) -> List[Dict[str, Any]]:
    """Detect distinct opposing isoform routes collapsed onto identical anchors."""

    if not isinstance(structured_goal, dict) or not isinstance(programs, list):
        return []
    scoped_routes: List[Dict[str, Any]] = []
    for program in programs:
        if not isinstance(program, dict) or program_rules._program_modality(program) != "steric":
            continue
        direction = str(program.get("desired_delta") or "").strip().lower()
        abundance_directions = _program_isoform_abundance_directions(structured_goal, program)
        if len(abundance_directions) == 1:
            direction = next(iter(abundance_directions))
        identities = _program_isoform_identity_aliases(structured_goal, program)
        anchors = _canonical_splice_anchor_signature(program)
        if direction not in {"increase", "decrease"} or not identities or not anchors:
            continue
        scoped_routes.append(
            {
                "program_id": str(program.get("program_id") or "").strip(),
                "label": str(program.get("label") or "").strip(),
                "direction": direction,
                "identities": sorted(identities),
                "anchors": anchors,
            }
        )

    collisions: List[Dict[str, Any]] = []
    for left_index, left in enumerate(scoped_routes):
        for right in scoped_routes[left_index + 1 :]:
            if left["direction"] == right["direction"]:
                continue
            if set(left["identities"]).intersection(right["identities"]):
                continue
            if left["anchors"] != right["anchors"]:
                continue
            collisions.append(
                {
                    "left_program_id": left["program_id"],
                    "left_label": left["label"],
                    "left_direction": left["direction"],
                    "left_identities": left["identities"],
                    "right_program_id": right["program_id"],
                    "right_label": right["label"],
                    "right_direction": right["direction"],
                    "right_identities": right["identities"],
                    "anchors": [
                        {
                            "chrom": chrom,
                            "position": position,
                            "site_kind": site_kind,
                            "strand": strand,
                        }
                        for chrom, position, site_kind, strand in left["anchors"]
                    ],
                }
            )
    return collisions


def _slugify_job_id(value: Any, prefix: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(value or "").strip()).strip("_").lower()
    if not slug:
        slug = prefix
    if not slug.startswith(prefix):
        slug = f"{prefix}_{slug}"
    return slug[:96]
