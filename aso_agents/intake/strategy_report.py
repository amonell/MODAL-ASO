"""Prepare the strategy analysis and its saved evidence."""

import json
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from aso_agents.goal_contract import canonical_gapmer_programs_exclude_splicing
from aso_agents.model_defaults import DEFAULT_MODEL
from aso_agents.preservation_context import preservation_reference_context, preserved_catalog_labels
from aso_agents.splice_strategy_agent import (
    generate_splice_strategy_report, resolve_mixed_junction_directions,
)


def _generate_splice_strategy_analysis(
    structured_goal: Optional[Dict[str, Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    splice_plan: List[Dict[str, Any]],
    isoform_objectives: Optional[List[Dict[str, Any]]],
    user_request: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    from . import splice_sites as site_mapping, strategy as strategy_rules
    if canonical_gapmer_programs_exclude_splicing(structured_goal):
        return None
    if not isoform_transcripts or not splice_plan:
        return None

    intent = (structured_goal.get("intent") or "").lower() if isinstance(structured_goal, dict) else ""
    gene_wide_exons = structured_goal.get("gene_wide_exons") if isinstance(structured_goal, dict) else None
    gene_wide_mode = bool(gene_wide_exons)
    isoform_knockdown_targets = intent == "knockdown" and bool(isoform_objectives) and not gene_wide_mode

    conservation_by_exon: Dict[Tuple[str, str, int, int], float] = {}
    if isinstance(gene_wide_exons, dict):
        total_txs = 0
        try:
            total_txs = int(gene_wide_exons.get("transcript_count") or 0)
        except Exception:
            total_txs = 0

        def _strand_char(value: Any, default: str = "+") -> str:
            try:
                if int(value) == -1:
                    return "-"
            except Exception:
                pass
            text = str(value).strip()
            if text == "-":
                return "-"
            if text in {"+", "1"}:
                return "+"
            return default

        for exon in gene_wide_exons.get("exons") or []:
            try:
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                continue
            chrom = str(exon.get("chrom") or gene_wide_exons.get("chrom_hint") or "")
            strand = _strand_char(exon.get("strand") or gene_wide_exons.get("strand_hint") or "+")
            score: Optional[float] = None
            for field in ("expression_fraction", "fraction"):
                value = exon.get(field)
                if value is None:
                    continue
                try:
                    score = float(value)
                    break
                except Exception:
                    continue
            if score is None:
                freq = exon.get("frequency")
                try:
                    freq_val = float(freq) if freq is not None else None
                    if freq_val is not None and total_txs:
                        score = freq_val / float(total_txs)
                except Exception:
                    score = None
            if score is None:
                continue
            key = (chrom, strand, start, end)
            key_norm = (chrom, strand, min(start, end), max(start, end))
            conservation_by_exon[key] = score
            conservation_by_exon[key_norm] = score

    def _conservation_for_site(site_entry: Dict[str, Any]) -> Optional[float]:
        """Return conservation score for a site based on exon start/end matching gene-wide rankings."""
        if not conservation_by_exon:
            return None
        exon_idx_map = site_entry.get("exon_indices") or {}
        for iso_label in site_entry.get("present_in") or []:
            idx = exon_idx_map.get(iso_label)
            if not isinstance(idx, int):
                continue
            iso_entry = isoform_transcripts.get(iso_label) if isinstance(isoform_transcripts, dict) else None
            if not isinstance(iso_entry, dict):
                continue
            exons_tx = iso_entry.get("exons_tx") or []
            for exon in exons_tx:
                try:
                    exon_idx = int(exon.get("index"))
                except Exception:
                    continue
                if exon_idx != idx:
                    continue
                try:
                    start = int(exon.get("start"))
                    end = int(exon.get("end"))
                except Exception:
                    continue
                chrom_val = exon.get("seq_region_name") or iso_entry.get("chrom") or (gene_wide_exons.get("chrom_hint") if gene_wide_mode and gene_wide_exons else None)
                strand_val = exon.get("strand") or iso_entry.get("strand") or (gene_wide_exons.get("strand_hint") if gene_wide_mode and gene_wide_exons else None)
                strand_char = "-" if str(strand_val).strip() in {"-", "-1"} else "+"
                chrom_str = str(chrom_val) if chrom_val is not None else ""
                candidates = [
                    (chrom_str, strand_char, start, end),
                    (chrom_str, strand_char, min(start, end), max(start, end)),
                ]
                for key in candidates:
                    if key in conservation_by_exon:
                        return conservation_by_exon[key]
        return None

    unique_sites = [entry for entry in splice_plan if (entry.get("uniqueness") or "").lower() == "unique"]
    fallback_sites = [entry for entry in splice_plan if entry not in unique_sites]
    if not unique_sites and not fallback_sites:
        return None

    transcript_context: Dict[str, Optional[str]] = {}
    for iso_label, details in isoform_transcripts.items():
        if not isinstance(details, dict):
            continue
        tid = details.get("transcript_id") or details.get("id")
        transcript_context[iso_label] = tid if tid is None or isinstance(tid, str) else str(tid)

    all_sites = unique_sites + fallback_sites
    def _sort_key(site: Dict[str, Any]) -> tuple:
        chrom = site.get("chrom")
        position = site.get("position")
        site_kind = site.get("site")
        # unique sites should appear first to highlight isoform-specific leverage
        uniqueness_rank = 0 if (site.get("uniqueness") or "").lower() == "unique" else 1
        return (uniqueness_rank, str(chrom), int(position) if isinstance(position, int) else 0, str(site_kind))

    ordered_sites = sorted(all_sites, key=_sort_key)

    isoform_direction_map: Dict[str, str] = {}
    increase_isoforms: List[str] = []
    decrease_isoforms: List[str] = []
    if isoform_objectives:
        for objective in isoform_objectives:
            label = objective.get("isoform_label")
            desired = (objective.get("desired_abundance") or "").strip().lower()
            if not label or desired not in {"increase", "decrease"}:
                continue
            label_str = str(label)
            isoform_direction_map[label_str] = desired
            if desired == "increase":
                increase_isoforms.append(label_str)
            else:
                decrease_isoforms.append(label_str)

    def _site_label_hint(site_entry: Dict[str, Any]) -> str:
        chrom_raw = site_entry.get("chrom")
        chrom_str = str(chrom_raw).strip() if chrom_raw is not None else ""
        if chrom_str and not chrom_str.lower().startswith("chr"):
            chrom_part = f"chr{chrom_str}"
        else:
            chrom_part = chrom_str or "chr?"
        position = site_entry.get("position")
        site_kind = site_entry.get("site") or "junction"
        iso_labels = site_entry.get("present_in") or []
        if iso_labels:
            iso_part = "/".join(str(lbl) for lbl in iso_labels)
        else:
            iso_part = "shared"
        return f"{iso_part}:{site_kind}@{chrom_part}_{position}"

    protected_set = preserved_catalog_labels(structured_goal or {}, isoform_transcripts)
    beneficial_set: Set[str] = set(increase_isoforms) | protected_set
    pathogenic_set: Set[str] = set(decrease_isoforms)

    from aso_agents.splice_priority_scope import eligible_priorities, no_priorities, unresolved_product_pair
    conflict = unresolved_product_pair(
        structured_goal, isoform_transcripts, splice_plan,
        decrease_isoforms, increase_isoforms, protected_set,
    )
    if conflict:
        structured_goal["safeguard_candidates"] = []
        return conflict

    from aso_agents.splice_reference_scope import splice_site_reference_scope
    agent_trace: List[Dict[str, Any]] = []
    candidate_entries: List[Dict[str, Any]] = []
    pending_entries: List[Dict[str, Any]] = []

    for site_entry in ordered_sites:
        if not isinstance(site_entry, dict):
            continue
        original_present = [str(lbl) for lbl in (site_entry.get("present_in") or []) if lbl]
        present: List[str] = []
        terminal_for_isoforms: List[str] = []
        exon_idx_map = site_entry.get("exon_indices") or {}
        site_kind = (site_entry.get("site") or "").strip().lower()
        for iso_label in original_present:
            if site_kind == "donor" and strategy_rules._is_terminal_donor(
                isoform_transcripts.get(iso_label),
                exon_idx_map.get(iso_label),
            ):
                terminal_for_isoforms.append(iso_label)
                continue
            present.append(iso_label)
        absent = [str(lbl) for lbl in (site_entry.get("absent_in") or []) if lbl]
        if terminal_for_isoforms:
            for iso_label in terminal_for_isoforms:
                if iso_label not in absent:
                    absent.append(iso_label)
        if not present:
            continue
        iso_status_list: List[Dict[str, Any]] = []
        for iso_label in original_present:
            if iso_label in pathogenic_set:
                role = "pathogenic"
            elif iso_label in beneficial_set:
                role = "beneficial"
            else:
                role = "neutral"
            iso_status_list.append(
                {
                    "label": iso_label,
                    "role": role,
                    "targetable": iso_label in present,
                }
            )

        if not present:
            continue

        beneficial_present = [iso for iso in present if iso in beneficial_set]
        pathogenic_present = [iso for iso in present if iso in pathogenic_set]
        neutral_present = [iso for iso in present if iso not in beneficial_set and iso not in pathogenic_set]

        forced_direction: Optional[str] = None
        if pathogenic_present and not beneficial_present:
            forced_direction = "decrease"
        elif set(present) & set(increase_isoforms) and not pathogenic_present:
            forced_direction = "increase"

        recommended: List[Dict[str, str]] = []
        protected_only = bool(set(present) & protected_set) and not (set(present) & (set(increase_isoforms) | pathogenic_set))
        decision_required = forced_direction is None and not protected_only

        if forced_direction == "decrease":
            targets = pathogenic_present or present
            recommended = [{"isoform": iso, "direction": "decrease"} for iso in targets]
        elif forced_direction == "increase":
            targets = [iso for iso in present if iso in beneficial_set] or present
            recommended = [{"isoform": iso, "direction": "increase"} for iso in targets]

        conflict = bool(pathogenic_present and beneficial_present)
        shared_with_beneficial = bool(beneficial_present and len(present) > len(beneficial_present))
        unique_to_pathogenic = bool(pathogenic_present and not beneficial_present and len(present) == 1)
        unique_to_beneficial = bool(beneficial_present and not pathogenic_present and len(present) == 1)
        if conflict:
            net_hint = "conflict_between_objectives"
        elif unique_to_pathogenic:
            net_hint = "pathogenic_only"
        elif unique_to_beneficial:
            net_hint = "beneficial_only"
        elif shared_with_beneficial:
            net_hint = "shared_with_beneficial"
        elif pathogenic_present:
            net_hint = "pathogenic_shared"
        elif beneficial_present:
            net_hint = "beneficial_shared"
        else:
            net_hint = "context_only"
        canonical_label = None
        if site_kind in {"acceptor", "donor"}:
            position_raw = site_entry.get("position")
            try:
                position_int = int(position_raw)
            except Exception:
                position_int = None
            if position_int is not None:
                canonical_label = f"{site_kind}@{position_int}"

        pathogenic_gain = len(pathogenic_present)
        beneficial_penalty = len(beneficial_present)
        present_count = len(present)

        net_leverage = pathogenic_gain - beneficial_penalty
        ranking_basis = "default_net_leverage"
        if isoform_knockdown_targets:
            net_leverage = 1000 - present_count
            ranking_basis = "isoform_uniqueness"
        elif gene_wide_mode:
            conservation_score = _conservation_for_site(site_entry)
            if conservation_score is not None:
                net_leverage = conservation_score
                ranking_basis = "gene_wide_conservation"

        entry_dict = {
            "label_hint": _site_label_hint(site_entry),
            "canonical_label": canonical_label,
            "site_kind": site_entry.get("site"),
            "chrom": site_entry.get("chrom"),
            "position": site_entry.get("position"),
            "strand": site_entry.get("strand"),
            "uniqueness": site_entry.get("uniqueness"),
            "reference_scope": splice_site_reference_scope(site_entry, {**(structured_goal or {}), "isoform_transcripts": isoform_transcripts}),
            "objective_metadata_scope": "selected_design_transcripts",
            "delta_direction": site_entry.get("delta_direction"),
            "present_in": present,
            "absent_in": absent,
            "exon_indices": site_entry.get("exon_indices"),
            "covers_all_isoforms": site_entry.get("covers_all_isoforms"),
            "recommended_directions": recommended,
            "fallback": (str(site_entry.get("delta_direction") or "").strip().lower() == "context"),
            "beneficial_isoforms": beneficial_present,
            "preserved_isoforms": sorted(set(present) & protected_set),
            "preservation_only_context": protected_only,
            "pathogenic_isoforms": pathogenic_present,
            "neutral_isoforms": neutral_present,
            "conflict_between_objectives": conflict,
            "shared_with_beneficial": shared_with_beneficial,
            "unique_to_pathogenic": unique_to_pathogenic,
            "unique_to_beneficial": unique_to_beneficial,
            "terminal_donor_isoforms": terminal_for_isoforms,
            "pathogenic_gain": pathogenic_gain,
            "beneficial_penalty": beneficial_penalty,
            "net_leverage": net_leverage,
            "net_effect_hint": net_hint,
            "ranking_basis": ranking_basis,
        }
        if gene_wide_mode:
            conservation_score = _conservation_for_site(site_entry)
            if conservation_score is not None:
                entry_dict["conservation_score"] = conservation_score
        if isoform_knockdown_targets:
            entry_dict["site_uniqueness_count"] = present_count

        if decision_required:
            decision_key = canonical_label or entry_dict["label_hint"]
            pending_entries.append(
                {
                    "entry": entry_dict,
                    "decision_key": decision_key,
                    "present": present,
                    "beneficial_present": beneficial_present,
                    "pathogenic_present": pathogenic_present,
                    "iso_status_list": iso_status_list,
                    "covers_all": bool(site_entry.get("covers_all_isoforms")),
                }
            )
        else:
            candidate_entries.append(entry_dict)

    if pending_entries:
        decision_payload: List[Dict[str, Any]] = []
        for item in pending_entries:
            junction_isoforms = [
                {
                    "label": iso_info["label"],
                    "role": iso_info["role"],
                    "targetable": bool(iso_info.get("targetable")),
                }
                for iso_info in item.get("iso_status_list", [])
            ]
            decision_payload.append(
                {
                    "label": item["decision_key"],
                    "isoforms": junction_isoforms,
                    "all_isoforms_shared": bool(item.get("covers_all")),
                }
            )

        decisions = resolve_mixed_junction_directions(user_request or "", decision_payload, agent_trace)
        for item in pending_entries:
            decision = decisions.get(item["decision_key"])
            if not decision:
                continue
            direction = (decision.get("direction") or "").lower()
            if direction == "skip":
                continue
            if direction == "increase" and item.get("covers_all"):
                continue
            if direction not in {"increase", "decrease"}:
                continue
            entry = item["entry"]
            if direction == "increase":
                target_isos = [iso for iso in item["present"] if iso in beneficial_set] or item["present"]
            else:
                target_isos = [iso for iso in item["present"] if iso in pathogenic_set] or item["present"]
            entry["recommended_directions"] = [
                {"isoform": iso, "direction": direction} for iso in target_isos
            ]
            entry["decision_direction"] = direction
            rationale = decision.get("rationale")
            if isinstance(rationale, str) and rationale.strip():
                entry["decision_rationale"] = rationale.strip()
            candidate_entries.append(entry)

    safeguard_candidates = site_mapping._build_safeguard_candidates(candidate_entries)
    if isinstance(structured_goal, dict):
        structured_goal["safeguard_candidates"] = safeguard_candidates

    from aso_agents.preservation import protected_junctions
    protected = protected_junctions({**(structured_goal or {}), "isoform_transcripts": isoform_transcripts})
    candidate_entries = eligible_priorities(candidate_entries, protected)
    if not candidate_entries:
        return no_priorities(agent_trace)

    analysis_context = {
        "gene_symbol": structured_goal.get("gene_symbol") if isinstance(structured_goal, dict) else None,
        "desired_effect": structured_goal.get("desired_effect") if isinstance(structured_goal, dict) else None,
        "intent": structured_goal.get("intent") if isinstance(structured_goal, dict) else None,
        "isoform_objectives": isoform_objectives,
        "unique_splice_sites": unique_sites,
        "shared_splice_sites": fallback_sites,
        "splice_site_plan": structured_goal.get("splice_site_plan") if isinstance(structured_goal, dict) else None,
        "steric_site_candidates": candidate_entries,
        "safeguard_candidates": safeguard_candidates,
        "isoform_direction_map": isoform_direction_map,
        "preservation_references": preservation_reference_context(structured_goal or {}, isoform_transcripts),
        "preserved_isoforms": sorted(protected_set),
        "increase_isoforms": sorted(set(increase_isoforms)),
        "decrease_isoforms": sorted(set(decrease_isoforms)),
        "isoform_transcript_ids": transcript_context,
        "exon_nomenclature_resolutions": {
            str(label): deepcopy(details.get("exon_nomenclature_resolutions") or
                                 (details.get("metadata") or {}).get("exon_nomenclature_resolutions") or {})
            for label, details in isoform_transcripts.items() if isinstance(details, dict)
        },
        "user_request": user_request,
    }

    try:
        context_json = json.dumps(analysis_context, ensure_ascii=False, separators=(",", ":"))
    except Exception as exc:
        return {"error": f"analysis_context_serialization_failed: {exc}"}

    analysis_prompt = (
        "Only steric_site_candidates contains eligible priorities. Other site lists document reference context "
        "and monitoring obligations. Never promote a site from those lists to a priority. "
        "Focus on which exon junctions (acceptor or donor) should be modulated to satisfy all or part of the user objectives, "
        "highlight why they are compelling, and acknowledge every viable backup option drawn from steric_site_candidates. "
        "Preservation constraints are not requests to increase an isoform. Assess every protected reference and the shared/unique feature evidence explicitly. "
        "reference_scope describes physical sharing within the listed transcript catalog. Other objective metadata, including unique_splice_sites, concerns selected design transcripts only. Scope selectivity conclusions to those references; outside-catalog specificity remains unknown. "
        "A site present in both a suppressed and a protected transcript is not selective merely because the suppressed transcript uses it. "
        "Do not call a shared boundary a unique cryptic lever. Explain any proposed selectivity mechanism and uncertainties, and prioritize supported discriminatory routes when the user prioritizes preservation. "
        "The supplied exon_nomenclature_resolutions distinguish requested biological names from annotation indices. "
        "Explain verified alternate labels using their source-backed mapping and actual coordinates; a mapped structural "
        "index is the intended biological feature, not a different-exon fallback. An unresolved mapping cannot be "
        "treated as proof of biological nomenclature or silently replaced by an ordinal. "
        "Always refer to donor and acceptor junctions using the 'donor@<position>' or 'acceptor@<position>' format.\n\n"
        "Context for analysis:\n"
        f"{context_json}"
    )

    from aso_agents.splice_strategy_agent import InvalidPriorities
    try:
        analysis_text, strategy_trace = generate_splice_strategy_report(analysis_prompt, analysis_context)
        analysis_text = analysis_text.strip()
    except InvalidPriorities as exc:
        return {"error": "invalid_splice_priorities", "status": "invalid_priorities",
                "message": "The model could not supply a valid list of splice-site priorities. "
                           "The rejected list was withheld from the plan.",
                "agent_trace": agent_trace + exc.traces}
    except Exception as exc:
        return {"error": f"analysis_failed: {exc}"}

    if not analysis_text:
        return {"error": "analysis_empty"}

    agent_trace.extend(strategy_trace)

    strategy_model = strategy_rules._model_attribution_from_trace(
        DEFAULT_MODEL,
        strategy_trace,
    )

    return {
        "model": strategy_model,
        "analysis": analysis_text,
        "unique_splice_site_count": len(unique_sites),
        "additional_site_count": len(fallback_sites),
        "context_payload": analysis_context,
        "context_prompt": analysis_prompt,
        "agent_trace": agent_trace,
    }
