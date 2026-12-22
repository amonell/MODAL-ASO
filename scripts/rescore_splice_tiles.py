#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.splice_eval_inputs import (
    _build_splice_sites_for_eval, _load_json, _pick_transcript_id,
)

from aso_agents.splicing_agent import evaluate_splice_shifts_on_tiles


def _format_delta(val: Optional[float]) -> str:
    if isinstance(val, (int, float)):
        return f"{float(val):.4f}"
    return "NA"


def _coerce_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except Exception:
        return None


def _select_tiles_path(run_dir: Path) -> Path:
    filtered_path = run_dir / "tiling" / "initial_filtering_tiles.json"
    if filtered_path.exists():
        return filtered_path
    return run_dir / "tiling" / "tiles.json"


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-score existing tiles with SpliceTransformer.")
    ap.add_argument("--run-dir", required=True, help="Run directory containing structured_goal.json and tiling outputs.")
    ap.add_argument("--tiles", default=None, help="Override tiles JSON path (default: initial_filtering_tiles.json).")
    ap.add_argument("--output", default=None, help="Output scored JSON path (default: tiling/scored_tiles_rescored.json).")
    ap.add_argument("--pad", type=int, default=10)
    ap.add_argument("--site-window-bp", type=int, default=10)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    structured_goal_path = run_dir / "structured_goal.json"
    if not structured_goal_path.exists():
        raise SystemExit(f"structured_goal.json not found at {structured_goal_path}")

    structured_goal = _load_json(structured_goal_path)
    transcript_id, iso_label = _pick_transcript_id(structured_goal)
    if not transcript_id:
        raise SystemExit("Unable to resolve transcript_id from structured_goal.json")

    tiles_path = Path(args.tiles).expanduser().resolve() if args.tiles else _select_tiles_path(run_dir)
    if not tiles_path.exists():
        raise SystemExit(f"tiles JSON not found at {tiles_path}")

    output_path = Path(args.output).expanduser().resolve() if args.output else run_dir / "tiling" / "scored_tiles_rescored.json"

    splice_sites = _build_splice_sites_for_eval(structured_goal, None, window_bp=args.site_window_bp)
    if not splice_sites and iso_label:
        splice_sites = _build_splice_sites_for_eval(structured_goal, iso_label, window_bp=args.site_window_bp)
    splice_sites_json = json.dumps({"sites": splice_sites}, ensure_ascii=False) if splice_sites else None

    patient_reference_fasta = None
    patient_ref_payload = structured_goal.get("patient_reference") if isinstance(structured_goal, dict) else None
    if isinstance(patient_ref_payload, dict):
        patient_reference_fasta = patient_ref_payload.get("fasta_path")

    splicing_eval = evaluate_splice_shifts_on_tiles(
        tiles_json_path=str(tiles_path),
        transcript_id=transcript_id,
        structured_goal_json=json.dumps(structured_goal, ensure_ascii=False),
        pad=args.pad,
        ref_fasta_path=patient_reference_fasta,
        splice_sites_json=splice_sites_json,
        site_window_bp=args.site_window_bp,
    )
    if isinstance(splicing_eval, dict) and splicing_eval.get("error"):
        raise SystemExit(f"Splice eval failed: {splicing_eval.get('error')}")

    tiles_payload = _load_json(tiles_path)
    rows = tiles_payload.get("rows") or []
    results = splicing_eval.get("results") if isinstance(splicing_eval, dict) else None
    if not isinstance(results, list) or not rows:
        raise SystemExit("Splice eval returned no results.")

    splice_sites_meta = splicing_eval.get("splice_sites") if isinstance(splicing_eval, dict) else []
    ordered_sites: List[Dict[str, Any]] = []
    if isinstance(splice_sites_meta, list):
        for site in splice_sites_meta:
            if not isinstance(site, dict):
                continue
            label = site.get("label")
            display_label = site.get("display_label") or label
            site_kind = site.get("site_kind")
            ordered_sites.append({
                "label": label,
                "display_label": display_label,
                "canonical_label": site.get("canonical_label") or display_label,
                "fallback_display_label": site.get("fallback_display_label"),
                "site_kind": site_kind,
                "uniqueness": site.get("uniqueness"),
                "covers_all_isoforms": site.get("covers_all_isoforms"),
            })

    min_len = min(len(rows), len(results))
    site_label_set: set[str] = set()
    for idx in range(min_len):
        row = rows[idx]
        result_entry = results[idx] if isinstance(results[idx], dict) else {}
        delta_del = result_entry.get("delta_inclusion_deletion")
        delta_rep = result_entry.get("delta_inclusion_replacement")
        if delta_del is not None:
            row["delta_inclusion_deletion"] = delta_del
        if delta_rep is not None:
            row["delta_inclusion_replacement"] = delta_rep

        site_deltas = result_entry.get("splice_site_deltas") if isinstance(result_entry, dict) else None
        site_delta_map: Dict[str, Dict[str, Any]] = {}
        if isinstance(site_deltas, list):
            for site_delta in site_deltas:
                if not isinstance(site_delta, dict):
                    continue
                label = site_delta.get("label")
                if label:
                    site_delta_map[str(label)] = site_delta

        delta_names_list: List[str] = []
        delta_del_list: List[str] = []
        delta_rep_list: List[str] = []
        shared_context_label: Optional[str] = None
        shared_context_delta: Optional[float] = None
        shared_context_abs: float = 0.0
        shared_context_site_kind: Optional[str] = None
        shared_context_covers_all: Optional[bool] = None

        for meta in ordered_sites:
            label = meta.get("label")
            display_label = meta.get("display_label") or label or "site"
            canonical_label = meta.get("canonical_label") or display_label
            site_kind = (meta.get("site_kind") or "").lower()
            delta_entry = site_delta_map.get(label or "") or {}
            report_label = canonical_label or display_label
            if report_label:
                site_label_set.add(report_label)
            if site_kind == "acceptor":
                del_val = delta_entry.get("delta_acceptor_deletion")
                rep_val = delta_entry.get("delta_acceptor_replacement")
            elif site_kind == "donor":
                del_val = delta_entry.get("delta_donor_deletion")
                rep_val = delta_entry.get("delta_donor_replacement")
            else:
                del_val = delta_entry.get("delta_inclusion_deletion")
                rep_val = delta_entry.get("delta_inclusion_replacement")
            del_num = _coerce_float(del_val)
            rep_num = _coerce_float(rep_val)
            delta_names_list.append(report_label)
            delta_del_list.append(_format_delta(del_num))
            delta_rep_list.append(_format_delta(rep_num))
            if bool(meta.get("covers_all_isoforms")):
                for candidate in (del_num, rep_num):
                    if candidate is None:
                        continue
                    abs_val = abs(candidate)
                    if abs_val > shared_context_abs:
                        shared_context_abs = abs_val
                        shared_context_delta = candidate
                        shared_context_label = report_label
                        shared_context_site_kind = site_kind if site_kind else None
                        shared_context_covers_all = bool(meta.get("covers_all_isoforms"))

        if delta_names_list:
            row["delta_names"] = ", ".join(delta_names_list)
            row["delta_deletion"] = ", ".join(delta_del_list)
            row["delta_replacement"] = ", ".join(delta_rep_list)
        row["shared_context_label"] = shared_context_label
        row["shared_context_delta"] = shared_context_delta
        row["shared_context_abs_delta"] = shared_context_abs if shared_context_abs > 0 else None
        row["shared_context_site_kind"] = shared_context_site_kind
        row["shared_context_covers_all"] = shared_context_covers_all

    schema = tiles_payload.get("schema") or {}
    columns_map = schema.get("columns") or {}
    columns_map["delta_inclusion_deletion"] = "number"
    columns_map["delta_inclusion_replacement"] = "number"
    columns_map["delta_names"] = "string"
    columns_map["delta_deletion"] = "string"
    columns_map["delta_replacement"] = "string"
    columns_map["shared_context_label"] = "string"
    columns_map["shared_context_delta"] = "number"
    columns_map["shared_context_abs_delta"] = "number"
    columns_map["shared_context_site_kind"] = "string"
    columns_map["shared_context_covers_all"] = "boolean"
    schema["columns"] = columns_map
    tiles_payload["schema"] = schema

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(tiles_payload, handle, ensure_ascii=False, indent=2)

    print(f"[info] SpliceTransformer re-score complete for {min_len} ASOs.")
    print(f"[info] Wrote: {output_path}")
    if site_label_set:
        print(f"[info] Sites: {', '.join(sorted(site_label_set))}")


if __name__ == "__main__":
    main()
