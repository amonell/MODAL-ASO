#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.splice_eval_inputs import (
    _build_splice_sites_for_eval, _load_json, _pick_transcript_id,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _parse_site_deltas(row: Dict[str, Any]) -> Dict[str, Dict[str, Optional[float]]]:
    names_raw = str(row.get("delta_names") or "").split(",")
    deletion_raw = str(row.get("delta_deletion") or "").split(",")
    replacement_raw = str(row.get("delta_replacement") or "").split(",")
    metrics: Dict[str, Dict[str, Optional[float]]] = {}
    for idx, name in enumerate(names_raw):
        label = name.strip()
        if not label:
            continue
        del_val = _safe_float(deletion_raw, idx)
        rep_val = _safe_float(replacement_raw, idx)
        metrics[label] = {
            "delta_deletion": del_val,
            "delta_replacement": rep_val,
        }
    return metrics


def _safe_float(series: List[str], idx: int) -> Optional[float]:
    if idx >= len(series):
        return None
    value = series[idx].strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _summarize_scored(scored_path: Path) -> Dict[str, Any]:
    data = _load_json(scored_path)
    rows = data.get("rows") or []
    nan_inclusion_del = 0
    nan_inclusion_rep = 0
    nan_site_tokens = 0
    rows_with_names = 0
    labels_seen: Dict[str, int] = {}
    for row in rows:
        if row.get("delta_inclusion_deletion") is not None and _is_nan(row.get("delta_inclusion_deletion")):
            nan_inclusion_del += 1
        if row.get("delta_inclusion_replacement") is not None and _is_nan(row.get("delta_inclusion_replacement")):
            nan_inclusion_rep += 1
        if row.get("delta_names"):
            rows_with_names += 1
        site_metrics = _parse_site_deltas(row)
        for label, metric in site_metrics.items():
            labels_seen[label] = labels_seen.get(label, 0) + 1
            for key in ("delta_deletion", "delta_replacement"):
                value = metric.get(key)
                if _is_nan(value):
                    nan_site_tokens += 1
    return {
        "rows": len(rows),
        "rows_with_delta_names": rows_with_names,
        "nan_inclusion_deletion": nan_inclusion_del,
        "nan_inclusion_replacement": nan_inclusion_rep,
        "nan_site_token_count": nan_site_tokens,
        "labels": labels_seen,
    }


def _build_subset_tiles(tiles_path: Path, indices: List[int], out_path: Path) -> None:
    data = _load_json(tiles_path)
    rows = data.get("rows") or []
    subset_rows = [rows[i] for i in indices]
    data["rows"] = subset_rows
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def _pick_tiles_path(run_dir: Path) -> Path:
    filtered_path = run_dir / "tiling" / "initial_filtering_tiles.json"
    if filtered_path.exists():
        return filtered_path
    return run_dir / "tiling" / "tiles.json"


def _subset_eval(run_dir: Path, sample_size: int, seed: int) -> Dict[str, Any]:
    try:
        from aso_agents.splicing_agent import evaluate_splice_shifts_on_tiles
    except Exception as exc:
        return {"error": f"import_failed: {exc}"}

    structured_goal = _load_json(run_dir / "structured_goal.json")
    transcript_id, iso_label = _pick_transcript_id(structured_goal)
    if not transcript_id:
        return {"error": "transcript_id_unresolved"}

    splice_sites = _build_splice_sites_for_eval(structured_goal, None, window_bp=10)
    if not splice_sites and iso_label:
        splice_sites = _build_splice_sites_for_eval(structured_goal, iso_label, window_bp=10)
    splice_sites_json = json.dumps({"sites": splice_sites}, ensure_ascii=False) if splice_sites else None

    tiles_path = _pick_tiles_path(run_dir)
    scored_path = run_dir / "tiling" / "scored_tiles.json"
    tiles = _load_json(tiles_path)
    rows = tiles.get("rows") or []
    if not rows:
        return {"error": "tiles_empty"}

    rand = random.Random(seed)
    indices = sorted(rand.sample(range(len(rows)), min(sample_size, len(rows))))
    subset_path = run_dir / "tiling" / "tiles_subset_eval.json"
    _build_subset_tiles(tiles_path, indices, subset_path)

    patient_reference_fasta = None
    patient_ref_payload = structured_goal.get("patient_reference") if isinstance(structured_goal, dict) else None
    if isinstance(patient_ref_payload, dict):
        patient_reference_fasta = patient_ref_payload.get("fasta_path")

    try:
        result = evaluate_splice_shifts_on_tiles(
            tiles_json_path=str(subset_path),
            transcript_id=transcript_id,
            structured_goal_json=json.dumps(structured_goal, ensure_ascii=False),
            pad=10,
            ref_fasta_path=patient_reference_fasta,
            splice_sites_json=splice_sites_json,
            site_window_bp=10,
        )
    except Exception as exc:
        return {"error": f"evaluation_failed: {exc}"}
    if isinstance(result, dict) and result.get("error"):
        return {"error": result.get("error")}

    scored = _load_json(scored_path)
    scored_rows = scored.get("rows") or []
    results = result.get("results") or []
    nan_del = 0
    nan_rep = 0
    mismatch = 0
    for local_idx, row_idx in enumerate(indices):
        result_entry = results[local_idx] if local_idx < len(results) else {}
        del_val = result_entry.get("delta_inclusion_deletion")
        rep_val = result_entry.get("delta_inclusion_replacement")
        if _is_nan(del_val):
            nan_del += 1
        if _is_nan(rep_val):
            nan_rep += 1
        if row_idx < len(scored_rows):
            scored_entry = scored_rows[row_idx]
            scored_del = scored_entry.get("delta_inclusion_deletion")
            scored_rep = scored_entry.get("delta_inclusion_replacement")
            if scored_del != del_val or scored_rep != rep_val:
                mismatch += 1

    return {
        "subset_size": len(indices),
        "nan_inclusion_deletion": nan_del,
        "nan_inclusion_replacement": nan_rep,
        "mismatched_rows": mismatch,
        "subset_path": str(subset_path),
        "indices": indices,
        "transcript_id": transcript_id,
        "isoform_label": iso_label,
        "tiles_source": str(tiles_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose SpliceTransformer NaNs between runs.")
    parser.add_argument("--run-good", required=True, help="Path to known-good run directory.")
    parser.add_argument("--run-bad", required=True, help="Path to recent run directory.")
    parser.add_argument("--sample-size", type=int, default=25, help="Subset size for re-eval.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for subset selection.")
    args = parser.parse_args()

    run_good = Path(args.run_good).expanduser().resolve()
    run_bad = Path(args.run_bad).expanduser().resolve()

    tiles_good = run_good / "tiling" / "tiles.json"
    tiles_bad = run_bad / "tiling" / "tiles.json"
    tiles_good_filtered = run_good / "tiling" / "initial_filtering_tiles.json"
    tiles_bad_filtered = run_bad / "tiling" / "initial_filtering_tiles.json"
    tiles_good_eval = tiles_good_filtered if tiles_good_filtered.exists() else tiles_good
    tiles_bad_eval = tiles_bad_filtered if tiles_bad_filtered.exists() else tiles_bad
    scored_good = run_good / "tiling" / "scored_tiles.json"
    scored_bad = run_bad / "tiling" / "scored_tiles.json"

    print("== Tiles checksum ==")
    print(f"{tiles_good} sha256={_sha256(tiles_good)[:16]}")
    print(f"{tiles_bad} sha256={_sha256(tiles_bad)[:16]}")
    if tiles_good_filtered.exists():
        print(f"{tiles_good_filtered} sha256={_sha256(tiles_good_filtered)[:16]}")
    if tiles_bad_filtered.exists():
        print(f"{tiles_bad_filtered} sha256={_sha256(tiles_bad_filtered)[:16]}")
    print(f"eval_tiles_good={tiles_good_eval}")
    print(f"eval_tiles_bad={tiles_bad_eval}")
    print()

    print("== Scored summary (good) ==")
    summary_good = _summarize_scored(scored_good)
    print(json.dumps(summary_good, indent=2, sort_keys=True))
    print()

    print("== Scored summary (bad) ==")
    summary_bad = _summarize_scored(scored_bad)
    print(json.dumps(summary_bad, indent=2, sort_keys=True))
    print()

    print("== Subset re-eval (bad run) ==")
    subset = _subset_eval(run_bad, args.sample_size, args.seed)
    print(json.dumps(subset, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
