"""Editable, offline replay of a named splice route against a saved scored table."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def exclusive_json(path, value):
    """Publish once, after the complete result has been serialized."""
    path = path.resolve()
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        stage = Path(staging) / "result.json"
        stage.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        os.link(stage, path)


def observations(path):
    from .splice_strategy_router_agent import _parse_site_metrics
    table = json.loads(path.read_text())
    rows = table.get("rows") if isinstance(table, dict) else None
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError("Expected a MODAL-ASO scored table with a rows array.")
    labels = sorted({site["label"] for row in rows for site in _parse_site_metrics(row)})
    return rows, labels


def validate(plan, parent):
    required = {"version","scored_table","sha256","primary_site","direction","minimum_delta","safeguards"}
    if not isinstance(plan, dict) or set(plan) != required or plan["version"] != 1:
        raise ValueError("Invalid plan fields or unsupported version.")
    path = (parent / plan["scored_table"]).resolve()
    if digest(path) != plan["sha256"]:
        raise ValueError("The scored table has changed since this plan was exported.")
    rows, labels = observations(path)
    if plan["primary_site"] not in labels or plan["direction"] not in {"increase","decrease"}:
        raise ValueError("Select an observed site label and an increase or decrease direction.")
    def valid_bound(v):
        return type(v) in (int,float) and math.isfinite(v) and 0 < v <= 1
    if not valid_bound(plan["minimum_delta"]):
        raise ValueError("minimum_delta must be a positive finite fraction at most one.")
    if not isinstance(plan["safeguards"], list):
        raise ValueError("safeguards must be a list.")
    seen = {plan["primary_site"]}
    for guard in plan["safeguards"]:
        if (not isinstance(guard, dict) or set(guard) != {"label","max_abs_delta"} or guard["label"] not in labels
                or guard["label"] in seen or type(guard["max_abs_delta"]) not in (float,int)
                or not math.isfinite(guard["max_abs_delta"]) or not 0 <= guard["max_abs_delta"] <= 1):
            raise ValueError("Each protected site needs a distinct table label and a finite absolute bound in [0,1].")
        seen.add(guard["label"])
    return path, rows, labels


def cli(argv):
    parser = argparse.ArgumentParser(prog="modal-aso plan",description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    export = sub.add_parser("export", help="Write a review plan for a saved scored table")
    export.add_argument("table",type=Path)
    export.add_argument("--site",required=True)
    export.add_argument("--direction",choices=("increase","decrease"),required=True)
    export.add_argument("--protect",nargs=2,action="append",default=[],metavar=("SITE","MAX_ABS_DELTA"))
    export.add_argument("--minimum-delta",type=float,default=0.02)
    export.add_argument("--out",type=Path,required=True)
    for name in ("validate","run"):
        p=sub.add_parser(name)
        p.add_argument("plan",type=Path)
        if name=="run":p.add_argument("--out",type=Path,required=True)
    args=parser.parse_args(argv)
    if args.action=="export":
        plan={"version":1,"scored_table":os.path.relpath(args.table.resolve(),args.out.resolve().parent),
              "sha256":digest(args.table),"primary_site":args.site,"direction":args.direction,
              "minimum_delta":args.minimum_delta,"safeguards":[{"label":s,"max_abs_delta":float(v)} for s,v in args.protect]}
        validate(plan,args.out.resolve().parent)
        exclusive_json(args.out,plan)
        return 0
    plan=json.loads(args.plan.read_text())
    path,rows,labels=validate(plan,args.plan.resolve().parent)
    if args.action=="validate":
        print(json.dumps({"valid":True,"input_rows":len(rows),"available_sites":labels},indent=2))
        return 0
    from .splice_strategy_router_agent import auto_threshold_constrained_site_metrics, _parse_site_metrics
    from .splice_coverage import measured_row
    guards=[{**g,"required":True} for g in plan["safeguards"]]
    with tempfile.TemporaryDirectory(dir=args.out.resolve().parent) as staging:
        candidate_path=Path(staging)/"selected.json"
        final=auto_threshold_constrained_site_metrics(str(path),plan["primary_site"],plan["direction"],json.dumps(guards),
              start_threshold=plan["minimum_delta"],min_threshold=plan["minimum_delta"],
              min_count=1,strict_threshold=True,max_results=max(1,len(rows)),output_path=str(candidate_path))
        if final.get("error"):raise ValueError(str(final["error"]))
        chosen=json.loads(candidate_path.read_text())["rows"] if candidate_path.exists() else []
    measured=sum(measured_row(row) and any(m["label"]==plan["primary_site"] and
                 (m["delta_deletion"] is not None or m["delta_replacement"] is not None)
                 for m in _parse_site_metrics(row)) for row in rows)
    exclusive_json(args.out,{"plan":plan,"plan_sha256":digest(args.plan),"input_rows":len(rows),
        "primary_site_measured_rows":measured,"status":"measured" if measured else "unmeasured","selected_count":len(chosen),"rows":chosen})
    return 0
