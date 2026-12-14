"""Recheck the example and exported plan format from earlier builds."""
import json
from pathlib import Path
from aso_agents.cli import main

ROOT = Path(__file__).resolve().parents[1]
def test_editable_offline_replay(tmp_path):
    table=tmp_path/"scored.json"
    table.write_bytes((ROOT/"docs/assets/tutorial/scored.json").read_bytes())
    plan=tmp_path/"plan.json"; out=tmp_path/"result.json"
    assert main(["plan","export",str(table),"--site","event","--direction","increase","--minimum-delta","0.1",
                 "--protect","protected","0.05","--out",str(plan)])==0
    assert main(["plan","validate",str(plan)])==0
    assert main(["plan","run",str(plan),"--out",str(out)])==0
    report=json.loads(out.read_text())
    assert (report["input_rows"],report["primary_site_measured_rows"])==(4,3)
    assert [r["aso_id"] for r in report["rows"]]==["row-B"]
    new=json.loads(plan.read_text())
    new["minimum_delta"]=0.15
    plan.write_text(json.dumps(new));out2=tmp_path/"edited.json"
    assert main(["plan","run",str(plan),"--out",str(out2)])==0
    assert json.loads(out2.read_text())["selected_count"]==0
    table.write_text(table.read_text()+"\n")
    assert main(["plan","validate",str(plan)])==1
