"""Keep the saved predictor and perturbation attached to each displayed value."""
import json
import shutil
import subprocess

import pytest

from aso_agents.report_explorer_data import project_run, safeguard_summary
from aso_agents.report_selection_exports import SELECTION_EXPORT_SCRIPT
from test_report_explorer import run_fixture, save
from test_reported_prediction_method import method


def mixed_report(tmp_path):
    _, rows, _ = run_fixture(tmp_path)
    rows[0].update(method(False))
    rows[1].update(method(True))
    rows[1]["perturbation_model"] = json.dumps(rows[1]["perturbation_model"])
    rows[2].update(splice_eval_backend="openspliceai", splice_eval_species="mouse")
    save(tmp_path, "artifacts/design/steric_jobs/j/scored_tiles.json", {"rows":rows})
    return project_run(tmp_path)


def test_identical_numbers_from_different_methods_remain_separate(tmp_path):
    data = mixed_report(tmp_path)
    records = data["records"]
    assert [r["predictions"] for r in records] == [[.1,.3]] * 3
    assert [r["effect"] for r in records] == [.2] * 3
    a,b,c = [r["prediction_method"] for r in records]
    assert "SpliceTransformer" in a["predictor"] and "human" in a["predictor"]
    assert "OpenSpliceAI" in b["predictor"] and "mouse" in b["predictor"]
    assert "4,000" in a["settings"] and "5,000" in b["settings"]
    assert "deletion" in a["labels"][0].lower()
    assert "N mask" in b["labels"][0]
    assert "unknown" in c["labels"][0].lower()
    assert "mask" not in c["labels"][0] and "deletion" not in c["labels"][0].lower()
    assert "deletion" not in data["contexts"][0]["metric_note"]
    attrs = [a for a in data["attributes"] if a["group"] == "Splice junction predictions"]
    assert len(attrs) == 3 and len({a["id"] for a in attrs}) == 3
    assert all(sum(v is not None for v in a["values"]) == 1 for a in attrs)
    assert any("N mask" in a["description"] for a in attrs)


def test_safeguard_explains_recorded_operation_and_never_infers_it_from_species():
    guard={"label":"donor@120", "passes":True, "values":[0, .01]}
    source=dict(method(True),safeguard_report=[guard])
    assert "N mask" in safeguard_summary(source,{})["details"][0]["text"]
    source.pop("perturbation_model")
    message=safeguard_summary(source,{})["details"][0]["text"]
    assert "deletion" not in message and "N mask" not in message
    assert "unknown" in message.lower()


def test_panel_describes_only_measured_values_and_attested_perturbations():
    from aso_agents.design_delivery import _bound_route_prediction_rationale
    source = dict(method(True), primary_label="donor@80", primary_direction="decrease",
                  primary_delta_deletion=-.2, primary_delta_replacement=-.1)
    row = dict(source_modality="steric", source_annotations=source,
               predicted_response_site=dict(chrom="chr1",position=80,site_kind="donor"))
    reason = _bound_route_prediction_rationale(row)
    assert "N mask" in reason and "deletion" not in reason
    del source["perturbation_model"]
    assert "method unknown" in _bound_route_prediction_rationale(row)
    source["splice_eval_status"]="skipped"
    assert _bound_route_prediction_rationale(row) == ""


def test_column_labels_use_the_mechanism_recorded_for_the_value(tmp_path):
    rows = mixed_report(tmp_path)["records"]
    other = {**rows[1], "id":"other","molecule":rows[0]["molecule"]}
    code = SELECTION_EXPORT_SCRIPT + "\nconst rows=" + json.dumps(rows + [other]) + ";\n" + """
    const group=pool=>new Map(pool.map(r=>[r.molecule,pool.filter(i=>i.molecule===r.molecule)]))
    const attrs={exportAttributes:()=>[]};
    const a=rows.slice(0,3);
    console.log(JSON.stringify([selectedMoleculeCsv(a,group(a),new Map(),attrs),
      selectedMoleculeCsv(a.slice(0,1),group(rows),new Map(),attrs)]));
    """
    path = tmp_path/"export.js"
    path.write_text(code)
    regular, mixed = json.loads(subprocess.check_output(["node", path], text=True))
    assert all(len(r)==len(regular[0]) for r in regular[1:])
    deletion, mask, unknown = [dict(zip(regular[0],r)) for r in regular[1:]]
    assert deletion["deletion_prediction"] == deletion["first_prediction"] == .1
    assert deletion["replacement_prediction"] == mask["replacement_prediction"] == .3
    assert mask["deletion_prediction"] == unknown["deletion_prediction"] == ""
    assert mask["first_prediction"] == unknown["first_prediction"] == .1
    assert "N mask" in mask["first_simulation"] and "OpenSpliceAI" in mask["splice_predictor"]
    assert unknown["replacement_prediction"] == ""
    merged = dict(zip(*mixed))
    assert merged["predicted_splice_effect"] == merged["first_prediction"] == merged["second_prediction"] == ""
    other_rows=json.loads(merged["context_evidence_json"])
    assert [r["predictions"] for r in other_rows] == [[.1,.3],[.1,.3]]
    assert len({r["prediction_method"]["predictor"] for r in other_rows}) == 2


def test_browser_describes_each_method_and_preserves_unknown_legacy_method(tmp_path):
    from aso_agents.readable_report import basic_document
    playwright = pytest.importorskip("playwright.sync_api")
    executable = shutil.which("google-chrome") or shutil.which("chromium")
    if not executable:
        pytest.skip("Local browser unavailable")
    data = mixed_report(tmp_path)
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable, headless=True, args=["--no-sandbox"])
        page = browser.new_page()
        errors = []
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.set_content(basic_document("Example", "# Predictions", candidate_data=data))
        notes = []
        for record in data["records"]:
            row=page.locator('tr[data-record="'+record["id"]+'"]')
            row.locator("summary").last.click()
            notes.append(row.inner_text())
        browser.close()
    assert not errors
    a,b,c=notes
    assert "SpliceTransformer" in a and "deletion" in a.lower() and "4,000" in a
    assert "OpenSpliceAI" in b and "N mask" in b and "5,000" in b
    assert "deletion" not in b.lower() and "deletion" not in c.lower() and "N mask" not in c
    assert "unknown" in c.lower()
    assert all("+0.100" in note and "+0.300" in note for note in notes)
