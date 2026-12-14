"""Render a saved variant check without claiming a population or genotype screen."""
import json
import shutil
import subprocess

import pytest

from aso_agents.report_explorer_data import project_run
from aso_agents.report_selection_exports import SELECTION_EXPORT_SCRIPT
from test_report_explorer import run_fixture, save


def dataset(tmp_path):
    _, rows, _ = run_fixture(tmp_path)
    for row, matches, status in zip(rows, [
            [dict(chrom="chr1", pos_1based=101, ref="A", alt="T", id="hidden-id")], [], None],
            ["assessed_against_listed_snvs", "assessed_against_listed_snvs", "supplied_variant_calls_unreadable"]):
        row["supplied_variant_overlap"] = dict(status=status, matches=matches, source_sha256="a"*64)
    save(tmp_path, "artifacts/design/steric_jobs/j/scored_tiles.json", {"rows":rows})
    return project_run(tmp_path)


def test_browser_and_export_keep_an_empty_check_separate_from_an_unreadable_file(tmp_path):
    from aso_agents.readable_report import basic_document
    playwright = pytest.importorskip("playwright.sync_api")
    executable = shutil.which("google-chrome") or shutil.which("chromium")
    if not executable:
        pytest.skip("Local browser unavailable")
    data = dataset(tmp_path)
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable, headless=True, args=["--no-sandbox"])
        page = browser.new_page()
        errors=[]
        page.on("pageerror", lambda error:errors.append(str(error)))
        page.set_content(basic_document("Variants", "# Checks", candidate_data=data))
        notes = []
        for record in data["records"]:
            row=page.locator('tr[data-record="'+record["id"]+'"]')
            notes.append(row.locator("[data-column=start]").inner_text())
            row.locator("summary").last.click()
            notes.append(row.locator(".report-check-text").last.inner_text())
        browser.close()
    assert not errors
    assert "1 listed substitution" in notes[0] and "chr1:101 A→T" in notes[1]
    assert "hidden-id" not in notes[1] and "population" in notes[1]
    assert "No listed overlap" in notes[2] and "supplied file" in notes[3]
    assert "Check unavailable" in notes[4] and "could not be read" in notes[5]
    assert [r["effect"] for r in data["records"]] == [.2] * 3
    assert [r["panel_rank"] for r in data["records"]] == [1, None, None]


def test_selected_csv_and_json_identify_which_check_was_done(tmp_path):
    data=dataset(tmp_path)
    script=SELECTION_EXPORT_SCRIPT + "\nconst r=" + json.dumps(data["records"]) + ";\n" + """
    console.log(JSON.stringify(selectedMoleculeCsv(r,new Map(),new Map(),{exportAttributes:()=>[]})));
    """
    path=tmp_path/"export.js"
    path.write_text(script)
    header,*rows=json.loads(subprocess.check_output(["node",path],text=True))
    assert all(len(row)==len(header) for row in rows)
    a,b,c=[dict(zip(header,r)) for r in rows]
    assert "chr1:101 A→T" in a["supplied_variant_check"]
    assert "No listed" in b["supplied_variant_check"]
    assert "could not be read" in c["supplied_variant_check"]
    assert json.loads(a["context_evidence_json"])[0]["variant_check"]["source_sha256"] == "a"*64


@pytest.mark.parametrize("broken", [
    "not valid JSON", {"status":"assessed_against_listed_snvs", "matches":None},
    {"status":"assessed_against_listed_snvs", "matches":[{}]},
    {"status":"assessed_against_listed_snvs", "matches":[{"chrom":"x","pos_1based":0,"ref":"A","alt":"G"}]},
    {"status":"something_else", "matches":[]},
])
def test_invalid_check_is_never_an_empty_match_list(broken):
    from aso_agents.report_variant import overlap_display
    assert overlap_display(broken)["label"] == "Check unavailable"


def test_only_listed_calls_are_described():
    from aso_agents.report_variant import overlap_display
    assert overlap_display(None) is None
    assert overlap_display({"status":"no_supplied_variant_calls"})["label"] == ""
    result=overlap_display(json.dumps({"status":"ambiguous_chromosome_labels", "matches":None}))
    assert "chromosome" in result["detail"] and result["label"] == "Check unavailable"
    result=overlap_display({"status":"tile_interval_unavailable", "matches":None})
    assert "interval" in result["detail"]
