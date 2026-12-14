"""The reader must distinguish a valid zero from a skipped or conflicting result."""
from copy import deepcopy

import pytest

from aso_agents.report_explorer_data import _effects, project_run, site_name
from aso_agents.report_junctions import junction_measurements
from test_report_explorer import run_fixture, save
from test_report_junctions import point


@pytest.mark.parametrize("status", ["skipped_no_nearby_splice_site", "unscored", "failed", "not_run"])
@pytest.mark.parametrize("nested", [False, True])
def test_skipped_rows_never_supply_a_prediction_or_a_filter_value(tmp_path, status, nested):
    _, rows, _ = run_fixture(tmp_path)
    state = {"splice_eval_status": status, "splice_eval_skip_reason": "No evaluable site."}
    rows[1].update({"splice_eval_summary": state} if nested else state)
    rows[1]["selected_effect_evidence"] = [{"label":"acceptor@110", "prediction":{"values":[0, 0]}}]
    rows[2]["splice_site_deltas"][0].update(delta_acceptor_deletion=0, delta_acceptor_replacement=0)
    save(tmp_path, "artifacts/design/steric_jobs/j/scored_tiles.json", {"rows": rows})
    data = project_run(tmp_path)
    valid, skipped, zero = data["records"]
    assert valid["effect"] == pytest.approx(0.2)
    assert skipped["effect"] is None and all(v is None for v in skipped["predictions"])
    assert skipped["splice_message"] == "No evaluable site."
    junction, = skipped["junction_measurements"]
    assert junction["mean"] is None and junction["recorded_status"] == status
    assert junction["predictions"] == {"deletion":None, "replacement":None}
    assert zero["effect"] == 0 and zero["predictions"] == [0, 0]
    attribute, = [a for a in data["attributes"] if a["group"] == "Splice junction predictions"]
    assert attribute["values"] == [pytest.approx(0.2), None, 0]


@pytest.mark.parametrize("extra", [
    {"selected_label":"X", "selected_delta_deletion":0, "selected_delta_replacement":0},
    {"delta_names":["X"], "delta_deletion":[0], "delta_replacement":[0]},
    {"selected_effect_evidence":[{"label":"X", "prediction":{"values":[0,0]}}]},
])
def test_missing_status_precedes_residual_numbers_in_the_old_display_fields(extra):
    source = dict(extra, splice_eval_status="skipped")
    assert _effects(source,"X",None) == (None, [])
    assert _effects({"source_annotations": source},"X",None) == (None, [])
    assert _effects(extra,"X",None) == (0,[0,0])


def test_skip_at_one_site_does_not_hide_recorded_values_elsewhere():
    row = {"splice_site_deltas":[point(values=(0, 0), evaluation_status="not_evaluated"),
                                 point("donor", 90, values=(0.125, None))]}
    before = deepcopy(row)
    first, second = junction_measurements(row, {"id":"a"}, {}, site_name)
    assert first["mean"] is None and second["mean"] is None
    assert first["predictions"] == {"deletion":None, "replacement":None}
    assert second["predictions"] == {"deletion":0.125, "replacement":None}
    assert _effects(row, "acceptor@110", None) == (None, [])
    assert _effects(row, "donor@90", None) == (None, [0.125, None])
    assert before == row


def test_two_disagreeing_measurements_have_no_single_display_value():
    row = {"splice_site_deltas": [point(), point(values=(0,0))]}
    conflict, = junction_measurements(row, {"id":"a"}, {}, site_name)
    assert conflict["status"] == "conflicting_records"
    assert conflict["predictions"] == {"deletion":None, "replacement":None}
    assert [v["predictions"]["deletion"] for v in conflict["variants"]] == [-.2, 0]


def test_same_label_on_multiple_references_is_not_one_measured_site(tmp_path):
    _, rows, _ = run_fixture(tmp_path)
    rows[1]["splice_site_deltas"] = [point(), point(reference="TX.3",values=(0,0))]
    save(tmp_path, "artifacts/design/steric_jobs/j/scored_tiles.json", {"rows":rows})
    second = project_run(tmp_path)["records"][1]
    assert len(second["junction_measurements"]) == 2
    assert second["effect"] is None and not second["predictions"]
    assert "separate" in second["splice_message"].lower()


def test_saved_attribute_filters_omit_stale_predictions_but_retain_source_metadata():
    from aso_agents.report_attributes import flatten_attributes
    row = {"splice_eval_status":"skipped", "delta_deletion":"0.000", "GC":0.45,
           "splice_site_deltas":[point(values=(0,0))],
           "selected_effect_evidence":[{"label":"X", "prediction":{"values":[0,0]}}]}
    old = deepcopy(row)
    fields = flatten_attributes(row)
    assert fields[("splice_eval_status",)]["values"] == ["skipped"]
    assert fields[("GC",)]["values"] == [0.45]
    assert fields[("delta_deletion",)]["values"] == [None]
    assert fields[("splice_site_deltas","[]","delta_acceptor_deletion")]["values"] == [None]
    assert fields[("selected_effect_evidence","[]","prediction","values","[]")]["values"] == [None,None]
    assert row == old
    sites = [point(values=(0,0),evaluation_status="skipped"), point(values=(0,.2))]
    raw = flatten_attributes({"splice_site_deltas":sites})
    assert raw[("splice_site_deltas","[]","delta_acceptor_replacement")]["values"] == [None,.2]


def test_browser_keeps_zero_and_omits_skipped_when_filtering(tmp_path):
    import shutil
    from aso_agents.readable_report import basic_document
    playwright=pytest.importorskip("playwright.sync_api")
    browser_path=shutil.which("google-chrome") or shutil.which("chromium")
    if not browser_path:
        pytest.skip("Local browser unavailable")
    _, raw, _ = run_fixture(tmp_path)
    raw[1].update(splice_eval_status="skipped", splice_eval_skip_reason="No measured site.")
    raw[2]["splice_site_deltas"][0].update(delta_acceptor_deletion=0, delta_acceptor_replacement=0)
    save(tmp_path, "artifacts/design/steric_jobs/j/scored_tiles.json", {"rows":raw})
    data = project_run(tmp_path)
    with playwright.sync_playwright() as p:
        browser=p.chromium.launch(executable_path=browser_path,headless=True,args=["--no-sandbox"])
        page=browser.new_page()
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.set_content(basic_document("Observation status","# Test",candidate_data=data))
        rows = page.locator("tbody tr[data-record]")
        cells = rows.locator("[data-column=effect]")
        assert cells.all_inner_texts() == ["+0.200", "0.000", "Unavailable"]
        rows.last.locator("summary").last.click()
        assert "No measured site." in rows.last.inner_text()
        page.get_by_label("Minimum predicted splice effect",exact=True).fill("0")
        assert cells.all_inner_texts() == ["+0.200", "0.000"]
        assert not errors
        browser.close()
