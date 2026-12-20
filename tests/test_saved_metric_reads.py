"""The HTML renderer needs only fields for entries already in the report."""
import json
from pathlib import Path

import pytest

from aso_agents.run_layout import canonical_run_path

from aso_agents.intake import html as intake_html


def stub_target(kind, entries):
    return {"output_types": [kind], "recommended_asos": entries}


def render(tmp_path, monkeypatch, targets, rows, *, invalid_tail=False):
    import run_goal_intake as runtime

    path = canonical_run_path(tmp_path, "tiling", "scored_tiles.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rows": rows}) + ("invalid" if invalid_tail else ""))
    other = canonical_run_path(tmp_path, "gapmer_tiling", "gapmer_scored_uniqueness.json")
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_text(json.dumps({"rows": [{"Start": 1, "End": 2, "Sequence": "label", "PhyloP": 3}]}))
    monkeypatch.setattr(intake_html, "_build_targets", lambda *args: targets)
    monkeypatch.setattr(intake_html, "_collect_route_data", lambda *args: {})
    monkeypatch.setattr(intake_html, "_collect_ranked_asos", lambda *args, **kwargs: [])
    monkeypatch.setattr(intake_html, "build_report_explainer_context", lambda **kwargs: {})
    monkeypatch.setattr(intake_html, "report_explainer_is_valid", lambda x: True)
    monkeypatch.setattr(intake_html, "build_goal_intake_html_payload", lambda **kw: kw["core_payload"])
    monkeypatch.setattr(intake_html, "render_goal_intake_html", lambda raw: "<html>Saved</html>")
    opened = []
    original = Path.open

    def trace(self, *args, **kwargs):
        if self in (path, other):
            opened.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", trace)
    result = runtime._generate_goal_intake_html_report(str(tmp_path), {"gene_symbol": "TEST"}, saved_explainer={})
    assert result and Path(result).exists()
    return opened


def test_rendering_with_no_metric_requests_skips_both_saved_tables(tmp_path, monkeypatch):
    assert not render(tmp_path, monkeypatch, [stub_target("steric_tiling", [])], [])


def test_rendering_skips_existing_metrics_including_zero(tmp_path, monkeypatch):
    item = {
        "start": 1, "end": 2, "sequence": "label", "phastcon": 0, "phylop": 0,
        "isoform_uniqueness_score": 0, "isoform_uniqueness_count": 0,
    }
    assert not render(tmp_path, monkeypatch, [stub_target("gapmer_tiling", [item])], [])
    assert item["phylop"] == 0


@pytest.mark.parametrize("count, expected", [("3", 3), (0, 0), (False, None), (1.5, None), (2**54+1, 2**54+1)])
def test_rendering_does_not_round_counts(tmp_path, monkeypatch, count, expected):
    item = {"start": 1, "end": 2, "sequence": "label"}
    row = {"Start": 1, "End": 2, "Sequence": "label", "isoform_uniqueness_count": count}
    render(tmp_path, monkeypatch, [stub_target("steric_tiling", [item])], [row])
    assert item.get("isoform_uniqueness_count") == expected


def test_rendering_reads_only_the_needed_table_once_and_keeps_the_final_row(tmp_path, monkeypatch):
    a = {"start": 1, "end": 2, "sequence": "label", "phastcon": 0}
    b = {"start": 1, "end": 2, "sequence": "label"}
    target = stub_target("steric_tiling", [a])
    target["recommended_asos_by_type"] = {"steric_tiling": [b]}
    row = {"Start": 1, "End": 2, "Sequence": "label", "Phastcon": 0.75}
    reads = render(tmp_path, monkeypatch, [target], [
        None, {**row, "PhyloP": 3}, {**row, "Sequence": "ignored"}, {**row, "PhyloP": "2.5"},
    ])
    assert a["phastcon"] == 0 and b["phastcon"] == 0.75 and a["phylop"] == b["phylop"] == 2.5
    assert reads == ["scored_tiles.json"]


def test_rendering_reads_gapmer_table_independently(tmp_path, monkeypatch):
    item = {"start": 1, "end": 2, "sequence": "label"}
    reads = render(tmp_path, monkeypatch, [stub_target("gapmer_tiling", [item])], [])
    assert item["phylop"] == 3 and reads == ["gapmer_scored_uniqueness.json"]


def test_rendering_does_not_use_partial_results_when_source_is_truncated(tmp_path, monkeypatch):
    item = {"start": 1, "end": 2, "sequence": "label"}
    row = {"Start": 1, "End": 2, "Sequence": "label", "Phastcon": 0}
    render(tmp_path, monkeypatch, [stub_target("steric_tiling", [item])], [row], invalid_tail=True)
    assert "phastcon" not in item


@pytest.mark.parametrize("invalid", [True, "NaN", "Infinity", "-inf"])
def test_invalid_values_never_become_recorded_measurements(tmp_path, monkeypatch, invalid):
    item = {"start": 1, "end": 2, "sequence": "label"}
    row = {"Start": 1, "End": 2, "Sequence": "label", "Phastcon": invalid, "PhyloP": 0}
    render(tmp_path, monkeypatch, [stub_target("steric_tiling", [item])], [row])
    assert "phastcon" not in item and item["phylop"] == 0
