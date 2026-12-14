"""Keep saved-result readers usable without starting the analysis runtime."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("name", ["report_rows", "report_workbook", "report_summary"])
def test_readers_do_not_load_the_pipeline(name):
    program = f"""
import importlib
import sys
importlib.import_module("aso_agents.{name}")
assert "aso_agents.pipeline_tools" not in sys.modules
assert "run_goal_intake" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", program], cwd=Path(__file__).resolve().parents[1], check=True)


def test_existing_entry_points_keep_using_the_same_writers():
    from aso_agents import pipeline_tools, report_rows, report_summary, report_workbook, run_layout

    assert pipeline_tools._summary_row_skip_measurement is report_rows._summary_row_skip_measurement
    assert pipeline_tools._write_v2_rows_excel is report_workbook._write_v2_rows_excel
    assert pipeline_tools._provided_aso_summary_markdown is report_summary._provided_aso_summary_markdown
    assert pipeline_tools._glob_run_paths is run_layout.glob_run_paths
