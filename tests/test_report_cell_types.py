"""Both Excel writers must preserve recorded values when a sheet is opened again."""
import math

import openpyxl
import pytest

from aso_agents import report_rows, report_workbook
from run_goal_intake import _write_aso_excel


@pytest.mark.parametrize("writer", [_write_aso_excel, report_workbook._write_v2_rows_excel])
@pytest.mark.parametrize("read_values", [True, False])
def test_text_stays_text_in_every_sheet(tmp_path, writer, read_values):
    path = tmp_path / "labels.xlsx"
    label = "=value"
    long_text = "x" * 30000 + "=continued" + "y" * 4500
    row = {label: "=initial", "flag": "#N/A", "#REF!": long_text, "zero": 0, "ok": False}
    result, error = writer([row], path, sheet_groups=[("Details", list(row))])
    assert error is None and str(result) == str(path)
    book = openpyxl.load_workbook(path, data_only=read_values)
    try:
        for name in ("All", "Details"):
            sheet = book[name]
            assert list(sheet.values)[0] == tuple(row)
            assert sheet["A2"].value == "=initial" and sheet["A2"].data_type == "s"
            assert sheet["B2"].value == "#N/A" and sheet["B2"].data_type == "s"
            assert sheet["C1"].data_type == "s"
            assert sheet["D2"].value == 0 and sheet["D2"].data_type == "n"
            assert sheet["E2"].value is False and sheet["E2"].data_type == "b"
            assert sheet["C2"].hyperlink is not None
        parts = list(book["Long values"].rows)[1:]
        assert all(cells[2].value == "#REF!" and cells[2].data_type == "s" for cells in parts)
        assert "".join(cells[5].value for cells in parts) == long_text
    finally:
        book.close()


@pytest.mark.parametrize("writer", [_write_aso_excel, report_workbook._write_v2_rows_excel])
def test_unwritable_headers_are_reported_without_truncating_or_replacing_a_file(tmp_path, writer):
    path = tmp_path / "report.xlsx"
    path.write_bytes(b"original")
    result, error = writer([{"z" * 32768: 1}], path)
    assert result is None and "header" in error
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, "NaN", "-Infinity", True, False])
def test_invalid_measurements_cannot_be_printed_as_numbers(value):
    assert report_rows._summary_fmt_float(value) == "NA"
    assert report_rows._summary_fmt_float(0) == "0.0000"
    assert report_rows._summary_fmt_float("0") == "0.0000"
