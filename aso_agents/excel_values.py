"""Write recorded values to Excel, preserving text and the order of columns."""

import json
from pathlib import Path
import re

EXCEL_TEXT_UNITS = 32767
PART_TEXT_UNITS = 30000


def column_key(value):
    return re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower()).strip("_")


def ordered_columns(rows):
    return list(dict.fromkeys(key for row in rows for key in row))


def excel_cell_value(value):
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    try:
        return json.dumps(value, ensure_ascii=True)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return str(value)


def _append_record(worksheet, values, row_number):
    """Treat formulas and Excel error names in the source as literal labels."""
    worksheet.append(values)
    for index, value in enumerate(values, start=1):
        if isinstance(value, str) and value.startswith(("=", "#")):
            worksheet.cell(row_number, index).data_type = "s"


def excel_text_units(text: str) -> int:
    return len(text.encode('utf-16-le')) // 2


def excel_text_parts(text: str) -> list[str]:
    """Split at character boundaries, including supplementary Unicode."""
    parts = []
    start = 0
    units = 0
    for index, character in enumerate(text):
        width = 2 if ord(character) > 0xffff else 1
        if units + width > PART_TEXT_UNITS:
            parts.append(text[start:index])
            start = index
            units = 0
        units += width
    parts.append(text[start:])
    return parts


class LosslessExcelValues:
    """Store oversized cells once, with links from every view of a source row."""

    def __init__(self, workbook, columns, reserved_titles=()):
        self.workbook = workbook
        self.columns = list(columns)
        used_titles = {str(name)[:31].casefold() for name in reserved_titles}
        used_titles.update(name.casefold() for name in workbook.sheetnames)
        self.title = 'Long values'
        suffix = 1
        while self.title.casefold() in used_titles:
            suffix += 1
            self.title = f'Long values {suffix}'
        self.values = {}
        self.parts = []

    def append(self, worksheet, source_row_index, columns, values):
        """Append already serialized values; row index refers to the All sheet."""
        cells, links = [], []
        for column_index, (column, value) in enumerate(zip(columns, values), start=1):
            if isinstance(value, str) and excel_text_units(value) > EXCEL_TEXT_UNITS:
                key = (source_row_index, column)
                if key not in self.values:
                    value_id = f'R{source_row_index + 1}C{self.columns.index(column) + 1}'
                    start_row = len(self.parts) + 2
                    parts = excel_text_parts(value)
                    self.values[key] = (value_id, start_row)
                    self.parts.extend([
                        [value_id, source_row_index + 2, column, part_index, len(parts), part]
                        for part_index, part in enumerate(parts, start=1)])
                value_id, start_row = self.values[key]
                value = f'See {self.title}: {value_id}'
                links.append((column_index, start_row))
            cells.append(value)
        _append_record(worksheet, cells, source_row_index + 2)
        for column_index, start_row in links:
            cell = worksheet.cell(source_row_index + 2, column_index)
            cell.hyperlink = f"#'{self.title}'!A{start_row}"
            cell.style = 'Hyperlink'

    def finish(self):
        if not self.parts:
            return
        sheet = self.workbook.create_sheet(title=self.title)
        sheet.append(['Value ID', 'All row', 'Field', 'Part', 'Parts', 'Text'])
        for row_number, row in enumerate(self.parts, start=2):
            _append_record(sheet, row, row_number)
        sheet.freeze_panes = 'A2'


def write_rows_excel(rows, output_path, sheet_groups=None, *, include_group=None):
    """Write the full table and selected column groups with the same serialization."""
    if not rows:
        return None, "excel_no_rows"
    try:
        import openpyxl
    except Exception as exc:
        return None, f"excel_dependency_missing: {exc}"
    columns = ordered_columns(rows)
    if not columns:
        return None, "excel_no_columns"
    if any(not isinstance(key, str) or excel_text_units(key) > EXCEL_TEXT_UNITS for key in columns):
        return None, "excel_invalid_header"

    groups = list(sheet_groups or [])
    by_key = {column_key(name): name for name in columns}
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    long_values = LosslessExcelValues(workbook, columns, ["All", *(name for name, _ in groups)])

    def write_sheet(title, fields):
        worksheet = workbook.create_sheet(title=(title or "Sheet")[:31])
        _append_record(worksheet, fields, 1)
        for index, row in enumerate(rows):
            values = [excel_cell_value(row.get(field, "")) for field in fields]
            long_values.append(worksheet, index, fields, values)
        worksheet.freeze_panes = "A2"

    try:
        write_sheet("All", columns)
        for name, requested in groups:
            resolved = []
            for field in requested:
                actual = by_key.get(column_key(field))
                if actual and actual not in resolved:
                    resolved.append(actual)
            if resolved and (include_group is None or include_group(name, resolved)):
                write_sheet(name, resolved)
        long_values.finish()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        workbook.save(output_path)
    except Exception as exc:
        return None, f"excel_write_failed: {exc}"
    finally:
        workbook.close()
    return output_path, None
