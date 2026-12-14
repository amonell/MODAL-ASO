"""The report table renderer takes only the text being displayed."""

from aso_agents.report_presentation import markdown_html, table_html


def test_table_separator_depends_only_on_row_syntax():
    result = table_html(["| Name | Value |", "| :--- | ---: |", "| A | --- |"])
    assert "<th>Name</th><th>Value</th>" in result
    assert "<td>A</td><td>---</td>" in result
    assert ":---" not in result
    assert "<table>" not in markdown_html("ordinary text")


def test_render_table_escapes_user_text_and_hides_alignment_row():
    result = markdown_html(
        "| **Name** | Value |\n| :--- | ---: |\n| A & B | <tag> |"
    )
    assert "<th><strong>Name</strong></th>" in result
    assert "<td>A &amp; B</td><td>&lt;tag&gt;</td>" in result
    assert result.count("<tr>") == 2
    assert "---" not in result
