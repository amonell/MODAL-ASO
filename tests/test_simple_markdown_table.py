"""The compact table renderer takes only report text."""

from aso_agents import pipeline_tools as pipeline


def test_table_separator_depends_only_on_row_syntax():
    assert pipeline._is_markdown_table_separator("| :--- | ---: |")
    assert not pipeline._is_markdown_table_separator("| Name | Value |")
    assert not pipeline._is_markdown_table_separator("| A | --- |")
    assert not pipeline._is_markdown_table_separator("ordinary text")


def test_render_table_escapes_user_text_and_hides_alignment_row():
    result = pipeline._render_simple_markdown_html(
        "| **Name** | Value |\n| :--- | ---: |\n| A & B | <tag> |"
    )
    assert "<th><strong>Name</strong></th>" in result
    assert "<td>A &amp; B</td><td>&lt;tag&gt;</td>" in result
    assert result.count("<tr>") == 2
    assert "---" not in result
