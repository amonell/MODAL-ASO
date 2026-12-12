"""Keep review status in view even when design context is collapsed."""
import pytest

from aso_agents import report_presentation as presentation
from aso_agents.readable_report import readable_markdown_html

INTRO = "# Run Output Summary\nOutput folder: `example`.\nThis run designed a panel.\n\n## Practical interpretation\nResults."
NOTICE = "The listed candidates are provisional because recommendation review is incomplete."


@pytest.mark.parametrize("explorer", ["", '<section id="explorer">Candidate charts</section>'])
@pytest.mark.parametrize("legacy", [False, True])
def test_provisional_review_precedes_folded_context_and_explorer(tmp_path, explorer, legacy):
    path = tmp_path / "shortlist.md"
    path.write_text("# Provisional panel\n\nEvidence retained.\n", encoding='utf-8')
    if legacy:
        md = INTRO + "\n\n## Provisional panel\n\nEvidence retained.\n"
    else:
        md = presentation.append_shortlist_section(INTRO, path, tmp_path)
        assert md.startswith("# Run Output Summary\nOutput folder:")
        assert md.index(NOTICE) < md.index("This run designed")
        assert md.endswith("## Provisional panel\n\nEvidence retained.\n")
    text = readable_markdown_html(md, tmp_path, explorer=explorer)
    assert text.count(NOTICE) == 1
    assert text.index(NOTICE) < text.index("Evidence retained.")
    assert text.index(NOTICE) < text.index("<details")
    if explorer:
        assert text.index(NOTICE) < text.index("Candidate charts")
    assert path.read_text().startswith("# Provisional panel")


@pytest.mark.parametrize("heading", ["Recommended shortlist", "No eligible candidates", "Selection checks"])
def test_regular_report_and_fragment_bytes_are_preserved(tmp_path, heading):
    path = tmp_path / "shortlist.md"
    path.write_text("# " + heading + "\n\nA note about a provisional panel.\n", encoding='utf-8')
    md = presentation.append_shortlist_section(INTRO, path, tmp_path)
    assert md == INTRO + "\n\n#" + path.read_text()
    assert NOTICE not in readable_markdown_html(md, tmp_path)


def test_code_example_and_other_headings_do_not_change_status(tmp_path):
    text = INTRO + "\n\n~~~md\n## Provisional panel\n~~~\n\n## Provisional panel examples\nSaved excerpts."
    assert NOTICE not in readable_markdown_html(text, tmp_path)
    assert NOTICE not in readable_markdown_html("# Case history\n\n## Provisional panel\n\nExcerpt.", tmp_path)


def test_heading_free_report_and_nonstandard_title_still_expose_the_warning(tmp_path):
    path = tmp_path / "shortlist.md"
    path.write_text("# Provisional panel\n\nOriginal evidence.", encoding="utf-8")
    for body in ("Opening text.", "# My report\n\nOpening text."):
        md = presentation.append_shortlist_section(body, path, tmp_path)
        assert md.index(NOTICE) < md.index("Opening text.")
        assert md.endswith("## Provisional panel\n\nOriginal evidence.")
        text = readable_markdown_html(md, tmp_path, explorer="<section>Chart</section>")
        assert text.count(NOTICE) == 1 and text.index(NOTICE) < text.index("Chart")
