"""The README results section is generated, never typed: check the plumbing."""
import pandas as pd
import pytest
import real_data_results as rdr


def test_section_is_replaced_between_markers_only(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{rdr.START}\nold\n{rdr.END}\nrest\n")
    rdr.write_readme(readme, "new section")
    assert readme.read_text() == f"intro\n{rdr.START}\nnew section\n{rdr.END}\nrest\n"


def test_missing_markers_stop_the_script(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers here")
    with pytest.raises(SystemExit):
        rdr.write_readme(readme, "x")


def test_markdown_table_and_formats():
    table = rdr.md_table(pd.DataFrame({"a": [1], "b": ["x"]}))
    assert table.splitlines() == ["| a | b |", "|---|---|", "| 1 | x |"]
    assert rdr.pct(0.456) == "46%" and rdr.pct(float("nan")) == "–"
