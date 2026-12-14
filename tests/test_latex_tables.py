"""Unit tests for smefit.latex_tables: the LaTeX written beside each report
table, the decorator that writes it, and its copy button in the report."""

from __future__ import annotations

import shutil
import subprocess
from html.parser import HTMLParser
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from reportengine.floatformatting import format_number
from reportengine.table import Table, savetable

from smefit.latex_preview import compile_preview, preview_tex
from smefit.latex_tables import (
    _COPY_LABEL,
    _MATH_SYMBOLS,
    TexTable,
    _save_table_and_tex,
    dataframe_to_tex,
    table,
)

if TYPE_CHECKING:
    from pathlib import Path

_MATH = r"$N_{\mathrm{dat}}$"


def _rows(tex: str) -> list[str]:
    """The data rows of a table: the lines after ``\\endlastfoot``."""
    body = tex.split("\\endlastfoot\n", 1)[1].split("\\end{longtable}", 1)[0]
    return body.splitlines()


def _grouped() -> pd.DataFrame:
    """Two groups of two datasets, then an overall total."""
    index = pd.MultiIndex.from_tuples(
        [("G1", "A"), ("G1", "Total"), ("G2", "B"), ("G2", "Total"), ("All", "Total")]
    )
    return pd.DataFrame({"chi2": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=index)


# --------------------------------------------------------------------------- #
# dataframe_to_tex: escaping
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "tex"),
    [
        ("95% CL", r"95\% CL"),
        ("fit_1", r"fit\_1"),
        ("A & B", r"A \& B"),
        ("run #2", r"run \#2"),
        ("cost $5", r"cost \$5"),
        (_MATH, _MATH),
        (r"$\mathrm{ATLAS\_tt}$ at 13%", r"$\mathrm{ATLAS\_tt}$ at 13\%"),
    ],
)
def test_text_is_escaped_and_math_is_not_in_every_part_of_the_table(
    text: str, tex: str
) -> None:
    columns = pd.MultiIndex.from_tuples([(text, text)])
    frame = pd.DataFrame([[text]], index=[text], columns=columns)

    rows = dataframe_to_tex(frame).splitlines()

    # the two header levels, then the row: index and cell
    assert rf" & {tex} \\" in rows
    assert rf"{tex} & {tex} \\" in rows


def test_first_line_names_the_packages_and_the_rest_is_a_bare_longtable() -> None:
    tex = dataframe_to_tex(pd.DataFrame({"a": [1.0]}))

    first, rest = tex.split("\n", 1)
    assert first == r"% Needs \usepackage{booktabs,longtable,multirow}."
    assert rest.startswith(r"\begin{longtable}")
    assert rest.rstrip().endswith(r"\end{longtable}")
    for float_part in (r"\begin{table}", r"\caption", r"\label"):
        assert float_part not in tex


def test_rules_are_booktabs() -> None:
    tex = dataframe_to_tex(pd.DataFrame({"a": [1.0]}))

    for rule in (r"\toprule", r"\midrule", r"\bottomrule"):
        assert rule in tex
    assert r"\hline" not in tex


# --------------------------------------------------------------------------- #
# dataframe_to_tex: characters pdflatex cannot read
# --------------------------------------------------------------------------- #

# What pdflatex rejects but the table must still compile with, and some it reads
_UNREADABLE = "".join(_MATH_SYMBOLS)
_READABLE = "é ü ± × µ ° – — ’ → €"


@pytest.mark.parametrize(
    ("text", "tex"),
    [
        ("W− angle", r"W\ensuremath{-} angle"),
        ("$μ ≤ 1$", r"$\ensuremath{\mu} \ensuremath{\leq} 1$"),
        ("Γ_Z", r"\ensuremath{\Gamma}\_Z"),
    ],
)
def test_characters_pdflatex_cannot_read_become_math_commands(
    text: str, tex: str
) -> None:
    columns = pd.MultiIndex.from_tuples([(text, text)])
    frame = pd.DataFrame([[text]], index=[text], columns=columns)

    rows = dataframe_to_tex(frame).splitlines()

    assert rf" & {tex} \\" in rows
    assert rf"{tex} & {tex} \\" in rows


def test_every_character_pdflatex_cannot_read_is_replaced() -> None:
    tex = dataframe_to_tex(pd.DataFrame({"a": [_UNREADABLE]}, index=["x"]))

    assert not set(_UNREADABLE) & set(tex)


def test_characters_pdflatex_reads_are_left_as_they_are() -> None:
    tex = dataframe_to_tex(pd.DataFrame({"a": [_READABLE]}, index=["x"]))

    assert _rows(tex) == [rf"x & {_READABLE} \\"]


# --------------------------------------------------------------------------- #
# dataframe_to_tex: groups
# --------------------------------------------------------------------------- #


def test_a_multiindex_spans_each_group_label_and_rules_between_groups() -> None:
    rows = _rows(dataframe_to_tex(_grouped()))

    assert rows == [
        r"\multirow[c]{2}{*}{G1} & A & 1 \\",
        r" & Total & 2 \\",
        r"\cmidrule{1-3}",
        r"\multirow[c]{2}{*}{G2} & B & 3 \\",
        r" & Total & 4 \\",
        r"\cmidrule{1-3}",
        r"All & Total & 5 \\",
    ]


def test_a_flat_index_has_neither_spans_nor_rules_between_rows() -> None:
    tex = dataframe_to_tex(pd.DataFrame({"a": [1.0, 2.0]}, index=["x", "y"]))

    assert r"\multirow" not in tex
    assert r"\cmidrule" not in tex
    assert r"\cline" not in tex
    assert _rows(tex) == [r"x & 1 \\", r"y & 2 \\"]


def test_a_column_label_over_several_columns_is_centred_across_them() -> None:
    columns = pd.MultiIndex.from_tuples([("fit", "a"), ("fit", "b")])
    tex = dataframe_to_tex(pd.DataFrame([[1.0, 2.0]], columns=columns))

    assert r"\multicolumn{2}{c}{fit}" in tex


# --------------------------------------------------------------------------- #
# dataframe_to_tex: numbers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value", [0.123456, 2.0, 1e-7, -3.5e6, np.float32(0.25)])
def test_floats_are_written_as_the_html_report_writes_them(value: float) -> None:
    tex = dataframe_to_tex(pd.DataFrame({"a": [value]}, index=["x"]))

    assert _rows(tex) == [rf"x & {format_number(value)} \\"]


def test_a_missing_number_is_a_dash() -> None:
    tex = dataframe_to_tex(pd.DataFrame({"a": [np.nan], "b": [None]}, index=["x"]))

    assert _rows(tex) == [r"x & -- & None \\"]


def test_ints_and_strings_are_written_as_they_are() -> None:
    tex = dataframe_to_tex(pd.DataFrame({"a": [7], "b": ["[-1, 2]"]}, index=["x"]))

    assert _rows(tex) == [r"x & 7 & [-1, 2] \\"]


# --------------------------------------------------------------------------- #
# dataframe_to_tex: edge cases
# --------------------------------------------------------------------------- #


def test_a_repeated_index_does_not_raise() -> None:
    tex = dataframe_to_tex(pd.DataFrame({"a": [1.0, 2.0]}, index=["x", "x"]))

    assert _rows(tex) == [r"x & 1 \\", r"x & 2 \\"]


def test_an_empty_table_does_not_raise() -> None:
    assert r"\begin{longtable}" in dataframe_to_tex(pd.DataFrame())


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="needs pdflatex")
def test_a_table_mixing_everything_compiles(tmp_path: Path) -> None:
    index = pd.MultiIndex.from_tuples(
        [
            ("Top & co", r"$\mathrm{ATLAS\_tt}$"),
            ("Top & co", "Total"),
            ("run #2", "fit_1 at 95%"),
            ("$μ$ and Ω", _UNREADABLE),
            ("All", "Total"),
        ]
    )
    columns = pd.MultiIndex.from_tuples(
        [("fit_1", _MATH), ("fit_1", "cost $5"), ("fit 2", "best fit")]
    )
    frame = pd.DataFrame(
        [
            [1, 0.5, np.nan],
            [2, np.nan, 1e-7],
            [3, 1.5, "[-1, 2]"],
            [4, 0.25, _READABLE],
            [6, 2.0, 0.1],
        ],
        index=index,
        columns=columns,
    )
    (tmp_path / "table.tex").write_text(dataframe_to_tex(frame))
    (tmp_path / "preview.tex").write_text(preview_tex("table"))

    compile_preview(tmp_path, "preview", "table")

    assert (tmp_path / "preview.pdf").exists()
    assert not (tmp_path / "preview.log").exists()


# --------------------------------------------------------------------------- #
# table
# --------------------------------------------------------------------------- #


def test_the_final_action_writes_the_csv_and_the_tex_beside_it(
    tmp_path: Path,
) -> None:
    frame = _grouped()
    path = tmp_path / "chi2_table.csv"
    reference = tmp_path / "reference.csv"

    result = _save_table_and_tex(frame, path)
    savetable(frame, reference)

    assert path.read_bytes() == reference.read_bytes()
    assert (tmp_path / "chi2_table.tex").read_text() == dataframe_to_tex(frame)
    # the report renders the returned Table and links to its path
    assert isinstance(result, TexTable)
    assert isinstance(result, Table)
    assert result.path == path
    pd.testing.assert_frame_equal(pd.DataFrame(result), frame)


def test_the_decorator_is_reportengines_with_the_tex_final_action() -> None:
    def provider() -> pd.DataFrame:
        return pd.DataFrame()

    decorated = table(provider)

    assert decorated is provider
    assert decorated.final_action is _save_table_and_tex
    # reportengine's own parts stay: the CSV path and the highlight
    assert decorated.prepare.__name__ == "prepare_path"
    assert decorated.highlight == "table"


# --------------------------------------------------------------------------- #
# TexTable: the copy button in the report
# --------------------------------------------------------------------------- #


class _Controls(HTMLParser):
    """The ``tex-table`` blocks of a page and their buttons by label,
    attributes decoded."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[dict[str, str | None]] = []
        self.buttons: list[dict[str, str]] = []
        self._label: list[str] | None = None
        self._onclick = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "div" and attributes.get("class") == "tex-table":
            self.blocks.append(attributes)
        if tag == "button":
            self._label, self._onclick = [], attributes.get("onclick") or ""

    def handle_data(self, data: str) -> None:
        if self._label is not None:
            self._label.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "button" and self._label is not None:
            # pandoc may wrap a label over two lines
            label = " ".join("".join(self._label).split())
            self.buttons.append({"label": label, "onclick": self._onclick})
            self._label = None


def _controls(page: str) -> _Controls:
    parser = _Controls()
    parser.feed(page)
    return parser


def _awkward() -> pd.DataFrame:
    """A table whose LaTeX holds what HTML or markdown would misread: tags,
    quotes, ampersands, emphasis, backticks, a lone ``$`` and Unicode."""
    index = pd.MultiIndex.from_tuples(
        [("G_1", r"$\mathrm{A\_x}$"), ("G_1", "Total"), ("B & C", "*x* _y_")]
    )
    return pd.DataFrame(
        {"chi2 [%]": [1.0, np.nan, 0.5], "note": ["<b>", 'it\'s "x"', "`a` $5 μ−1"]},
        index=index,
    )


def _report_table(tmp_path: Path) -> TexTable:
    """The table as the report gets it, written under ``tables/`` as a run
    writes it."""
    (tmp_path / "tables").mkdir()
    return _save_table_and_tex(_awkward(), tmp_path / "tables" / "chi2.csv")


def _assert_controls_of_chi2(page: str, tmp_path: Path) -> None:
    """One block holding the ``.tex``, with the copy button."""
    controls = _controls(page)
    [block] = controls.blocks
    assert block["data-tex"] == (tmp_path / "tables" / "chi2.tex").read_text()
    [copy] = controls.buttons
    assert copy["label"] == _COPY_LABEL
    assert "navigator.clipboard" in copy["onclick"]


def test_the_report_shows_the_table_then_a_copy_button(
    tmp_path: Path,
) -> None:
    result = _report_table(tmp_path)

    markdown = result.as_markdown

    assert markdown.startswith(Table.as_markdown.fget(result))
    _assert_controls_of_chi2(markdown, tmp_path)
    assert "<a " not in markdown


def test_the_controls_are_one_line_so_pandoc_keeps_them_raw(tmp_path: Path) -> None:
    markdown = _report_table(tmp_path).as_markdown

    [controls] = [line for line in markdown.splitlines() if "<button" in line]
    assert controls.startswith('<div class="tex-table"')
    assert controls.endswith("</div>")


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc")
def test_pandoc_passes_the_latex_to_the_button_unchanged(tmp_path: Path) -> None:
    """The conversion reportengine's ``report`` runs, on the table's markdown."""
    result = _report_table(tmp_path)
    (tmp_path / "index.md").write_text(f"Title\n=====\n{result.as_markdown}\nafter\n")

    subprocess.run(
        ["pandoc", "index.md", "-o", "index.html", "-s", "--toc"]
        + ["-f", "markdown+raw_html", "--to", "html5"],
        check=True,
        cwd=tmp_path,
    )

    _assert_controls_of_chi2((tmp_path / "index.html").read_text(), tmp_path)
