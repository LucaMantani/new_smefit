"""Unit tests for smefit.latex_tables: the LaTeX written beside each report
table, and the decorator that writes it."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from reportengine.floatformatting import format_number
from reportengine.table import Table, savetable

from smefit.latex_preview import compile_preview, preview_tex
from smefit.latex_tables import (
    _MATH_SYMBOLS,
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
