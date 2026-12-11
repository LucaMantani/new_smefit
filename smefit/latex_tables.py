"""
smefit.latex_tables.py

Writes a report table as LaTeX, beside the CSV reportengine writes for it.

:func:`table` is the decorator of the providers of :mod:`smefit.tables`: it is
reportengine's, whose final action also writes ``<name>.tex`` next to
``<name>.csv``. :func:`dataframe_to_tex` is what goes in that file. In the
HTML report, a button copying that file to the clipboard follows the table.

A helper module, not a reportengine provider: it is not registered in
``smefit_providers``.
"""

from __future__ import annotations

import html
import pathlib
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from reportengine.floatformatting import format_number
from reportengine.table import Table, savetable
from reportengine.table import table as csv_table

if TYPE_CHECKING:
    from collections.abc import Callable

# The packages a table needs, named in a comment on its first line
_PACKAGES = "booktabs,longtable,multirow"
# The rule ``clines`` draws between two groups of a MultiIndex
_CLINE = re.compile(r"\\cline\{(\d+-\d+)\}")
# The rule after the last row, which ``\bottomrule`` already closes
_LAST_CLINE = re.compile(r"(?:\\cline\{\d+-\d+\}\n)+(?=\\end\{longtable\})")
# The characters pdflatex cannot typeset from UTF-8 input, as math commands.
# Those it can (accented letters, the micro sign, ``±``, ``×``, dashes,
# quotes, ...) are left as they are.
_MATH_SYMBOLS = {
    "−": "-",
    "≤": r"\leq",
    "≥": r"\geq",
    "≠": r"\neq",
    "≈": r"\approx",
    "∼": r"\sim",
    "∝": r"\propto",
    "∞": r"\infty",
    "↔": r"\leftrightarrow",
    "√": r"\surd",
    "∑": r"\sum",
    "∫": r"\int",
    "∂": r"\partial",
    "∈": r"\in",
    "ℓ": r"\ell",
    "ħ": r"\hbar",
    # Greek letters; omicron looks like a Latin o
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "ε": r"\varepsilon",
    "ζ": r"\zeta",
    "η": r"\eta",
    "θ": r"\theta",
    "ι": r"\iota",
    "κ": r"\kappa",
    "λ": r"\lambda",
    "μ": r"\mu",
    "ν": r"\nu",
    "ξ": r"\xi",
    "ο": "o",
    "π": r"\pi",
    "ρ": r"\rho",
    "σ": r"\sigma",
    "τ": r"\tau",
    "υ": r"\upsilon",
    "φ": r"\varphi",
    "χ": r"\chi",
    "ψ": r"\psi",
    "ω": r"\omega",
    "Γ": r"\Gamma",
    "Δ": r"\Delta",
    "Θ": r"\Theta",
    "Λ": r"\Lambda",
    "Ξ": r"\Xi",
    "Π": r"\Pi",
    "Σ": r"\Sigma",
    "Υ": r"\Upsilon",
    "Φ": r"\Phi",
    "Ψ": r"\Psi",
    "Ω": r"\Omega",
}
# \ensuremath: the same command in text and between ``$...$``
_UNICODE_TO_LATEX = str.maketrans(
    {char: rf"\ensuremath{{{command}}}" for char, command in _MATH_SYMBOLS.items()}
)


def _cell(value: Any) -> str:
    """A cell as the HTML report writes it: floats through reportengine's
    ``format_number``, a missing number as ``--``."""
    if isinstance(value, (float, np.floating)):
        return "--" if np.isnan(value) else format_number(value)
    return str(value)


def dataframe_to_tex(table: pd.DataFrame) -> str:
    r"""The LaTeX of a report table: a ``longtable``, with booktabs rules.

    Text in the cells, the index and the headers is escaped except between
    ``$...$``, so a label already written in LaTeX math stays as it is. A
    MultiIndex is drawn as groups: the label of a group spans its rows and a
    rule separates two groups, and the label over several columns is centred
    across them. The characters pdflatex cannot read from UTF-8, such as Greek
    letters or ``−`` (U+2212), become the matching math commands.

    The output is the bare environment, without a caption or a label, so that
    it can be ``\input`` anywhere a ``longtable`` fits; its first line names
    the packages it needs.

    Parameters
    ----------
    table : pd.DataFrame
        The table, as a report provider returns it.

    Returns
    -------
    str
        The LaTeX source.
    """
    styler = (
        table.style.format(_cell, escape="latex-math")
        .format_index(_cell, escape="latex-math", axis=0)
        .format_index(_cell, escape="latex-math", axis=1)
    )
    grouped = isinstance(table.index, pd.MultiIndex)
    tex = styler.to_latex(
        environment="longtable",
        hrules=True,
        clines="skip-last;data" if grouped else None,
        multicol_align="c",
    )
    if grouped:
        tex = _CLINE.sub(r"\\cmidrule{\1}", _LAST_CLINE.sub("", tex))
    tex = tex.translate(_UNICODE_TO_LATEX)
    return f"% Needs \\usepackage{{{_PACKAGES}}}.\n{tex}"


_COPY_LABEL = "Copy LaTeX"
# The copy button's onclick: the clipboard API, or where a page opened from a
# file is refused it, the copy command on a scratch textarea
_COPY_SCRIPT = (
    "const b = this, t = b.parentElement.dataset.tex;"
    " const done = () => {"
    " b.textContent = 'Copied';"
    f" setTimeout(() => b.textContent = '{_COPY_LABEL}', 1500); }};"
    " const fallback = () => {"
    " const a = document.createElement('textarea');"
    " a.value = t; document.body.appendChild(a); a.select();"
    " document.execCommand('copy'); a.remove(); done(); };"
    " if (navigator.clipboard) navigator.clipboard.writeText(t).then(done, fallback);"
    " else fallback();"
)


def _attribute(value: str) -> str:
    """*value* as an HTML attribute value on one line: pandoc reads a raw HTML
    tag as it is only when the tag does not span a blank line."""
    return html.escape(value, quote=True).replace("\n", "&#10;")


class TexTable(Table):
    """reportengine's ``Table``, followed in the report by a button copying
    its ``.tex`` to the clipboard."""

    @property
    def as_markdown(self) -> str:
        tex_path = pathlib.Path(self.path).with_suffix(".tex")
        controls = (
            f'<div class="tex-table" data-tex="{_attribute(tex_path.read_text(encoding="utf-8"))}">'
            f'<button type="button" onclick="{_attribute(_COPY_SCRIPT)}">'
            f"{_COPY_LABEL}</button>"
            "</div>"
        )
        return f"{super().as_markdown}\n{controls}\n"


def _save_table_and_tex(df: pd.DataFrame, path: pathlib.Path) -> TexTable:
    """reportengine's final action for a table, then ``path`` with the
    ``.tex`` suffix: :func:`dataframe_to_tex` of the same table. The report
    renders the returned :class:`TexTable`."""
    result = savetable(df, path)
    pathlib.Path(path).with_suffix(".tex").write_text(
        dataframe_to_tex(df), encoding="utf-8"
    )
    return TexTable.fromdf(result, path=result.path)


def table(f: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
    """Make *f* a report table: reportengine's ``table``, which saves it as a
    CSV in ``tables/``, and :func:`dataframe_to_tex` of it beside the CSV."""
    f = csv_table(f)
    f.final_action = _save_table_and_tex  # type: ignore[attr-defined]
    return f
