"""
smefit.latex_tables.py

Writes a report table as LaTeX: :func:`dataframe_to_tex`.

A helper module, not a reportengine provider: it is not registered in
``smefit_providers``.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from reportengine.floatformatting import format_number

# The packages a table needs, named in a comment on its first line
_PACKAGES = "booktabs,longtable,multirow"
# The rule ``clines`` draws between two groups of a MultiIndex
_CLINE = re.compile(r"\\cline\{(\d+-\d+)\}")
# The rule after the last row, which ``\bottomrule`` already closes
_LAST_CLINE = re.compile(r"(?:\\cline\{\d+-\d+\}\n)+(?=\\end\{longtable\})")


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
    across them.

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
    return f"% Needs \\usepackage{{{_PACKAGES}}}.\n{tex}"
