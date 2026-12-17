"""
smefit.figures.py

Functions for creating figures and plots.
"""

import itertools
import logging
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Ellipse, Patch, StepPatch, Wedge
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from reportengine.figure import figure, figuregen

from smefit.coefficient_classes import CoefficientClass
from smefit.core import DataGroup
from smefit.credible_intervals import bounds_settings
from smefit.fit_result import Fit, FitNode, FitResult
from smefit.model import EFTModel
from smefit.pca import PCA
from smefit.plot_utils import (
    rescale_exponents,
    select_params,
    set_plot_style,
    thin_tick_labels,
)

log = logging.getLogger(__name__)

# Resolution of the grid a 2D KDE is drawn on, how far past the outermost
# samples it extends (in bandwidths, so the tails are not truncated), and the
# sample count above which a posterior is thinned before the estimate: its cost
# grows linearly with the samples while the estimate barely moves past a few
# thousand.
_KDE_GRIDSIZE = 100
_KDE_CUT = 3
_KDE_MAX_SAMPLES = 5000

# Hatch patterns handed out alongside the colour cycle, one per fit, so a filled
# contour stays distinguishable in print and in greyscale. A hatch is always its
# own unfilled layer over the fill: the PDF backend silently drops the hatch of a
# patch that is both filled and hatched.
_HATCH_CYCLE = ("///", "\\\\\\", "---", "|||", "...", "+++", "ooo")

# Line styles handed out to the confidence levels inside the filled one, from
# the widest down, so each level reads as its own contour; the filled level's
# outline is solid. As for the hatches, the cycle repeats past its end.
_LEVEL_LINESTYLE_CYCLE = ("dashed", "dotted", "dashdot")

# The cross marking a best fit is drawn in its fit's colour, on the filled
# region of that same colour: a thin black outline keeps it readable there. A
# line marker has no edge of its own, so the outline is a wider black stroke
# under the line, showing as half the difference of the two widths either side.
# Both are drawn with projecting caps, which lengthen a line by half its width
# at each end: the stroke then passes the tips of the cross by as much as it
# passes its sides, and the outline closes around them.
_BEST_FIT_LINEWIDTH = 1.5
_BEST_FIT_CAPSTYLE = "projecting"
_BEST_FIT_OUTLINE = [
    patheffects.withStroke(
        linewidth=_BEST_FIT_LINEWIDTH + 1.0,
        foreground="black",
        capstyle=_BEST_FIT_CAPSTYLE,
    )
]


def _plot_heatmap(
    matrix: Any,
    coeff_names: Sequence[str],
    source_names: Sequence[str],
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "Blues",
    mask_zeros: bool = True,
    value_fmt: str = "{:.1f}",
    aspect: str = "auto",
    colorbar: bool = False,
    title: str | None = None,
) -> Figure:
    """Render a (n_coeffs, n_sources) matrix as a heatmap and save to PDF.

    Parameters
    ----------
    matrix : array-like, shape (n_coeffs, n_sources)
    coeff_names : list of str
    source_names : list of str
        Row and column labels, drawn as given: the callers have already
        turned names into labels.
    vmin, vmax : float, optional
        Colour scale limits passed to imshow.
    cmap : str, optional
        Colormap name. The default suits a matrix of one sign; a matrix that
        spans zero wants a diverging one.
    mask_zeros : bool, optional
        Whether an exactly zero cell is left blank. True where a zero means
        "this source does not enter" (the default), False where zero is a
        value like any other. Cells that are not finite are always blank —
        they are the absence of a number, whatever the matrix means.
    value_fmt : str, optional
        Format string for the per-cell annotation.
    aspect : str, optional
        imshow aspect. ``"equal"`` keeps cells square, which a square matrix
        wants and a (coeffs x sources) one does not.
    colorbar : bool, optional
        Whether to draw the colour scale alongside.
    title : str, optional
        Heading for the plot, drawn above the column labels. Passed to
        matplotlib verbatim, so it may be raw LaTeX.
    """
    set_plot_style()

    matrix = np.array(matrix, dtype=float)
    n_coeffs, n_sources = matrix.shape

    fig_w = max(6, n_sources * 0.7)
    fig_h = max(3, n_coeffs * 0.45)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xticks(range(n_sources))
    ax.set_xticklabels(source_names, rotation=90, fontsize=14)
    if title is not None:
        ax.set_xlabel(title, fontsize=18, labelpad=12)

    ax.set_yticks(range(n_coeffs))
    ax.set_yticklabels(coeff_names, fontsize=14)

    masked = np.ma.masked_invalid(matrix)
    if mask_zeros:
        masked = np.ma.masked_equal(masked, 0.0)

    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("black", 0.7)
    im = ax.imshow(masked, aspect=aspect, cmap=cmap_obj, vmin=vmin, vmax=vmax)
    if colorbar:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(-0.5, n_sources, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_coeffs, 1), minor=True)
    ax.grid(which="minor", color="gray", linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)

    blank = np.ma.getmaskarray(masked)
    for i in range(n_coeffs):
        for j in range(n_sources):
            if blank[i, j]:
                continue
            val = matrix[i, j]
            red, green, blue, _ = im.cmap(im.norm(val))
            luminance = 0.299 * red + 0.587 * green + 0.114 * blue
            color = "white" if luminance < 0.5 else "black"
            ax.text(
                j,
                i,
                value_fmt.format(val),
                ha="center",
                va="center",
                fontsize=10,
                color=color,
            )

    return fig


@figuregen
def plot_chi2_scan(
    individual_chi2_scans: Sequence, latex_label: Callable
) -> Iterator[tuple[Figure, str]]:
    """Plot the 1D chi2 scan for each free coefficient.

    Yields one ``(figure, coeff_name)`` per scanned coefficient, with the
    coefficient value on the x axis and chi2 on the y axis.

    Parameters
    ----------
    individual_chi2_scans : list[dict]
        Each entry maps ``{coeff_name: {"points": [...], "chi2": [...]}}``.
    latex_label : Callable[[str], str]
        Writes a name in LaTeX (the ``latex_label`` resource).
    """
    set_plot_style()

    results = {k: v for d in individual_chi2_scans for k, v in d.items()}
    for name, data in results.items():
        label = latex_label(name)
        fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        ax.plot(data["points"], data["chi2"], "-o", color="C0", markersize=4)
        ax.set_xlabel(label)
        ax.set_ylabel(r"$\chi^2$")
        ax.grid(alpha=0.3)
        yield fig, name


@figure
def plot_fisher_diagonals_heatmap(
    fisher_diagonals_normalised: pd.DataFrame,
    cmap: str = "Blues",
    value_fmt: str = "{:.1f}",
    colorbar: bool = False,
) -> Figure:
    """Plot the Fisher diagonals matrix as a heatmap.

    Parameters
    ----------
    fisher_diagonals_normalised : pd.DataFrame
        Index = coeff_names, columns = source_names.
    cmap : str, optional
        Colormap. Sequential by default: the values are percentage shares, so
        they run one way from zero and a diverging map would invent a midpoint.
    value_fmt : str, optional
        Format of the per-cell annotation, in percent.
    colorbar : bool, optional
        Whether to draw the colour scale alongside. Off by default: rows sum to
        100%, so the annotations already say what a cell is worth.
    """
    fd = fisher_diagonals_normalised
    return _plot_heatmap(
        fd.values * 100,
        fd.index.tolist(),
        fd.columns.tolist(),
        vmin=0,
        vmax=100,
        cmap=cmap,
        value_fmt=value_fmt,
        colorbar=colorbar,
    )


@figure
def plot_pca_components_heatmap(
    pca_components: pd.DataFrame,
    cmap: str = "RdBu_r",
    value_fmt: str = "{:.2f}",
    colorbar: bool = True,
) -> Figure:
    """Plot the principal-direction weights as a heatmap.

    Reading it: a column is one principal direction, and the coloured cells say
    which coefficients it is made of. The leftmost columns are the directions
    the data pin down; the rightmost are the flat ones, and the coefficients
    lit up there are the combinations the fit cannot resolve.

    Parameters
    ----------
    pca_components : pd.DataFrame
        Index = coeff_names, columns = PC1..PCn.
    cmap : str, optional
        Colormap. Diverging by default: eigenvector components run either way
        about zero, and the relative sign of two entries is what says whether a
        direction is a sum or a difference of them.
    value_fmt : str, optional
        Format of the per-cell annotation.
    colorbar : bool, optional
        Whether to draw the colour scale alongside.
    """
    comps = pca_components
    return _plot_heatmap(
        comps.values,
        comps.index.tolist(),
        comps.columns.tolist(),
        vmin=-1,
        vmax=1,
        mask_zeros=False,
        cmap=cmap,
        value_fmt=value_fmt,
        colorbar=colorbar,
    )


@figure
def plot_pca_spectrum(pca: PCA, latex_label: Callable) -> Figure:
    """Plot the eigenvalue spectrum, with the flat-direction threshold marked.

    The one picture of the whole analysis: bars falling below the dashed line
    are the directions the data do not constrain.

    Parameters
    ----------
    pca : smefit.pca.PCA
    latex_label : Callable[[str], str]
        Writes a name in LaTeX (the ``latex_label`` resource).
    """
    set_plot_style()

    ratios = np.array(pca.eigenvalue_ratios, dtype=float)
    index = np.arange(1, pca.n_components + 1)
    flat = np.array(pca.flat_mask)

    # A log axis has no zero to grow the bars from, so the bottom of the axis
    # plays that role: every bar starts on it, and its length is how many
    # decades the direction stands above it. That floor follows the spectrum
    # rather than the threshold — the threshold is far below any physical scale
    # by design, and anchoring the axis to it would spend a dozen empty decades
    # on a plot whose bars all sit at the top. Only when something is actually
    # flagged flat does the floor drop below it, so that the dashed line and the
    # bars it condemns are in view together.
    positive = ratios[ratios > 0]
    lowest = positive.min() if positive.size else pca.threshold
    if flat.any():
        lowest = min(lowest, pca.threshold)
    floor = lowest / 10
    shown = np.clip(ratios, floor, None)
    heights = shown - floor

    fig, ax = plt.subplots(figsize=(max(6, pca.n_components * 0.4), 5))
    ax.set_axisbelow(True)
    ax.bar(
        index[~flat],
        heights[~flat],
        bottom=floor,
        width=0.7,
        color="C0",
        label="constrained",
    )
    if flat.any():
        ax.bar(
            index[flat],
            heights[flat],
            bottom=floor,
            width=0.7,
            color="C3",
            label="flat",
        )
        # A direction with no curvature at all sits on the floor, leaving a bar
        # of zero length; mark it with a downward triangle just above the
        # baseline so it is still read as present and off the bottom of the
        # scale.
        off_scale = flat & (ratios <= floor)
        if off_scale.any():
            ax.scatter(
                index[off_scale],
                np.full(int(off_scale.sum()), floor * 2.0),
                s=60,
                color="C3",
                marker="v",
                zorder=3,
            )
    # Below the bottom of the view when nothing is flat, which is the right
    # reading: there is then no direction for the threshold to separate.
    ax.axhline(pca.threshold, color="black", linestyle="--", linewidth=1)

    ax.set_yscale("log")
    # exactly the floor, so the bars sit on the bottom axis rather than hanging
    # above it
    ax.set_ylim(floor, 2.0)
    ax.set_xticks(index)
    ax.set_xticklabels(
        [latex_label(name) for name in pca.component_names], rotation=90, fontsize=12
    )
    ax.set_ylabel(r"$\lambda_i / \lambda_{\rm max}$", fontsize=16)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=12)
    fig.tight_layout()
    return fig


@figure
def plot_posterior_correlations(
    fit: FitNode,
    latex_label: Callable,
    params_to_plot: Sequence | str | None = None,
    cmap: str = "RdBu_r",
    value_fmt: str = "{:.2f}",
    colorbar: bool = True,
) -> Figure:
    """Plot the posterior correlations of one fit's free coefficients.

    Takes a single ``fit``, so a runcard listing several under ``fits:`` gets
    one heatmap per fit, each headed with the fit it is drawn from.

    Parameters
    ----------
    fit : smefit.fit_result.Fit
        A previously run fit, loaded from disk.
    latex_label : Callable[[str], str]
        Writes a name in LaTeX (the ``latex_label`` resource).
    params_to_plot : list of str, optional
        Restrict the heatmap to these coefficients, in this order.
        All of them by default.
    cmap : str, optional
        Colormap. Diverging by default, as correlations run either way about
        zero; a sequential one misreads anti-correlation as "little".
    value_fmt : str, optional
        Format of the per-cell annotation. Widen it to read small
        correlations, or pass a format that renders nothing to drop the
        numbers on a matrix too large to label.
    colorbar : bool, optional
        Whether to draw the colour scale alongside.

    Raises
    ------
    ValueError
        If the fit was run one coefficient at a time: its coefficients were
        never sampled together, so there is no joint posterior to correlate.
    """
    if fit.individual_fit:
        raise ValueError(
            f"Fit '{fit.fit_name}' was run one coefficient at a time, so its "
            "coefficients were never sampled together and there is no joint "
            "posterior to correlate."
        )

    assert isinstance(fit.fit_results, FitResult)
    corr = fit.fit_results.correlations
    selected = select_params(corr.index, params_to_plot, context=fit.fit_name)
    corr = corr.loc[selected, selected]
    labels = [latex_label(name) for name in selected]
    return _plot_heatmap(
        corr.values,
        labels,
        labels,
        vmin=-1,
        vmax=1,
        mask_zeros=False,
        aspect="equal",
        cmap=cmap,
        value_fmt=value_fmt,
        colorbar=colorbar,
        title=fit.plot_label,
    )


def _posterior_histograms(
    fits: Sequence[Fit],
    latex_label: Callable[[str], str],
    params_to_plot: Sequence[str] | str | None,
    n_bins: int,
    shared_bins: bool,
    n_cols: int,
    show_best_fit: bool,
) -> Figure:
    """The shared core of :func:`plot_posterior_histograms` and
    :func:`plot_posterior_histograms_comparison`.

    One panel per coefficient, on a grid ``n_cols`` wide, every fit drawn in
    its own colour on every panel it has samples for. With ``show_best_fit``
    its stored best-fit value is marked on those same panels, a dashed line in
    the fit's colour.
    """
    set_plot_style()

    if not fits:
        raise ValueError("fits is empty: list at least one fit under 'fits:'.")

    per_fit = []
    for fit in fits:
        samples = fit.fit_results.samples
        if not samples:
            raise ValueError(
                f"The fit '{fit.fit_name}' stored no posterior samples, so it "
                "has no posterior to plot."
            )
        # fixed coefficients are stored too, as one constant repeated
        fixed = set(fit.fixed_coefficients)
        per_fit.append(
            {
                name: np.asarray(values, dtype=float)
                for name, values in samples.items()
                if name not in fixed
            }
        )

    # union, in order of first appearance; selected once on it, since
    # params_to_plot is global and fits need not share coefficients
    names = list(dict.fromkeys(name for samples in per_fit for name in samples))
    context = ", ".join(fit.fit_name for fit in fits)
    selected = select_params(names, params_to_plot, context=context)

    n_cols = max(1, min(int(n_cols), len(selected)))
    n_rows = -(-len(selected) // n_cols)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.5 * n_cols, 3.5 * n_rows),
        layout="constrained",
        squeeze=False,
    )
    axes = axes.ravel()
    for ax in axes[len(selected) :]:
        ax.set_visible(False)

    colors = [f"C{i}" for i in range(len(fits))]
    # the value each fit marks, read as its samples are: for a one-at-a-time
    # fit, each coefficient's own best fit; empty when none is to be marked
    best_fits = [
        dict(fit.fit_results.best_fit_point) if show_best_fit else {} for fit in fits
    ]
    for ax, name in zip(axes, selected):
        drawn = [
            (samples[name], color)
            for samples, color in zip(per_fit, colors)
            if name in samples
        ]
        if shared_bins:
            lowest = min(values.min() for values, _ in drawn)
            highest = max(values.max() for values, _ in drawn)
            shared_edges = np.linspace(lowest, highest, int(n_bins) + 1)

        for values, color in drawn:
            if np.ptp(values) == 0:
                # a point mass has no width to bin
                ax.axvline(values[0], color=color, linewidth=1.5)
                continue
            edges = shared_edges if shared_bins else int(n_bins)
            ax.hist(values, bins=edges, density=True, color=color, alpha=0.3)
            ax.hist(
                values,
                bins=edges,
                density=True,
                histtype="step",
                color=color,
                linewidth=1.5,
            )

        # after the histograms, so the lines sit above every fit's bars; dashed,
        # to stay apart from the solid line of a point mass
        for samples, best, color in zip(per_fit, best_fits, colors):
            if name in samples and name in best:
                ax.axvline(float(best[name]), color=color, ls="dashed", lw=1.5)

        ax.set_xlabel(latex_label(name))
        # few ticks: at the report font size, more run into the next panel's
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        # the height of a normalised density has no meaning of its own to read
        ax.set_yticks([])
        ax.set_ylim(bottom=0)

    handles: list[Any] = [
        Patch(facecolor=color, edgecolor=color, alpha=0.5, label=fit.plot_label)
        for color, fit in zip(colors, fits)
    ]
    if show_best_fit:
        # in grey, as on the contours: the line means the same for every fit,
        # and each one is drawn in its fit's colour
        handles.append(
            Line2D(
                [], [], color="grey", ls="dashed", lw=1.5, label=r"$\mathrm{Best\ fit}$"
            )
        )
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncols=min(len(handles), 4),
        frameon=False,
    )
    return fig


@figure
def plot_posterior_histograms(
    fit: FitNode,
    latex_label: Callable,
    params_to_plot: Sequence | str | None = None,
    n_bins: int = 30,
    n_cols: int = 4,
    show_best_fit: bool = False,
) -> Figure:
    """Plot the marginal posterior of every coefficient of one fit.

    One panel per coefficient, on a grid ``n_cols`` wide. The histograms are
    normalised densities.

    Free and ``expr``-constrained coefficients both get a panel: a constrained
    one has a posterior of its own, induced by the free ones it depends on.
    Coefficients fixed to a ``value`` do not, and are left out.

    Fits run one coefficient at a time are fine here: their marginals are what
    each individual fit sampled.

    Parameters
    ----------
    fit : smefit.fit_result.Fit
        A previously run fit, loaded from disk.
    latex_label : Callable[[str], str]
        Writes a name in LaTeX (the ``latex_label`` resource).
    params_to_plot : list of str, optional
        Restrict the panels to these coefficients, in this order. All the free
        and constrained coefficients by default.
    n_bins : int, optional
        Number of histogram bins.
    n_cols : int, optional
        Panels per row.
    show_best_fit : bool, optional
        Mark the fit's best-fit value with a dashed line in its colour, off by
        default. It is the point the fit stored: the minimum of the chi2 for
        an analytic or Hessian fit, the best sample for a sampler, and for a
        fit run one coefficient at a time the best fit of each coefficient's
        own fit. It maximises the likelihood, not the 1D marginal drawn, so it
        need not sit at the peak of the histogram.

    Raises
    ------
    ValueError
        If the fit stored no samples, or ``params_to_plot`` selects nothing it
        has.
    """
    return _posterior_histograms(
        [fit], latex_label, params_to_plot, n_bins, False, n_cols, show_best_fit
    )


@figure
def plot_posterior_histograms_comparison(
    fits: Sequence,
    latex_label: Callable,
    params_to_plot: Sequence | str | None = None,
    n_bins: int = 30,
    shared_bins: bool = False,
    n_cols: int = 4,
    show_best_fit: bool = False,
) -> Figure:
    """Overlay the marginal posteriors of several fits, one panel per coefficient.

    One figure for the whole ``fits`` list, every fit in its own colour and
    legend-labelled with the ``label`` of its ``fits`` entry (its name
    otherwise). The panels are the union of the fits' coefficients, in order of
    first appearance; one a fit did not sample just has no histogram from it,
    nor best-fit line.
    The histograms are normalised, so fits with different numbers of samples
    compare directly, and a one-at-a-time fit overlays a joint one.

    The other parameters are those of :func:`plot_posterior_histograms`.

    Parameters
    ----------
    fits : list of smefit.fit_result.Fit
        Previously run fits, loaded from disk.
    shared_bins : bool, optional
        Whether every fit on a panel uses the same bins, spanning all of them,
        so their bars line up. Off by default: each fit is binned over its own
        range, so a posterior much narrower than the others on its panel still
        gets ``n_bins`` bars rather than the few that fall inside it.

    Raises
    ------
    ValueError
        If ``fits`` is empty, or for any reason
        :func:`plot_posterior_histograms` raises.
    """
    return _posterior_histograms(
        fits,
        latex_label,
        params_to_plot,
        n_bins,
        shared_bins,
        n_cols,
        show_best_fit,
    )


def _scale_label(label: str, exponent: int) -> str:
    """*label* with the power of ten its row is multiplied by, if any, in front."""
    if exponent == 0:
        return label
    power = "10" if exponent == 1 else f"10^{{{exponent}}}"
    return rf"${power}$ {label}"


def _coefficient_bounds(
    fits: Sequence[Fit],
    latex_label: Callable[[str], str],
    params_to_plot: Sequence[str] | str | None,
    bounds_levels: float | Sequence[float] | None,
    interval_types: str | Sequence[str] | None,
    x_log: bool,
    lin_thr: float,
    x_min: float | None,
    x_max: float | None,
    rescale_bounds: bool,
    show_best_fit: bool,
) -> Iterator[tuple[Figure, str]]:
    """The shared core of :func:`plot_coefficient_bounds` and
    :func:`plot_coefficient_bounds_comparison`.

    One figure per interval type, yielded as ``(figure, interval_type)`` so
    each is saved under its own suffix. One row per coefficient, top to
    bottom; every fit on its own offset within the row, one colour each; every
    level as a bar of its own width, the widest interval thinnest so the
    narrower ones read on top of it. With ``show_best_fit`` each fit's stored
    best-fit value is marked on its own offset of every row it has bars on, a
    dot in its colour.

    With ``rescale_bounds`` a row reaching much less far from zero than the
    furthest-reaching one is multiplied by a power of ten, written in its
    label, so bounds decades apart are all readable on the one linear axis
    (:func:`rescale_exponents`).
    """
    if not fits:
        raise ValueError("fits is empty: list at least one fit under 'fits:'.")
    bounds_levels, interval_types = bounds_settings(bounds_levels, interval_types)
    # widest first: drawn first and thinnest, under the narrower ones
    levels = sorted(set(bounds_levels), reverse=True)

    # the union over the fits, in order of first appearance: a coefficient one
    # fit did not sample is a gap in its row, not an error. Chosen before any
    # bound is computed, so the coefficients left out cost nothing.
    names = list(dict.fromkeys(name for fit in fits for name in fit.bounded_parameters))
    context = ", ".join(fit.fit_name for fit in fits)
    names = select_params(names, params_to_plot, context=context)

    # the value each fit marks, on the rows it has bars on: for a one-at-a-time
    # fit, each coefficient's own best fit; empty when none is to be marked.
    # It does not depend on the interval type
    best_fits: list[dict[str, float]] = []
    for fit in fits:
        best_point = fit.fit_results.best_fit_point if show_best_fit else {}
        bounded = set(fit.bounded_parameters)
        best_fits.append(
            {
                name: float(best_point[name])
                for name in names
                if name in bounded and name in best_point
            }
        )

    for interval_type in interval_types:
        bounds = [
            {
                level: fit.confidence_bounds(level, interval_type, params=names)
                for level in levels
            }
            for fit in fits
        ]

        set_plot_style()
        fig, ax = plt.subplots(
            figsize=(10, max(3.0, len(names) * (0.5 + 0.2 * len(fits))))
        )

        rows = np.arange(len(names))[::-1]
        # the fits of one row fill at most 60% of it, so the gap between two
        # coefficients stays wider than the gap between two fits of the same one
        spread = 0.6 * (len(fits) - 1) / len(fits)
        shifts = np.linspace(spread / 2, -spread / 2, len(fits))
        widths = np.linspace(1.0, 4.0, len(levels)) if len(levels) > 1 else [2.0]

        # one power of ten per row, from everything drawn on it: its fits and
        # levels share the factor, so they stay comparable within the row, and
        # a marked best fit outside its bars counts too, or it could be scaled
        # off the axis. A
        # symmetric log axis already answers bounds decades apart, and the two
        # are not combined.
        exponents = [0] * len(names)
        if rescale_bounds and not x_log:
            exponents = rescale_exponents(
                max(
                    itertools.chain(
                        (
                            abs(edge)
                            for per_fit in bounds
                            for per_level in per_fit.values()
                            for piece in per_level.get(name, [])
                            for edge in piece
                        ),
                        (abs(best[name]) for best in best_fits if name in best),
                    ),
                    default=0.0,
                )
                for name in names
            )

        for fit_idx, per_fit in enumerate(bounds):
            color = f"C{fit_idx}"
            for row, name, exponent in zip(rows, names, exponents):
                y = row + shifts[fit_idx]
                factor = 10.0**exponent
                for level, width in zip(levels, widths):
                    # every piece of the region on the same row: a multimodal
                    # posterior is drawn as the disjoint intervals it has
                    for low, high in per_fit[level].get(name, []):
                        ax.hlines(y, low * factor, high * factor, color=color, lw=width)
                if name in best_fits[fit_idx]:
                    # above the bars, wider than the thickest, so it reads on
                    # the bar of its own colour with no outline
                    ax.plot(
                        best_fits[fit_idx][name] * factor,
                        y,
                        ls="none",
                        marker="o",
                        ms=7,
                        zorder=3,
                        color=color,
                    )

        ax.axvline(0.0, ls="dashed", color="black", alpha=0.7)
        ax.set_yticks(
            rows,
            [
                _scale_label(latex_label(name), exponent)
                for name, exponent in zip(names, exponents)
            ],
        )
        ax.set_ylim(-0.75, len(names) - 0.25)
        if x_log:
            # bounds run either side of zero, which a plain log scale cannot show
            ax.set_xscale("symlog", linthresh=lin_thr)
        ax.set_xlim(x_min, x_max)
        ax.grid(True, which="both", ls="dashed", axis="x", lw=0.5)
        ax.set_xlabel(r"$c_i/\Lambda^2\ ({\rm TeV}^{-2})$", fontsize=20)

        handles = [Line2D([], [], color=f"C{i}", lw=3) for i in range(len(fits))]
        labels = [fit.plot_label for fit in fits]
        handles.append(Line2D([], [], color="black", ls="dashed", alpha=0.7))
        labels.append(r"$\mathrm{SM}$")
        for level, width in zip(levels, widths):
            handles.append(Line2D([], [], color="grey", lw=width))
            labels.append(
                rf"${level:.10g}\%\ \mathrm{{CL}}\ (\mathrm{{{interval_type.upper()}}})$"
            )
        if show_best_fit:
            # in grey, like the levels: the dot means the same for every fit,
            # and each one is drawn in its fit's colour
            handles.append(Line2D([], [], ls="none", marker="o", ms=7, color="grey"))
            labels.append(r"$\mathrm{Best\ fit}$")
        ax.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0, 1.02, 1.0, 0.05),
            frameon=False,
            fontsize=14,
            ncol=2,
        )
        yield fig, interval_type


@figuregen
def plot_coefficient_bounds(
    fit: FitNode,
    latex_label: Callable,
    params_to_plot: Sequence | str | None = None,
    bounds_levels: int | float | Sequence | None = None,
    interval_types: str | Sequence | None = None,
    x_log: bool = False,
    lin_thr: int | float = 1e-2,
    x_min: int | float | None = None,
    x_max: int | float | None = None,
    rescale_bounds: bool = True,
    show_best_fit: bool = False,
) -> Iterator[tuple[Figure, str]]:
    """Plot the confidence bounds of one fit, one coefficient per row.

    Parameters
    ----------
    fit : smefit.fit_result.Fit
        A previously run fit, loaded from disk.
    latex_label : Callable[[str], str]
        Writes a name in LaTeX (the ``latex_label`` resource).
    params_to_plot : list of str, optional
        Restrict the rows to these coefficients, in this order, top to bottom.
        All of them by default.
    bounds_levels : float or list of float, optional
        The confidence levels drawn, in percent, 68 and 95 by default — the
        same key the bounds tables read. Each is a bar of its own width, the
        widest interval thinnest.
    interval_types : str or list of str, optional
        The credible intervals drawn, among those
        :meth:`Fit.confidence_bounds` accepts: ``eti`` (the default) or
        ``hdi`` — the same key the bounds tables read, so a report quoting
        both shows the same intervals. One figure per type, each yielded
        with the type as its suffix. A region in several pieces is drawn as
        all of them.
    x_log : bool, optional
        Draw the x-axis on a symmetric log scale, off by default.
    lin_thr : float, optional
        Half-width of the linear region of that scale, ``1e-2`` by default.
        Ignored unless ``x_log``.
    x_min, x_max : float, optional
        Axis limits, chosen from the intervals drawn by default.
    rescale_bounds : bool, optional
        Multiply a row reaching much less far from zero than the
        furthest-reaching one by a power of ten, written in front of its label
        as ``10^2 c``, so that bounds decades apart are all readable on the one
        linear axis. What counts is the largest absolute edge of a row, not the
        width of its intervals: a tight interval far from zero is left alone.
        One factor per row, shared by every fit and level drawn on it, a shown
        best fit included, which also counts in how far the row reaches; rows
        within a decade of the furthest-reaching one are left as they are. On
        by default, and ignored with ``x_log``.
    show_best_fit : bool, optional
        Mark the fit's best-fit value with a dot in its colour on its bars,
        off by default. It is the point the fit stored: the minimum of the
        chi2 for an analytic or Hessian fit, the best sample for a sampler,
        and for a fit run one coefficient at a time the best fit of each
        coefficient's own fit. It maximises the likelihood, not the 1D
        marginal the intervals come from, so it need not sit at their centre,
        nor even inside them.

    """
    return _coefficient_bounds(
        [fit],
        latex_label,
        params_to_plot,
        bounds_levels,
        interval_types,
        x_log,
        lin_thr,
        x_min,
        x_max,
        rescale_bounds,
        show_best_fit,
    )


@figuregen
def plot_coefficient_bounds_comparison(
    fits: Sequence,
    latex_label: Callable,
    params_to_plot: Sequence | str | None = None,
    bounds_levels: int | float | Sequence | None = None,
    interval_types: str | Sequence | None = None,
    x_log: bool = False,
    lin_thr: int | float = 1e-2,
    x_min: int | float | None = None,
    x_max: int | float | None = None,
    rescale_bounds: bool = True,
    show_best_fit: bool = False,
) -> Iterator[tuple[Figure, str]]:
    """Overlay the confidence bounds of several fits, one coefficient per row.

    One figure for the whole ``fits`` list, every fit on its own offset within
    a row and legend-labelled with the ``label`` of its ``fits`` entry (its
    name otherwise). The rows are the union of the fits' coefficients; one a
    fit did not sample is a gap for that fit, best-fit dot included. The parameters are those of
    :func:`plot_coefficient_bounds`.

    Raises
    ------
    ValueError
        If ``fits`` is empty, or for any reason :func:`plot_coefficient_bounds`
        raises.
    """
    return _coefficient_bounds(
        fits,
        latex_label,
        params_to_plot,
        bounds_levels,
        interval_types,
        x_log,
        lin_thr,
        x_min,
        x_max,
        rescale_bounds,
        show_best_fit,
    )


def _reach_from_pieces(pieces: Sequence[tuple[float, float]]) -> float:
    """The mass reach, in TeV, of one coefficient's credible region.

    ``pieces`` are the ``(low, high)`` intervals on :math:`c_i/\\Lambda^2`, in
    :math:`\\mathrm{TeV}^{-2}`, that :meth:`Fit.confidence_bounds` returns. The
    reach is :math:`1/\\sqrt{\\delta c}`, :math:`\\delta c` the half-width of
    the region from its lowest edge to its highest: a measure of sensitivity,
    meaningful whether or not the region contains zero. A region in several
    pieces counts the gaps between them as part of its width. NaN when there
    is no region, or it has no width (a coefficient held at one value).
    """
    if not pieces:
        return np.nan
    half_width = (max(high for _, high in pieces) - min(low for low, _ in pieces)) / 2
    if not half_width > 0:
        return np.nan
    return 1.0 / np.sqrt(half_width)


def _mass_reach(
    fits: Sequence[Fit],
    latex_label: Callable[[str], str],
    params_to_plot: Sequence[str] | str | None,
    bounds_levels: float | Sequence[float] | None,
    interval_types: str | Sequence[str] | None,
    y_log: bool,
    y_min: float | None,
    y_max: float | None,
) -> Iterator[tuple[Figure, str]]:
    """The shared core of :func:`plot_mass_reach` and
    :func:`plot_mass_reach_comparison`.

    One figure per interval type, yielded as ``(figure, interval_type)``. One
    group of bars per coefficient, left to right; every fit a bar of its own
    colour within the group; every level drawn over the same bar, the
    narrowest interval (the highest reach) faintest underneath, so each wider
    one reads as a solid bar on top of it.
    """
    if not fits:
        raise ValueError("fits is empty: list at least one fit under 'fits:'.")
    bounds_levels, interval_types = bounds_settings(bounds_levels, interval_types)
    # narrowest first: tallest bar, drawn first and faintest, under the others
    levels = sorted(set(bounds_levels))

    names = list(dict.fromkeys(name for fit in fits for name in fit.bounded_parameters))
    context = ", ".join(fit.fit_name for fit in fits)
    names = select_params(names, params_to_plot, context=context)

    alphas = np.linspace(0.35, 1.0, len(levels)) if len(levels) > 1 else [1.0]
    # the fits of one group fill 80% of it, leaving a gap between coefficients
    bar_width = 0.8 / len(fits)
    shifts = (np.arange(len(fits)) - (len(fits) - 1) / 2) * bar_width
    cols = np.arange(len(names))

    for interval_type in interval_types:
        set_plot_style()
        fig, ax = plt.subplots(
            figsize=(max(6.0, len(names) * (0.4 + 0.25 * len(fits))), 5.0)
        )

        drawn_reach = []
        for fit_idx, fit in enumerate(fits):
            color = f"C{fit_idx}"
            for level, alpha in zip(levels, alphas):
                bounds = fit.confidence_bounds(level, interval_type, params=names)
                reach = np.array(
                    [_reach_from_pieces(bounds.get(name, [])) for name in names]
                )
                drawn = np.isfinite(reach)
                drawn_reach.extend(reach[drawn])
                ax.bar(
                    cols[drawn] + shifts[fit_idx],
                    reach[drawn],
                    width=bar_width,
                    color=color,
                    alpha=alpha,
                    edgecolor=color,
                    linewidth=0.5,
                )

        ax.set_xticks(cols, [latex_label(name) for name in names], rotation=90)
        ax.set_xlim(-0.6, len(names) - 0.4)
        bottom = y_min
        if y_log:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FormatStrFormatter(r"$%g$"))
            ax.yaxis.set_minor_formatter(FormatStrFormatter(""))
            # a bar on a log scale has no zero to start from: autoscaling would
            # cut it at the shortest one, so it starts a power of ten below
            # instead (the 0.5 factor keeps bars on or near a power of ten visible)
            if bottom is None and drawn_reach:
                bottom = 10.0 ** np.floor(np.log10(min(drawn_reach) * 0.5))
        ax.set_ylim(bottom, y_max)
        ax.grid(True, which="both", ls="dashed", axis="y", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_ylabel(r"$\Lambda/\sqrt{|c_i|}\ ({\rm TeV})$", fontsize=20)

        handles = [Patch(color=f"C{i}") for i in range(len(fits))]
        labels = [fit.plot_label for fit in fits]
        for level, alpha in zip(levels, alphas):
            handles.append(Patch(color="grey", alpha=alpha))
            labels.append(
                rf"${level:.10g}\%\ \mathrm{{CL}}\ (\mathrm{{{interval_type.upper()}}})$"
            )
        ax.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0, 1.02, 1.0, 0.05),
            frameon=False,
            fontsize=14,
            ncol=2,
        )
        fig.tight_layout()
        yield fig, interval_type


@figuregen
def plot_mass_reach(
    fit: FitNode,
    latex_label: Callable,
    params_to_plot: Sequence | str | None = None,
    bounds_levels: int | float | Sequence | None = None,
    interval_types: str | Sequence | None = None,
    y_log: bool = True,
    y_min: int | float | None = None,
    y_max: int | float | None = None,
) -> Iterator[tuple[Figure, str]]:
    """Plot the mass reach :math:`\\Lambda/\\sqrt{|c_i|}` of one fit, one bar
    per coefficient.

    The reach is :math:`1/\\sqrt{\\delta c_i}`, in TeV, with
    :math:`\\delta c_i` the half-width of the credible region on
    :math:`c_i/\\Lambda^2` (:math:`\\mathrm{TeV}^{-2}`), from its lowest edge
    to its highest. A half-width measures how tightly the data constrain the
    coefficient, so the reach does not depend on where the region is centred,
    and stays defined when it excludes zero. A coefficient with no region
    (no samples), or one of no width, has no bar.

    Parameters
    ----------
    fit : smefit.fit_result.Fit
        A previously run fit, loaded from disk.
    latex_label : Callable[[str], str]
        Writes a name in LaTeX (the ``latex_label`` resource).
    params_to_plot : list of str, optional
        Restrict the bars to these coefficients, in this order, left to right.
        All of them by default.
    bounds_levels : float or list of float, optional
        The confidence levels drawn, in percent, 68 and 95 by default — the
        same key the bounds plots and tables read. All are drawn over the same
        bar: the narrowest interval, hence the highest reach, faintest.
    interval_types : str or list of str, optional
        ``eti`` (the default) and/or ``hdi``, as for
        :func:`plot_coefficient_bounds`. One figure per type, each yielded
        with the type as its suffix.
    y_log : bool, optional
        Draw the reach on a log scale, the default: reaches typically span
        from below 1 to tens of TeV.
    y_min, y_max : float, optional
        Axis limits, chosen from the bars drawn by default; on a log scale
        the lower one is the power of ten below the shortest bar, so every
        bar is seen from its base.

    """
    return _mass_reach(
        [fit],
        latex_label,
        params_to_plot,
        bounds_levels,
        interval_types,
        y_log,
        y_min,
        y_max,
    )


@figuregen
def plot_mass_reach_comparison(
    fits: Sequence,
    latex_label: Callable,
    params_to_plot: Sequence | str | None = None,
    bounds_levels: int | float | Sequence | None = None,
    interval_types: str | Sequence | None = None,
    y_log: bool = True,
    y_min: int | float | None = None,
    y_max: int | float | None = None,
) -> Iterator[tuple[Figure, str]]:
    """Compare the mass reach of several fits, one group of bars per
    coefficient.

    One figure for the whole ``fits`` list, every fit a bar of its own colour
    within each group, legend-labelled with the ``label`` of its ``fits``
    entry (its name otherwise). The groups are the union of the fits'
    coefficients; one a fit did not sample has no bar from it. The reach and
    the parameters are those of :func:`plot_mass_reach`.

    Raises
    ------
    ValueError
        If ``fits`` is empty, or for any reason :func:`plot_mass_reach` raises.
    """
    return _mass_reach(
        fits,
        latex_label,
        params_to_plot,
        bounds_levels,
        interval_types,
        y_log,
        y_min,
        y_max,
    )


# The circles a spider plot draws by default, as ratios of a width to the
# baseline's (no improvement, 1, is the outer circle itself), and the markers
# handed out to the fits drawn on it, one each
_SPIDER_RADIAL_LINES = (0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8)
_SPIDER_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
# How many times the radial scale is written around the circle, evenly spaced
# from the first angle (clockwise from 12 o'clock): once would leave most spokes
# far from a number to read them against
_SPIDER_RADIAL_LABEL_ANGLES = 3
_SPIDER_RADIAL_LABEL_START = np.radians(60.0)


def _region_width(pieces: Sequence[tuple[float, float]]) -> float:
    """The total width of one coefficient's credible region.

    The sum of the widths of its pieces, so a region in several pieces counts
    only the values it holds, not the gaps between them: a two-fold degenerate
    solution is as constrained as the two intervals around it. NaN when there
    is no region, or it has no width (a coefficient held at one value).
    """
    width = sum(high - low for low, high in pieces)
    return width if width > 0 else np.nan


def _spider_spokes(
    names: Sequence[str], coefficient_class: CoefficientClass
) -> tuple[list[str], list[tuple[int, int]]]:
    """The spokes of a spider plot in drawing order, and the arcs of the ring.

    The names reordered class by class (those in no class last, with no arc),
    and each class with a spoke as an arc ``(first, last)``, the indices of
    its first and last spoke.
    """
    spokes: list[str] = []
    spans = []
    for cls, members in coefficient_class.group(names):
        if cls is not None:
            spans.append((len(spokes), len(spokes) + len(members) - 1))
        spokes.extend(members)
    return spokes, spans


def _spider(
    fits: Sequence[Fit],
    latex_label: Callable[[str], str],
    params_to_plot: Sequence[str] | str | None,
    bounds_levels: float | Sequence[float] | None,
    interval_types: str | Sequence[str] | None,
    spider_baseline: str | None,
    coefficient_class: CoefficientClass,
    spider_log: bool,
    spider_rmin: float | None,
    spider_rmax: float | None,
    spider_radial_lines: Sequence[float] | None,
    spider_title: str | None,
) -> Iterator[tuple[Figure, str]]:
    """The core of :func:`plot_spider`: one figure per level and interval type."""
    if len(fits) < 2:
        raise ValueError(
            "plot_spider compares fits to a baseline: list at least two under "
            f"'fits:', got {len(fits)}."
        )
    if spider_baseline is None:
        baseline = fits[0]
    else:
        matches = [fit for fit in fits if fit.fit_name == spider_baseline]
        if not matches:
            raise ValueError(
                f"spider_baseline '{spider_baseline}' is not among the fits: "
                f"{[fit.fit_name for fit in fits]}."
            )
        baseline = matches[0]
    others = [fit for fit in fits if fit is not baseline]

    bounds_levels, interval_types = bounds_settings(bounds_levels, interval_types)
    # a ratio needs both widths: the spokes are what every fit bounds
    names = [
        name
        for name in baseline.bounded_parameters
        if all(name in fit.bounded_parameters for fit in others)
    ]
    context = ", ".join(fit.fit_name for fit in fits)
    if not names:
        raise ValueError(f"The fits {context} bound no coefficient in common.")
    names = select_params(names, params_to_plot, context=context)
    radial_lines = sorted(
        _SPIDER_RADIAL_LINES if spider_radial_lines is None else spider_radial_lines
    )

    for interval_type in interval_types:
        for level in bounds_levels:
            regions = {
                fit.fit_name: fit.confidence_bounds(level, interval_type, params=names)
                for fit in fits
            }
            reference = {
                name: _region_width(regions[baseline.fit_name].get(name, []))
                for name in names
            }
            ratios = {
                fit.fit_name: {
                    name: _region_width(regions[fit.fit_name].get(name, []))
                    / reference[name]
                    for name in names
                }
                for fit in others
            }
            # a spoke on which some fit has no ratio would break every polygon
            undrawn = [
                name
                for name in names
                if not all(np.isfinite(ratios[fit.fit_name][name]) for fit in others)
            ]
            if undrawn:
                log.info(
                    "plot_spider: no width ratio for %s at %s%% (%s), skipping.",
                    ", ".join(undrawn),
                    f"{level:.10g}",
                    interval_type,
                )
            spokes = [name for name in names if name not in undrawn]
            if not spokes:
                raise ValueError(
                    f"plot_spider: no coefficient of {context} has a width "
                    f"ratio to draw at {level:.10g}% ({interval_type})."
                )
            spokes, spans = _spider_spokes(spokes, coefficient_class)
            values = np.array(
                [[ratios[fit.fit_name][name] for name in spokes] for fit in others]
            )
            yield (
                _spider_figure(
                    values,
                    [latex_label(name) for name in spokes],
                    [fit.plot_label for fit in others],
                    spans,
                    spider_log,
                    spider_rmin,
                    spider_rmax,
                    radial_lines,
                    spider_title,
                ),
                f"{level:.10g}_{interval_type}",
            )


def _spider_figure(
    values: np.ndarray,
    spoke_labels: Sequence[str],
    fit_labels: Sequence[str],
    spans: Sequence[tuple[int, int]],
    log_scale: bool,
    rmin: float | None,
    rmax: float | None,
    radial_lines: Sequence[float],
    title: str | None,
) -> Figure:
    """Draw the ratios ``values``: one row per fit, one column per spoke."""
    n_spokes = values.shape[1]
    # the first spoke at 12 o'clock, the others anticlockwise
    theta = np.linspace(0.0, 2 * np.pi, n_spokes, endpoint=False)
    closed_theta = np.append(theta, theta[0])
    step = 2 * np.pi / n_spokes

    if rmax is None:
        rmax = max(1.0, float(values.max()) * 1.05)
    if log_scale:
        if rmin is None:
            # the centre a power of ten below the smallest ratio, so every
            # polygon is seen from the middle (0.5: as for the mass reach bars)
            rmin = 10.0 ** np.floor(np.log10(float(values.min()) * 0.5))
        if not 0 < rmin < rmax:
            raise ValueError(
                f"A logarithmic spider plot needs 0 < spider_rmin < spider_rmax, "
                f"got {rmin} and {rmax}."
            )
    elif rmin is None:
        rmin = 0.0

    def radius(r: Any) -> np.ndarray:
        return np.log10(r) if log_scale else np.asarray(r, dtype=float)

    r_lo, r_hi = float(radius(rmin)), float(radius(rmax))

    def outside(fraction: float) -> float:
        """The radial coordinate ``fraction`` times the circle's radius away
        from the centre: beyond the circle for a fraction above 1."""
        return r_lo + (r_hi - r_lo) * fraction

    set_plot_style()
    fig = Figure(figsize=(13, 13))
    # room around the circle for the ring of labels; the saved figure is
    # cropped to what is drawn
    ax = fig.add_axes((0.15, 0.15, 0.7, 0.7), projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_ylim(r_lo, r_hi)

    for idx, row in enumerate(values):
        color = f"C{idx}"
        r = radius(np.append(row, row[0]))
        ax.plot(closed_theta, r, color=color, lw=1.5, zorder=3)
        ax.fill(closed_theta, r, color=color, alpha=0.25, zorder=2)
        ax.scatter(
            theta,
            r[:-1],
            marker=_SPIDER_MARKERS[idx % len(_SPIDER_MARKERS)],
            s=50,
            color=color,
            zorder=4,
        )

    # the circles, their values written between two spokes, a few times round
    grid = [line for line in radial_lines if rmin < line <= rmax]
    ax.set_yticks(radius(grid) if grid else [], [])
    for k in range(_SPIDER_RADIAL_LABEL_ANGLES):
        # theta runs anticlockwise: clockwise from 12 o'clock is negative. The
        # labels go half-way between the two spokes nearest the angle, clear
        # of the markers on them
        target = (
            -_SPIDER_RADIAL_LABEL_START + 2 * np.pi * k / _SPIDER_RADIAL_LABEL_ANGLES
        )
        angle = step * (np.round(target / step - 0.5) + 0.5)
        for line in grid:
            ax.text(
                angle,
                float(radius(line)),
                rf"$\mathbf{{{line:.3g}}}$",
                fontsize=12,
                ha="center",
                va="center",
                zorder=5,
            )
    ax.set_xticks(theta, [])
    ax.grid(True, color="darkgrey", lw=0.6)

    # the classes as a coloured ring around the circle (of radius 0.5 in axes
    # units), each arc reaching half-way to the neighbouring spokes; the spoke
    # labels sit on it, ring or not
    ring_inner, ring_outer = 0.53, 0.63
    for idx, (first, last) in enumerate(spans):
        ax.add_patch(
            Wedge(
                (0.5, 0.5),
                ring_outer,
                90.0 + np.degrees(step * (first - 0.5)),
                90.0 + np.degrees(step * (last + 0.5)),
                width=ring_outer - ring_inner,
                facecolor=f"C{idx}",
                alpha=0.3,
                edgecolor="none",
                transform=ax.transAxes,
                clip_on=False,
            )
        )
    label_radius = outside((ring_inner + ring_outer) / 2 / 0.5)  # its middle
    for angle, label in zip(theta, spoke_labels):
        ax.text(
            angle,
            label_radius,
            label,
            fontsize=21,
            ha="center",
            va="center",
            clip_on=False,
        )

    if title is not None:
        ax.set_title(title, fontsize=20, pad=95)

    handles = [
        Line2D(
            [],
            [],
            color=f"C{i}",
            lw=3,
            marker=_SPIDER_MARKERS[i % len(_SPIDER_MARKERS)],
            markersize=10,
        )
        for i in range(len(fit_labels))
    ]
    ax.legend(
        handles,
        fit_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        frameon=False,
        fontsize=18,
        ncol=min(4, len(handles)),
    )
    return fig


@figuregen
def plot_spider(
    fits: Sequence,
    latex_label: Callable,
    coefficient_class: CoefficientClass,
    params_to_plot: Sequence | str | None = None,
    bounds_levels: int | float | Sequence | None = None,
    interval_types: str | Sequence | None = None,
    spider_baseline: str | None = None,
    spider_log: bool = True,
    spider_rmin: int | float | None = None,
    spider_rmax: int | float | None = None,
    spider_radial_lines: Sequence | None = None,
    spider_title: str | None = None,
) -> Iterator[tuple[Figure, str]]:
    """Spider plot of how much each fit shrinks the bounds of a baseline fit.

    One spoke per coefficient; along it, for every fit but the baseline, the
    width of its credible region divided by the baseline's — 1 on the outer
    circle is no improvement, 0.1 a tenfold narrower bound. Every fit is a
    closed, filled polygon of its own colour and marker, legend-labelled with
    the ``label`` of its ``fits`` entry (its name otherwise).

    The width of a region in several pieces is the sum of theirs, the gaps
    left out, so a degenerate solution is compared by the values it allows.
    The spokes are the coefficients every fit bounds; one on which some fit
    has no width, or the baseline a zero width, is left out and logged.

    Parameters
    ----------
    fits : list of smefit.fit_result.Fit
        Previously run fits, loaded from disk: the baseline and at least one
        to compare with it.
    latex_label : Callable[[str], str]
        Writes a name in LaTeX (the ``latex_label`` resource).
    coefficient_class : smefit.coefficient_classes.CoefficientClass
        The class of each coefficient (the ``coefficient_class`` resource):
        the built-in classes of :mod:`smefit.coefficient_classes`, with the
        exceptions in the runcard's ``coefficient_classes``. The spokes are
        drawn class by class, anticlockwise from 12 o'clock, each class a
        coloured arc of the ring the coefficient labels sit on; coefficients
        in no class come last, with no arc. The class names are not drawn.
    params_to_plot : list of str, optional
        Restrict the spokes to these coefficients. All of them by default.
        Their order is set by ``coefficient_class``, not by this list.
    bounds_levels : float or list of float, optional
        The confidence levels, in percent, 68 and 95 by default — the same key
        the bounds plots and tables read. One figure per level, as two levels'
        ratios on the same spokes would not be told apart.
    interval_types : str or list of str, optional
        ``eti`` (the default) and/or ``hdi``, as for
        :func:`plot_coefficient_bounds`. One figure per level and type, each
        yielded with the suffix ``<level>_<type>``, e.g. ``95_eti``.
    spider_baseline : str, optional
        The ``name`` of the ``fits`` entry the others are compared with; the
        first entry by default. It is not drawn itself.
    spider_log : bool, optional
        Logarithmic radial scale, the default: the ratios typically span
        several decades.
    spider_rmin : float, optional
        The ratio at the centre. On the log scale, by default, the power of
        ten below the smallest ratio drawn; on the linear scale, 0.
    spider_rmax : float, optional
        The ratio on the outer circle: 1 by default, further when some fit is
        less constraining than the baseline.
    spider_radial_lines : list of float, optional
        The ratios at which circles are drawn and labelled, by default
        ``0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8``; only those
        within range are shown.
    spider_title : str, optional
        A title above the plot, e.g.
        ``'$\\mathrm{Ratio\\ to\\ HL\\text{-}LHC}$'``. None by default.

    Raises
    ------
    ValueError
        If fewer than two fits are given, ``spider_baseline`` names none of
        them, they share no coefficient, or none has a ratio to draw.
    """
    return _spider(
        fits,
        latex_label,
        params_to_plot,
        bounds_levels,
        interval_types,
        spider_baseline,
        coefficient_class,
        spider_log,
        spider_rmin,
        spider_rmax,
        spider_radial_lines,
        spider_title,
    )


def _kde_grid(
    x: np.ndarray, y: np.ndarray, bw_adjust: float = 1.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a 2D Gaussian KDE of the samples ``(x, y)`` on a regular grid.

    Returns ``(xx, yy, density, sample_density)``: the first three are the
    ``(_KDE_GRIDSIZE, _KDE_GRIDSIZE)`` grid and the density on it, which is what
    gets drawn; ``sample_density`` is the same KDE at the (thinned) samples,
    which is what :func:`_density_level` reads the contour level off.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    # checked before thinning, which draws one set of indices for both and
    # would otherwise silently pair up samples from different draws
    if x.size != y.size:
        raise ValueError(f"x and y must be the same size, got {x.size} and {y.size}.")

    if x.size > _KDE_MAX_SAMPLES:
        # a seeded random subsample, not a stride: NUTS stores its chains
        # interleaved (sample k is chain k mod C), so x[::stride] keeps only the
        # chains whose index the stride hits — with 4 chains a stride of 2
        # drops half of them, a stride of 4 all but one, and with them any mode
        # only those chains found. The seed keeps the plot reproducible.
        idx = np.random.default_rng(0).choice(x.size, _KDE_MAX_SAMPLES, replace=False)
        x, y = x[idx], y[idx]

    kde = scipy.stats.gaussian_kde(np.vstack([x, y]))
    kde.set_bandwidth(kde.factor * bw_adjust)

    bw_x = float(np.sqrt(kde.covariance[0, 0]))
    bw_y = float(np.sqrt(kde.covariance[1, 1]))
    x_grid = np.linspace(
        x.min() - _KDE_CUT * bw_x, x.max() + _KDE_CUT * bw_x, _KDE_GRIDSIZE
    )
    y_grid = np.linspace(
        y.min() - _KDE_CUT * bw_y, y.max() + _KDE_CUT * bw_y, _KDE_GRIDSIZE
    )
    xx, yy = np.meshgrid(x_grid, y_grid)
    density = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    sample_density = kde(np.vstack([x, y]))
    return xx, yy, density, sample_density


def _density_level(sample_density: np.ndarray, level: float) -> float:
    """The iso-density value enclosing ``level`` percent of the joint 2D
    posterior of the pair.

    It is the ``1 - level`` quantile of the density *at the samples*, so
    ``level`` percent of them lie inside the contour by construction. Reading
    it off the grid instead — sorting the grid densities and cutting where
    their cumulative sum reaches ``level`` — systematically over-covers.
    """
    return float(np.quantile(sample_density, 1.0 - level / 100.0))


def _gaussian_ellipse(
    x: np.ndarray, y: np.ndarray
) -> tuple[tuple[float, float], np.ndarray, float]:
    """The Gaussian of the samples ``(x, y)``, as the shape of its ellipses.

    Returns ``(center, axes, angle)``: the samples' mean — the point their
    covariance is taken about — the full ``(width, height)`` of the ellipse at
    one unit of chi-squared, ``2 * sqrt(eigenvalue)``, major axis first, and
    the major axis's angle in degrees. Every level is the same ellipse scaled:
    the one holding ``level`` percent of the joint 2D distribution has its axes
    times ``sqrt(chi2_2(level))``, the quantile of a chi-squared with two
    degrees of freedom, not one.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size:
        raise ValueError(f"x and y must be the same size, got {x.size} and {y.size}.")

    # symmetric: eigh keeps everything real and sorts the eigenvalues ascending
    eig_val, eig_vec = np.linalg.eigh(np.cov(x, y))
    major = eig_vec[:, -1]
    angle = float(np.degrees(np.arctan2(major[1], major[0])))
    center = (float(np.mean(x)), float(np.mean(y)))
    return center, 2 * np.sqrt(eig_val[::-1]), angle


def _inner_linestyles(n_inner: int) -> list[str]:
    """The line styles of the ``n_inner`` levels inside the filled one, widest
    first: :data:`_LEVEL_LINESTYLE_CYCLE` in order, repeated past its end."""
    return [
        _LEVEL_LINESTYLE_CYCLE[idx % len(_LEVEL_LINESTYLE_CYCLE)]
        for idx in range(n_inner)
    ]


def _level_legend(levels: Sequence[float]) -> tuple[list[Any], list[str]]:
    """The legend entries of the confidence ``levels`` (percent, widest first),
    as ``(handles, labels)``: in grey, as they are drawn for every fit — a
    filled patch with a solid outline for the widest, a line in its own style
    for each narrower one."""
    filled, *inner = levels
    handles: list[Any] = [Patch(facecolor="grey", edgecolor="grey", alpha=0.3, lw=1.5)]
    handles += [
        Line2D([], [], color="grey", ls=style, lw=1.5)
        for style in _inner_linestyles(len(inner))
    ]
    # written as the bounds plot writes its levels: the ``%`` escaped, since
    # the text goes through LaTeX, where a bare one starts a comment
    return handles, [rf"${level:.10g}\%\ \mathrm{{CL}}$" for level in levels]


def _draw_pair(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    levels: Sequence[float],
    contours: str,
    hatch: str | None,
) -> tuple[Patch, ...]:
    """Draw one fit's 2D posterior of the samples ``(x, y)`` on ``ax``.

    ``levels`` are in percent, widest first: the widest region is filled
    (``alpha=0.3``, the ``hatch`` layer over it when one is given, a solid
    outline), every narrower one an outline in its own line style, from
    :data:`_LEVEL_LINESTYLE_CYCLE`. ``contours`` is the fit's style:
    ``"kde"``, iso-density contours of one KDE evaluation shared by every
    level, or ``"gaussian"`` ellipses. Returns the fit's legend handle: a
    tuple of patches, overlaid by the legend.
    """
    filled, *inner = levels
    inner_styles = _inner_linestyles(len(inner))

    if contours == "kde":
        xx, yy, density, sample_density = _kde_grid(x, y)

        def region(level: float, **kwargs: Any) -> Any:
            low = _density_level(sample_density, level)
            # the level comes from the samples, the fill from the grid, which
            # need not resolve the very peak: nudge the top past the level so
            # contourf's levels always increase
            top = float(np.nextafter(max(float(density.max()), low), np.inf))
            return ax.contourf(xx, yy, density, levels=[low, top], **kwargs)

        def outline(level: float, **kwargs: Any) -> Any:
            low = _density_level(sample_density, level)
            return ax.contour(xx, yy, density, levels=[low], colors=[color], **kwargs)

        region(filled, colors=[color], alpha=0.3)
        if hatch:
            region(filled, colors="none", hatches=[hatch]).set_edgecolor(color)
        outline(filled, linewidths=1.5)
        for level, style in zip(inner, inner_styles):
            outline(level, linestyles=style, linewidths=1.5)
    else:

        # one Gaussian per fit and panel, every level and layer a scaling of it
        center, axes, angle = _gaussian_ellipse(x, y)

        def draw_ellipse(level: float, **kwargs: Any) -> None:
            scale = np.sqrt(scipy.stats.chi2.ppf(level / 100.0, 2))
            ax.add_patch(Ellipse(center, *(scale * axes), angle=angle, **kwargs))

        draw_ellipse(filled, facecolor=color, edgecolor="none", alpha=0.3)
        if hatch:
            draw_ellipse(filled, facecolor="none", edgecolor=color, hatch=hatch, lw=0)
        draw_ellipse(filled, fill=False, edgecolor=color, lw=1.5)
        for level, style in zip(inner, inner_styles):
            draw_ellipse(level, fill=False, edgecolor=color, ls=style, lw=1.5)

    return (
        Patch(facecolor=color, edgecolor="none", alpha=0.3),
        *(
            [Patch(facecolor="none", edgecolor=color, hatch=hatch, lw=0)]
            if hatch
            else []
        ),
        Patch(fill=False, edgecolor=color, lw=1.5),
    )


def _posterior_contours(
    fits: Sequence[Fit],
    latex_label: Callable[[str], str],
    params_to_plot: Sequence[str] | str | None,
    bounds_levels: float | Sequence[float] | None,
    hatch: bool,
    show_best_fit: bool,
) -> Figure:
    """The shared core of :func:`plot_posterior_contours` and
    :func:`plot_posterior_contours_comparison`.

    The lower triangle of the coefficient matrix: the panel in row ``j - 1``,
    column ``i`` has coefficient ``i`` on the x-axis and ``j`` on the y-axis.
    Every fit is drawn in every panel whose two coefficients it sampled; one it
    did not sample leaves that fit out of the panel. Each fit is drawn in
    the style its ``fits`` entry sets with ``contours``. With
    ``show_best_fit`` its stored best-fit point is marked on those same
    panels, a cross in the fit's colour.
    The legend and title go in
    the free upper-right cell, or inside the axes for a single panel.
    """
    if not fits:
        raise ValueError("fits is empty: list at least one fit under 'fits:'.")
    # rejected before any figure exists to be half-drawn
    for fit in fits:
        if fit.individual_fit:
            raise ValueError(
                f"Fit '{fit.fit_name}' was run one coefficient at a time, so "
                "there is no joint posterior to draw contours from."
            )
        if not fit.fit_results.samples:
            raise ValueError(
                f"Fit '{fit.fit_name}' stored no posterior samples, so there is "
                "nothing to draw contours from."
            )

    bounds_levels, _ = bounds_settings(bounds_levels, None)
    # widest first: filled, the narrower ones outlined on top of it
    levels = sorted(set(bounds_levels), reverse=True)

    # the union over the fits, in order of first appearance, as for the bounds
    names = list(dict.fromkeys(name for fit in fits for name in fit.bounded_parameters))
    context = ", ".join(fit.fit_name for fit in fits)
    names = select_params(names, params_to_plot, context=context)
    if len(names) < 2:
        raise ValueError(
            f"Contours need at least two coefficients, {context} leave "
            f"{names} to plot."
        )

    # each fit's own free coefficients only: the stored samples also hold its
    # fixed and derived ones, and a coefficient free in one fit but fixed in
    # another would otherwise draw the latter as a constant — a singular KDE —
    # and pull its value into the pooled limits
    samples = []
    for fit in fits:
        fit_samples_dict = fit.fit_results.samples
        assert fit_samples_dict is not None
        samples.append(
            {
                name: np.asarray(fit_samples_dict[name], dtype=float)
                for name in fit.bounded_parameters
            }
        )
    hatches = [
        _HATCH_CYCLE[idx % len(_HATCH_CYCLE)] if hatch else None
        for idx in range(len(fits))
    ]

    # the point each fit marks, over the same coefficients as its samples;
    # empty when no best fit is to be marked
    best_fits: list[dict[str, float]] = []
    for fit, fit_samples in zip(fits, samples):
        fit_results = fit.fit_results
        # individual fits were rejected above
        assert isinstance(fit_results, FitResult)
        best_point = fit_results.best_fit_point if show_best_fit else {}
        best_fits.append(
            {
                name: float(best_point[name])
                for name in fit_samples
                if name in best_point
            }
        )

    # one range per coefficient, wherever it appears: the pooled samples of
    # every fit, padded by 10%. A marked best fit is pooled with them: a
    # sampler's best point need not be among the samples it stored
    limits = {}
    for name in names:
        values = np.concatenate(
            [s[name] for s in samples if name in s]
            + [[best[name]] for best in best_fits if name in best]
        )
        low, high = float(values.min()), float(values.max())
        pad = 0.1 * (high - low) if high > low else abs(low) or 1.0
        limits[name] = (low - pad, high + pad)

    set_plot_style()
    n_par = len(names)
    n_cells = n_par - 1
    single_panel = n_par == 2
    subplot_size = 6 if single_panel else 4
    label_size, tick_size = (22, 14) if single_panel else (26, 22)
    legend_size, title_size = (12, 20) if single_panel else (20, 24)
    # from three coefficients the lower triangle leaves the upper-right cell
    # free for the legend; two columns at least, so it has room
    n_cols = n_cells if single_panel else max(n_cells, 2)
    fig = plt.figure(figsize=(n_cols * subplot_size, n_cells * subplot_size))
    grid = plt.GridSpec(n_cells, n_cols, hspace=0.1, wspace=0.1)

    handles: list[tuple[Patch, ...] | None] = [None] * len(fits)
    # the panels showing each coefficient along x, and along y
    columns: dict[str, list[Axes]] = {}
    rows: dict[str, list[Axes]] = {}
    for i, j in itertools.combinations(range(n_par), 2):
        x_name, y_name = names[i], names[j]
        ax = fig.add_subplot(grid[j - 1, i])
        columns.setdefault(x_name, []).append(ax)
        rows.setdefault(y_name, []).append(ax)

        for idx, fit_samples in enumerate(samples):
            if x_name not in fit_samples or y_name not in fit_samples:
                continue
            handles[idx] = _draw_pair(
                ax,
                fit_samples[x_name],
                fit_samples[y_name],
                f"C{idx}",
                levels,
                fits[idx].contours,
                hatches[idx],
            )
            best = best_fits[idx]
            if x_name in best and y_name in best:
                ax.scatter(
                    best[x_name],
                    best[y_name],
                    color=f"C{idx}",
                    marker="x",
                    s=50,
                    linewidths=_BEST_FIT_LINEWIDTH,
                    capstyle=_BEST_FIT_CAPSTYLE,
                    path_effects=_BEST_FIT_OUTLINE,
                    zorder=10,
                )

        ax.set_xlim(*limits[x_name])
        ax.set_ylim(*limits[y_name])
        ax.minorticks_on()
        ax.grid(linestyle="dotted", linewidth=0.5)
        ax.tick_params(axis="both", which="major", labelsize=tick_size)
        # only the outer panels carry axis and tick labels
        if j == n_par - 1:
            ax.set_xlabel(latex_label(x_name), fontsize=label_size)
        else:
            ax.tick_params(axis="x", which="both", labelbottom=False)
        if i == 0:
            ax.set_ylabel(latex_label(y_name), fontsize=label_size)
        else:
            ax.tick_params(axis="y", which="both", labelleft=False)

    # as many ticks as the labels leave room for: a coefficient with a narrow
    # range has long labels, which a fixed count would run into each other
    for column in columns.values():
        thin_tick_labels(column, "x", max_nbins=5)
    for row in rows.values():
        thin_tick_labels(row, "y", max_nbins=6)

    # a fit every panel left out (it sampled no pair of the selection) has
    # nothing to stand for in the legend
    drawn = [idx for idx, handle in enumerate(handles) if handle is not None]
    legend_handles: list[Any] = [handles[idx] for idx in drawn]
    legend_labels = [fits[idx].plot_label for idx in drawn]
    # then the levels, which every fit shares: which outline is which
    level_handles, level_labels = _level_legend(levels)
    legend_handles += level_handles
    legend_labels += level_labels
    if show_best_fit:
        # in grey, like the levels: the cross means the same for every fit,
        # and each one is drawn in its fit's colour
        legend_handles.append(
            Line2D(
                [],
                [],
                color="grey",
                marker=MarkerStyle("x", capstyle=_BEST_FIT_CAPSTYLE),
                ls="none",
                ms=7,
                mew=_BEST_FIT_LINEWIDTH,
                path_effects=_BEST_FIT_OUTLINE,
            )
        )
        legend_labels.append(r"$\mathrm{Best\ fit}$")

    # the levels are in the legend; the title says which kind they are
    title = r"$\mathrm{2D\ marginalised\ posterior}$"
    if single_panel:
        # ``ax`` is the one panel: an ordinary plot's legend and title; the
        # legend shares it with the best-fit crosses, so it goes above them
        legend = ax.legend(
            legend_handles,
            legend_labels,
            loc="best",
            fontsize=legend_size,
            handlelength=2.5,
            framealpha=0.9,
        )
        legend.set_zorder(11)
        fig.suptitle(title, fontsize=title_size)
    else:
        legend_ax = fig.add_subplot(grid[0, 1:])
        legend_ax.axis("off")
        legend_ax.legend(
            legend_handles,
            legend_labels,
            loc="lower left",
            frameon=False,
            fontsize=legend_size,
            handlelength=2.5,
            handletextpad=1,
        )
        legend_ax.text(
            0.05,
            0.95,
            title,
            fontsize=title_size,
            transform=legend_ax.transAxes,
            verticalalignment="top",
        )
    return fig


@figure
def plot_posterior_contours(
    fit: FitNode,
    latex_label: Callable,
    params_to_plot: Sequence | str | None = None,
    bounds_levels: int | float | Sequence | None = None,
    hatch: bool = True,
    show_best_fit: bool = False,
) -> Figure:
    """Plot the pairwise 2D posterior contours of one fit, as a corner plot.

    The regions are kernel density contours, or Gaussian ellipses built from
    the samples' covariance where the fit's ``fits`` entry sets
    ``contours: gaussian``. Ellipses are opt-in: they misrepresent a non-Gaussian
    posterior — quadratic corrections, a nonlinear ``expr`` constraint, a
    prior cutting into the likelihood, an external likelihood — with no
    warning.

    Parameters
    ----------
    fit : smefit.fit_result.Fit
        A previously run joint fit with posterior samples, loaded from disk.
    latex_label : Callable[[str], str]
        Writes a name in LaTeX (the ``latex_label`` resource).
    params_to_plot : list of str, optional
        Restrict the panels to these coefficients, in this order. All of them
        by default.
    bounds_levels : float or list of float, optional
        The confidence levels drawn, in percent, 68 and 95 by default. Each
        region holds that fraction of the joint 2D posterior of its pair, so
        its projection onto an axis is wider than the 1D interval at the same
        level in the bounds tables and plots, although they read the same key.
        The widest region is filled, every narrower one an outline in its own
        line style.
    hatch : bool, optional
        Hatch the filled region, one pattern per fit, so it reads in print
        and greyscale. On by default.
    show_best_fit : bool, optional
        Mark the fit's best-fit point with a cross in its colour, off by
        default. It is the point the fit stored: the minimum of the chi2 for
        an analytic or Hessian fit, the best sample for a sampler. It
        maximises the likelihood, not the 2D marginal drawn, so it need not
        sit at the centre of the contours.
    """
    return _posterior_contours(
        [fit], latex_label, params_to_plot, bounds_levels, hatch, show_best_fit
    )


@figure
def plot_posterior_contours_comparison(
    fits: Sequence,
    latex_label: Callable,
    params_to_plot: Sequence | str | None = None,
    bounds_levels: int | float | Sequence | None = None,
    hatch: bool = True,
    show_best_fit: bool = False,
) -> Figure:
    """Overlay the pairwise 2D posterior contours of several fits.

    One figure for the whole ``fits`` list, one colour (and hatch) per fit,
    legend-labelled with the ``label`` of its ``fits`` entry (its name
    otherwise). The coefficients are the union of the fits'; a fit is left
    out of every panel showing a coefficient it did not sample, its best-fit
    cross included, and each fit is drawn in the style of its own
    ``contours``. The
    parameters are those of
    :func:`plot_posterior_contours`.
    """
    return _posterior_contours(
        fits, latex_label, params_to_plot, bounds_levels, hatch, show_best_fit
    )


def _stairs_band(
    axis: Axes, low: np.ndarray, high: np.ndarray, edges: np.ndarray, **kwargs: Any
) -> StepPatch:
    """Fill between *low* and *high*, constant across each bin."""
    return axis.stairs(high, edges, baseline=low, fill=True, linewidth=0, **kwargs)


@figuregen
def plot_data_theory_comparison(
    fit: FitNode,
    data: DataGroup,
    eft_model: EFTModel,
    fit_covmat: jnp.ndarray,
    best_fit_point: jnp.ndarray,
    latex_label: Callable,
    use_theory_covmat: bool = False,
) -> Iterator[tuple[Figure, str]]:
    """Compare the data with the SM and with the EFT at a fit's posterior.

    Yields one ``(figure, dataset_name)`` per dataset of the fit. Meant for
    ``fits::fitcontext``, where ``data``, ``eft_model``, ``fit_covmat``,
    ``best_fit_point`` and ``use_theory_covmat`` are the fit's own (see
    ``produce_fitcontext``). The
    upper panel shows

    - the measurements, with the total experimental uncertainty as error bar
      (statistical and every systematic, correlated or not, in quadrature —
      the diagonal of the experimental covmat);
    - the SM prediction, banded by its theory uncertainty (the diagonal of the
      theory covmat), whether or not ``use_theory_covmat`` puts it in the fit;
    - the EFT prediction at the fit's best-fit point, banded by the 16th to
      84th percentiles of the predictions over the posterior, with the theory
      uncertainty sampled in when the fit was run with ``use_theory_covmat``
      (see :meth:`smefit.model.EFTModel.posterior_predictive`). With quadratic
      corrections the band need not be symmetric about the best fit, nor even
      contain it.

    The predictions are drawn constant across each bin. The lower panel shows
    the same, divided by the SM. The legend gives the :math:`\\chi^2` per
    data point of the SM and of the EFT best fit.

    A runcard listing several ``fits`` overlays nothing: it gets one set of
    figures per fit, named after it.

    Parameters
    ----------
    fit : smefit.fit_result.Fit
        A previously run joint fit, loaded from disk; its posterior samples
        make the EFT band.
    data : smefit.core.DataGroup
        The fit's data.
    eft_model : smefit.model.EFTModel
        The model the fit was run with.
    fit_covmat : jnp.ndarray, shape (n_data, n_data)
        The fit's covariance. Each dataset's :math:`\\chi^2` is taken over its
        diagonal block, so it follows ``use_t0`` and ``use_theory_covmat`` as
        the fit did, with correlations across datasets ignored. It is
        evaluated on the predictions drawn: the EFT at the best fit and the SM
        prediction itself.
    best_fit_point : jnp.ndarray
        The fit's best-fit values of the free coefficients, in
        ``eft_model.coefficients.free_names`` order.
    latex_label : Callable[[str], str]
        Writes a name in LaTeX (the ``latex_label`` resource); titles each
        figure with its dataset.
    use_theory_covmat : bool, optional
        Whether the fit's likelihood included the theory covmat. If so, each
        posterior sample gets a draw of the theory uncertainty
        (``theory.sm_covmat``) in the EFT band, as it got one in the fit.

    Raises
    ------
    ValueError
        If the fit stored no posterior samples. A fit run one coefficient at a
        time has no joint posterior either, and ``fitcontext`` refuses it.
    """
    theory = eft_model.theory
    # fitcontext refuses individual fits
    assert isinstance(fit.fit_results, FitResult)
    try:
        posterior = fit.fit_results.posterior_array(eft_model.coefficients.free_names)
    except ValueError as e:
        raise ValueError(f"Fit '{fit.fit_name}': {e}") from e

    set_plot_style()

    eft_best = np.asarray(eft_model.forward_map(best_fit_point))
    noise_covmat = theory.sm_covmat if use_theory_covmat else None
    eft_samples = np.asarray(eft_model.posterior_predictive(posterior, noise_covmat))
    eft_low, eft_high = np.percentile(eft_samples, [16, 84], axis=0)
    sm = np.asarray(theory.sm_pred)
    sm_err = np.sqrt(np.diag(np.asarray(theory.sm_covmat)))
    cv = np.asarray(data.cv)
    exp_err = np.sqrt(np.diag(np.asarray(data.exp_covmat)))
    fit_covmat = np.asarray(fit_covmat)

    def chi2_label(prediction: np.ndarray, idx: slice, ndata: int) -> str:
        residuals = cv[idx] - prediction[idx]
        chi2 = residuals @ np.linalg.solve(fit_covmat[idx, idx], residuals)
        return r"\chi^2/N_{{\rm dat}} = {:.2f}".format(chi2 / ndata)

    offset = 0
    for name, ndata in zip(data.names, data.ndata_list):
        idx = slice(offset, offset + ndata)
        offset += ndata
        x = np.arange(1, ndata + 1)
        sm_chi2 = chi2_label(sm, idx, ndata)
        eft_chi2 = chi2_label(eft_best, idx, ndata)
        has_th_err = bool(sm_err[idx].any())

        # a bare Figure, not plt.subplots: pyplot keeps every figure it makes
        # open, and a generator yields one per dataset
        fig = Figure(figsize=(max(7, ndata * 0.4), 7), layout="constrained")
        ax, ax_ratio = fig.subplots(
            2,
            1,
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
        )
        # The theory is drawn across its whole bin, a central line over its
        # band; the data are points on top. The gids name each artist, which is
        # how the tests find them.
        edges = np.arange(0.5, ndata + 1.5)
        for axis, norm in ((ax, 1.0), (ax_ratio, sm[idx])):
            sm_band = (
                _stairs_band(
                    axis,
                    (sm[idx] - sm_err[idx]) / norm,
                    (sm[idx] + sm_err[idx]) / norm,
                    edges,
                    color="C0",
                    alpha=0.3,
                    zorder=2,
                    gid="sm_band",
                )
                if has_th_err
                else None
            )
            # baseline=None: an unfilled stairs otherwise closes down to zero
            # at both ends of the axis
            sm_line = axis.stairs(
                sm[idx] / norm,
                edges,
                baseline=None,
                color="C0",
                linewidth=1.5,
                zorder=3,
                gid="sm",
            )
            eft_band = _stairs_band(
                axis,
                eft_low[idx] / norm,
                eft_high[idx] / norm,
                edges,
                color="C1",
                alpha=0.3,
                zorder=2.1,
                gid="eft_band",
            )
            eft_line = axis.stairs(
                eft_best[idx] / norm,
                edges,
                baseline=None,
                color="C1",
                linewidth=1.5,
                zorder=3.1,
                gid="eft",
            )
            data_points = axis.errorbar(
                x,
                cv[idx] / norm,
                # an error must stay positive when divided by a negative SM
                yerr=exp_err[idx] / np.abs(norm),
                fmt="o",
                color="black",
                markersize=4,
                capsize=3,
                elinewidth=1,
                zorder=4,
            )
            axis.grid(alpha=0.3)

        # Each theory entry pairs a line with its band.
        handles_labels = [
            (
                (sm_band, sm_line) if has_th_err else sm_line,
                rf"$\mathrm{{SM}},\ {sm_chi2}$",
            ),
            (
                (eft_band, eft_line),
                # the fit's label is the runcard's, already LaTeX or plain text
                rf"{fit.plot_label}, ${eft_chi2}$",
            ),
            (data_points, r"$\mathrm{Data,\ stat.} + \mathrm{syst.}$"),
        ]
        ax.legend(*zip(*handles_labels), fontsize=12)

        ax.set_title(latex_label(name), fontsize=18)
        ax.set_ylabel(r"$\mathrm{Observable}$", fontsize=16)
        ax_ratio.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
        ax_ratio.set_ylabel(r"$\mathrm{Ratio\ to\ SM}$", fontsize=16)
        ax_ratio.set_xlabel(r"$\mathrm{Bin}$")
        ax_ratio.set_xticks(x)
        ax_ratio.set_xlim(edges[0], edges[-1])
        yield fig, name


@figure
def plot_global_information_heatmap(
    global_information_table: pd.DataFrame,
    cmap: str = "Blues",
    value_fmt: str = "{:.1f}",
    colorbar: bool = False,
) -> Figure:
    """Plot the global information matrix as a heatmap.

    Parameters
    ----------
    global_information_table : pd.DataFrame
        Index = coeff_names, columns = source_names.
    cmap : str, optional
        Colormap. Sequential by default, as for
        :func:`plot_fisher_diagonals_heatmap`: the values are percentage shares.
    value_fmt : str, optional
        Format of the per-cell annotation, in percent.
    colorbar : bool, optional
        Whether to draw the colour scale alongside. Off by default: rows sum to
        100%, so the annotations already say what a cell is worth.
    """
    shares = global_information_table.values * 100
    # 0-100% unless a share falls outside it (see global_information_matrix):
    # clipping would hide exactly the cells the warning is about
    return _plot_heatmap(
        shares,
        global_information_table.index.tolist(),
        global_information_table.columns.tolist(),
        vmin=min(0.0, shares.min()),
        vmax=max(100.0, shares.max()),
        cmap=cmap,
        value_fmt=value_fmt,
        colorbar=colorbar,
    )
