"""
Credible intervals of one coefficient's posterior samples.

The interval types :data:`_INTERVAL_TYPES` registers: ``eti`` (equal-tailed)
and ``hdi`` (highest-density). The registry owns the calling convention: the
samples, a level in percent, and the hard ``(low, high)`` bounds of the
coefficient's support, or None. Each returns the ``(low, high)`` pieces of the
region, as a list so that a multimodal posterior can be given several.
:func:`credible_pull` reads a pull off the same regions: the Gaussian
standard deviations at whose level the edge of the region reaches zero,
negative when most of the posterior lies below zero.

The HDI relies in two different backends: getdist and arviz. getdist estimates the density: its
boundary-corrected KDE pins a hard bound (a sign-definite coefficient's 0)
exactly, but always returns a single interval. arviz's multimodal HDI counts
the modes first, and with one the region is getdist's interval. getdist is
given each distinct draw once, weighted by its repeats, so that resampled
draws do not shrink its bandwidth.

The count uses Silverman's rule, with the effective number of draws in place
of their number. Nested-sampling posteriors are resampled with replacement,
and a narrower bandwidth (arviz's default, Improved Sheather-Jones, or
``experimental``, the mean of ISJ and Silverman's rule) reads their repeated
draws as modes. Silverman's rule sizes the bandwidth by the spread of the
whole posterior. Its cost: a small mode separated from its neighbour only by a
shallow dip is counted with it, and the region is reported as one interval
covering both, erring on the wide side.

With several modes, the draws are split at the midpoint of each gap between
arviz's pieces, and getdist estimates each mode's density from its own draws,
so that its bandwidth follows the mode's width rather than the distance
between modes. Each cut is a hard edge of the densities on either side, and
each density is weighted by its mode's share of the draws. The threshold is
the ``(100 - level)`` percentile of the weighted densities at the draws, so
the region holds ``level`` percent of them. Two pieces still above the
threshold at the cut between them are one piece: the cut went through a mode,
not a dip.
"""

import logging
import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import arviz as az
import getdist
import numpy as np
from getdist import MCSamples
from getdist import chains as getdist_chains
from scipy.special import erfinv

# Silences getdist's per-call "Removed no burn in" print.
getdist_chains.print_load_details = False

Bounds = Optional[Tuple[Optional[float], Optional[float]]]


def equal_tailed_interval(
    values: np.ndarray, level: float, bounds: Bounds = None
) -> List[Tuple[float, float]]:
    """The ``[tail, 100 - tail]`` percentiles: equal posterior mass cut from
    each side. NaNs are ignored. Always a single interval. ``bounds`` is
    unused: percentiles of the samples already lie within them."""
    tail = (100.0 - level) / 2.0
    low, high = np.nanpercentile(values, [tail, 100.0 - tail])
    return [(float(low), float(high))]


def highest_density_interval(
    values: np.ndarray, level: float, bounds: Bounds = None
) -> List[Tuple[float, float]]:
    """The narrowest region holding ``level`` percent of the posterior.

    arviz counts the modes. With one, the region is getdist's interval. With
    several, it is where getdist's per-mode densities, weighted by each
    mode's share of the draws, exceed one common threshold. NaNs are ignored.

    Parameters
    ----------
    values : np.ndarray
        1D posterior draws of one coefficient.
    level : float
        In percent: 95, not 0.95.
    bounds : (float or None, float or None), optional
        Hard bounds of the coefficient's support, either side ``None`` when
        open. They are hard edges of the density next to them.
    """
    values = values[~np.isnan(values)]
    prob = level / 100.0

    # Silverman's rule scales as n^(-1/5); bw_fct swaps the number of draws
    # for their effective number, as getdist's weights do for its own.
    bw_fct = (values.size / _effective_size(values)) ** 0.2
    modes = np.atleast_2d(
        az.hdi(values, prob=prob, method="multimodal", bw="silverman", bw_fct=bw_fct)
    )
    if len(modes) == 1:
        return [_getdist_interval(values, prob, bounds)]

    # Sort by the left edge.
    modes = modes[np.argsort(modes[:, 0])]
    # The cut between each pair of modes is the midpoint between their edges.
    cuts = (modes[:-1, 1] + modes[1:, 0]) / 2
    low, high = bounds if bounds is not None else (None, None)
    edges = [low, *cuts, high]
    owner = np.searchsorted(cuts, values)

    densities, at_draws = [], []
    for k in range(len(modes)):
        draws = values[owner == k]
        if draws.min() == draws.max():
            # This is for the case of a single point, drawn many times.
            # getdist's KDE cannot resolve its density, hence we assign it a infinite one without width.
            x, density = draws[:1], np.array([np.inf])
        else:
            # Normal case.
            # KDE for each mode.
            x, density = _getdist_density(draws, (edges[k], edges[k + 1]))
            # Weight by the mode's share of the draws.
            density *= draws.size / values.size
        densities.append((x, density))
        # evaluates the weighted density at each draw of the mode.
        at_draws.append(np.interp(draws, x, density))
    threshold = np.quantile(np.concatenate(at_draws), 1.0 - prob, method="inverted_cdf")

    pieces: List[Tuple[float, float]] = []
    for x, density in densities:
        for piece in _above(x, density, threshold):
            # Only two pieces reaching the cut between them can touch, but one can't enter into the other's territory.
            if pieces and pieces[-1][1] >= piece[0]:
                pieces[-1] = (pieces[-1][0], piece[1])
            else:
                pieces.append(piece)
    return pieces


def _effective_size(values: np.ndarray) -> float:
    """Kish's effective number of draws, ``n^2 / sum(c^2)`` over the repeat
    counts ``c`` of the distinct draws: ``n`` when none repeats."""
    # Kish, L. (1992). "Weighting for unequal Pᵢ". Journal of Official Statistics 8(2), 183–200
    _, counts = np.unique(values, return_counts=True)
    return values.size**2 / np.sum(counts.astype(float) ** 2)


def _mcsamples(values: np.ndarray, bounds: Bounds) -> MCSamples:
    """getdist's samples of ``values``: each distinct draw once, weighted by
    how often it repeats.

    Nested sampling stores its posterior resampled with replacement. Passed
    as they are, the repeats count as independent draws, and getdist's
    bandwidth, sized by that count, resolves them into spikes. As weights,
    they lower its effective sample size instead. The draws are treated as
    uncorrelated, since ``np.unique`` sorts them and their order is no longer
    a chain's."""
    unique, counts = np.unique(values, return_counts=True)
    ranges = {"x": list(bounds)} if bounds is not None else None
    return MCSamples(
        samples=unique,
        weights=counts.astype(float),
        names=["x"],
        ranges=ranges,
        sampler="uncorrelated",
    )


def _getdist_interval(
    values: np.ndarray, prob: float, bounds: Bounds
) -> Tuple[float, float]:
    density = _mcsamples(values, bounds).get1DDensity("x")
    low, high, _has_low, _has_high = density.getLimits(prob)
    return float(low), float(high)


def _getdist_density(
    values: np.ndarray, bounds: Tuple[Optional[float], Optional[float]]
) -> Tuple[np.ndarray, np.ndarray]:
    """getdist's density of ``values`` on its grid, cut to ``bounds`` and
    normalised to unit integral there.

    getdist treats a bound as a hard edge, and starts its grid on it, only
    when the draws come close to it. Otherwise its grid runs past the last
    draw and may cross the bound, into the neighbouring mode."""
    density = _mcsamples(values, bounds).get1DDensity("x")
    x, p = density.x, density.P
    low = x[0] if bounds[0] is None else max(bounds[0], x[0])
    high = x[-1] if bounds[1] is None else min(bounds[1], x[-1])
    inner = x[(x > low) & (x < high)]
    grid = np.concatenate([[low], inner, [high]])
    p = np.interp(grid, x, p)
    return grid, p / np.trapezoid(p, grid)


def _above(
    x: np.ndarray, density: np.ndarray, threshold: float
) -> List[Tuple[float, float]]:
    """The stretches of ``x`` where ``density`` is at least ``threshold``, with
    each edge linearly interpolated between the grid points around it; a
    stretch reaching an end of the grid ends on it."""
    above = np.concatenate([[False], density >= threshold, [False]])
    starts = np.flatnonzero(~above[:-1] & above[1:])
    stops = np.flatnonzero(above[:-1] & ~above[1:]) - 1

    def crossing(below: int, over: int) -> float:
        # density[below] < threshold <= density[over]: np.interp needs its
        # sample points increasing.
        return np.interp(threshold, density[[below, over]], x[[below, over]])

    return [
        (
            float(x[start] if start == 0 else crossing(start - 1, start)),
            float(x[stop] if stop == x.size - 1 else crossing(stop + 1, stop)),
        )
        for start, stop in zip(starts, stops)
    ]


# Types of credible intervals that :meth:`smefit.fit_result.Fit.confidence_bounds` can
# compute. The ``interval_type`` argument (and the
# ``interval_types`` runcard key) defines the algorithm used to compute them. Each maps one coefficient's samples, a
# level in percent and the hard ``(low, high)`` bounds of its support (or None)
# to the ``(low, high)`` pieces of the credible region. The list format is to support multimodal posteriors.
_INTERVAL_TYPES: Dict[
    str, Callable[[np.ndarray, float, Bounds], List[Tuple[float, float]]]
] = {
    "eti": equal_tailed_interval,
    "hdi": highest_density_interval,
}


# The pull is searched between the credible regions of these levels. Below
# _MIN_PULL_LEVEL percent getdist cannot resolve an HDI; the top level leaves
# _MIN_DRAWS_OUTSIDE effective draws outside the region, so that its edge still
# rests on the samples. _PULL_TOLERANCE is the precision of the pull, in sigma.
_MIN_PULL_LEVEL = 1.0
_MIN_DRAWS_OUTSIDE = 10
_PULL_TOLERANCE = 1e-3

# The interval types blind to an edge of the support: the ETI is built from the
# percentiles of the draws alone, and never reaches the edge itself.
_EDGE_BLIND_TYPES = frozenset({"eti"})


def _level_of(pull: float) -> float:
    """The two-sided Gaussian level of ``pull`` standard deviations, in percent."""
    return 100.0 * math.erf(pull / math.sqrt(2.0))


def _pull_of(level: float) -> float:
    """The inverse of :func:`_level_of`."""
    return float(math.sqrt(2.0) * erfinv(level / 100.0))


def pull_is_defined(interval_type: str, bounds: Bounds) -> bool:
    """Whether :func:`credible_pull` gives a pull of this type on this support.

    It does not give an equal-tailed pull when zero is an edge of the support,
    as for a coefficient whose prior stops at zero. Zero is then the lowest (or
    highest) value of the posterior, outside every equal-tailed interval
    whatever the posterior looks like: the pull would be the deepest lower
    bound for a peak far from zero and for one at zero alike. The HDI, which
    reaches the edge when the posterior is largest there, tells them apart.
    """
    zero_is_an_edge = bounds is not None and 0.0 in bounds
    return not (zero_is_an_edge and interval_type in _EDGE_BLIND_TYPES)


def credible_pull(
    values: np.ndarray, interval_type: str, bounds: Bounds = None
) -> Tuple[float, bool]:
    """How far zero lies in one coefficient's posterior, in standard deviations.

    The pull is the number of standard deviations whose two-sided Gaussian
    level puts zero on the edge of the credible region of type
    ``interval_type``: zero is outside every region of a lower level and
    inside every region of a higher one. For a Gaussian posterior of mean
    ``mu`` and width ``s`` it is ``mu / s`` for both types. For two
    separate modes either side of zero the HDI pull is large, while the ETI
    pull is close to zero, zero being the median.

    The pull is signed by the side of zero holding more of the posterior, the
    sign of its median (:func:`_side_of_zero`). For two modes either side of
    zero the sign therefore only says which mode is the heavier, while the
    size of the HDI pull says how deep the hole at zero between them is.

    Parameters
    ----------
    values : np.ndarray
        1D posterior draws of one coefficient. NaNs are ignored.
    interval_type : str
        A key of :data:`_INTERVAL_TYPES`.
    bounds : (float or None, float or None), optional
        Hard bounds of the coefficient's support, passed to the interval.

    Returns
    -------
    (float, bool)
        The signed pull, to within ``_PULL_TOLERANCE``, and whether it only
        bounds the true one. It does when zero lies outside the widest region
        the draws resolve, the one leaving ``_MIN_DRAWS_OUTSIDE`` effective
        draws out: the true pull is then at least as far from zero as that
        region's. A pull below that of the ``_MIN_PULL_LEVEL`` percent region,
        0.013, is returned as 0.

    Raises
    ------
    ValueError
        For an unknown ``interval_type``, too few draws, or a pull that
        :func:`pull_is_defined` refuses.
    """
    if interval_type not in _INTERVAL_TYPES:
        raise ValueError(
            f"Unknown interval_type {interval_type!r}; expected one of "
            f"{sorted(_INTERVAL_TYPES)}."
        )
    if not pull_is_defined(interval_type, bounds):
        raise ValueError(
            f"No {interval_type} pull when zero is an edge of the support "
            f"{bounds}: zero is outside every such interval, whatever the "
            "posterior. Use the hdi."
        )
    interval = _INTERVAL_TYPES[interval_type]
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    top_level = 100.0 * (1.0 - _MIN_DRAWS_OUTSIDE / _effective_size(values))
    if top_level <= _MIN_PULL_LEVEL:
        raise ValueError(
            f"{values.size} posterior draws are too few to locate zero in the "
            "posterior."
        )

    def reaches_zero(pull: float) -> bool:
        pieces = interval(values, _level_of(pull), bounds)
        return any(low <= 0.0 <= high for low, high in pieces)

    root = logging.getLogger()
    root.addFilter(_FIRST_GETDIST_WARNING)
    try:
        pull, is_bound = _bisect_pull(reaches_zero, _pull_of(top_level))
    finally:
        root.removeFilter(_FIRST_GETDIST_WARNING)
    # + 0.0 turns the -0.0 of no pull below zero into 0.0
    return _side_of_zero(values, bounds) * pull + 0.0, is_bound


def _side_of_zero(values: np.ndarray, bounds: Bounds) -> float:
    """The sign of :func:`credible_pull`: +1 when at least as much of the
    posterior lies above zero as below it, -1 otherwise.

    On a support that stops at zero it is the side of the support, whatever
    the draws: a posterior piled up at the edge may have most of its draws at
    zero itself.
    """
    if bounds is not None:
        low, high = bounds
        if low == 0.0:
            return 1.0
        if high == 0.0:
            return -1.0
    above = np.count_nonzero(values > 0.0)
    below = np.count_nonzero(values < 0.0)
    return 1.0 if above >= below else -1.0


def _bisect_pull(
    reaches_zero: Callable[[float], bool], top: float
) -> Tuple[float, bool]:
    """The search of :func:`credible_pull`, between the pull of the
    ``_MIN_PULL_LEVEL`` percent region and ``top``."""
    low, high = _pull_of(_MIN_PULL_LEVEL), top
    if reaches_zero(low):
        return 0.0, False
    if not reaches_zero(high):
        return high, True
    while high - low > _PULL_TOLERANCE:
        middle = (low + high) / 2
        if reaches_zero(middle):
            high = middle
        else:
            low = middle
    return (low + high) / 2, False


class _FirstGetdistWarning(logging.Filter):
    """Lets the first message getdist logs through, and drops the rest.

    The pull search asks for the HDI at many levels. At the high ones the
    region's tail holds a handful of draws, which arviz can count as modes of
    their own, and getdist warns that its bandwidth failed on each of them and
    falls back to another: harmless, but repeated for every level and every
    coefficient. One message per run says it happened. getdist logs through
    the root logger, so its records are told apart by the file they come from.
    """

    def __init__(self) -> None:
        super().__init__()
        self.shown = False

    def filter(self, record: logging.LogRecord) -> bool:
        if not record.pathname.startswith(_GETDIST_DIR):
            return True
        if self.shown:
            return False
        self.shown = True
        record.msg = (
            f"{record.getMessage()} (getdist, while locating zero in a "
            "posterior; further getdist messages are not shown)"
        )
        record.args = ()
        return True


_GETDIST_DIR = os.path.dirname(getdist.__file__)
_FIRST_GETDIST_WARNING = _FirstGetdistWarning()


# What a report's bounds quote when the runcard does not say: shared by the
# bounds plots and the bounds tables, so that one report's figures and tables
# agree on them
_DEFAULT_BOUNDS_LEVELS: List[float] = [68.0, 95.0]
_DEFAULT_INTERVAL_TYPES: List[str] = ["eti"]


def bounds_settings(
    bounds_levels: Union[float, Sequence[float], None],
    interval_types: Union[str, Sequence[str], None],
) -> Tuple[List[float], List[str]]:
    """The ``bounds_levels`` and ``interval_types`` a report routine was
    given, as the lists it quotes.

    Parameters
    ----------
    bounds_levels : float or list of float or None
        Confidence levels in percent; a single one is a one-element list.
        68 and 95 when None.
    interval_types : str or list of str or None
        Keys of :data:`_INTERVAL_TYPES`; a single one is a one-element list.
        ``eti`` when None.

    Returns
    -------
    (list of float, list of str)
        The levels, as floats, and the interval types, both in the order given.
    """
    if bounds_levels is None:
        bounds_levels = _DEFAULT_BOUNDS_LEVELS
    elif isinstance(bounds_levels, (int, float)):
        bounds_levels = [bounds_levels]
    if not bounds_levels:
        raise ValueError("bounds_levels is empty: give at least one level.")
    if interval_types is None:
        interval_types = _DEFAULT_INTERVAL_TYPES
    elif isinstance(interval_types, str):
        interval_types = [interval_types]
    if not interval_types:
        raise ValueError("interval_types is empty: give at least one type.")
    return [float(level) for level in bounds_levels], list(interval_types)
