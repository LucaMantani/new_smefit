"""
smefit.fisher.py

Fisher information matrices of each source (dataset, data group or external
likelihood) and of the full likelihood, and the global information matrix
built from them.

What is computed
----------------
Every matrix here is half the Hessian of a chi2 with respect to the free
parameters of the fit, at the evaluation point ``best_fit_point``::

    F_k = 1/2 d^2 chi2_k / (d theta_i d theta_j)

that is, the curvature of the chi2 of source ``k`` at that point, as in
Eq. (3.10) of arXiv:2105.00006. It needs nothing but the chi2, so the same
definition serves datasets and external likelihoods alike.

Negative entries
----------------
A source's matrix can have negative diagonal entries or eigenvalues. The
source then takes a negative share in the Fisher and global information
tables, and another share in the same row goes above 1. For a Gaussian
dataset with residuals ``r = d - T(theta)`` and slopes ``J = dT/dtheta``::

    F_k = J^T C^-1 J  -  sum_a (C^-1 r)_a  d^2 T_a / (d theta_i d theta_j)

The first term is never negative: it is the curvature the chi2 would have if
the data equalled the predictions at that point (the Fisher information of
the Cramer-Rao bound). The second term has either sign. It is there only when
the predictions are non-linear in the free parameters, through

- quadratic EFT corrections (``use_quad: True``), or
- a non-linear ``expr`` relation, such as ``OtG = y**2`` or ``c = 1/m**2``
  (RGE running is linear and does not count),

and it dominates where the source's predictions barely move, to first order,
along that parameter. For example, with ``OtG = y**2`` the slope
``dOtG/dy = 2y`` vanishes at ``y = 0``, so near ``y = 0`` a dataset that sees
only OtG has ``F_yy`` approximately ``-2 r^T C^-1 l``, with ``l`` its linear
OtG correction. That is negative whenever its data lie above the SM along
``l``: any ``|y| > 0`` raises OtG towards those data, so the chi2 of this
dataset really does decrease away from ``y = 0``. A coefficient that a dataset
sees mostly through its square, with a small linear term, behaves the same.

A negative entry therefore means that the source's chi2 curves downward along
that direction at the evaluation point: moving away from the point lowers it
at first. It is neither a numerical error nor a sign that the fit failed. At a
minimum of the full chi2 the total curvature is still non-negative; only its
split between the sources changes. External likelihoods follow the same
definition, and give negative entries wherever their chi2 is not convex.

No source can have a negative entry, at any point, when the predictions are
linear in the free parameters (``use_quad: False`` and linear ``expr``
relations). Grouping datasets with ``group:`` adds up their matrices, which
can make a group's matrix positive where some of its datasets' are not.

A row of the Fisher table whose sources add up to a negative number means the
evaluation point is not a minimum of the chi2: gradient descent did not
converge, ``sm_solution: true`` evaluates at the baseline by design, or, under
``fitcontext``, a sampler's stored best fit is its best sample. The table then
divides by a negative number, and the global information matrix and the PCA
refuse a total matrix with a negative eigenvalue.
"""

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from reportengine.configparser import ExplicitNode

from smefit.chi2 import Chi2
from smefit.fit_result import Fit
from smefit.pca import PCA

log = logging.getLogger(__name__)

# Annotation for a provider parameter filled by
# ``aggregate_fisher_information_matrices``: under ``pcabasis``,
# ``produce_pcabasis`` replaces it with an ``ExplicitNode`` whose worker
# rotates the per-source Fisher matrices once ``pca`` runs.
if TYPE_CHECKING:
    AggregateFisherNode: TypeAlias = dict[str, pd.DataFrame]
else:
    AggregateFisherNode = dict | ExplicitNode


def fisher_information_matrices(
    datasets_chi2: Sequence, best_fit_point: jnp.ndarray
) -> dict[str, pd.DataFrame]:
    """Compute per-dataset Fisher information matrices at the best-fit point.

    For each source (data-based dataset or external chi2), the Fisher matrix is
    F = 0.5 * H where H is the Hessian of the chi2 evaluated at ``best_fit_point``.
    It is the curvature of that source's chi2, so it can have negative entries:
    see the module docstring for when and why.
    To evaluate at the coefficient baseline values, set ``sm_solution: true`` in the
    ``gradient_descent_settings`` runcard block.

    Parameters
    ----------
    datasets_chi2 : list of Chi2
        Per-dataset chi2 objects (including any external chi2 contributions).
    best_fit_point : jnp.ndarray
        Best-fit coefficient vector of shape ``(n_free,)``: the gradient-descent
        result, or a fit's stored best fit under ``fitcontext``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Maps each source name to its Fisher matrix as a DataFrame with
        coeff_names as both index and columns.
    """
    coeff_names = datasets_chi2[0].param_names
    c0 = best_fit_point
    log.info(
        "Computing Fisher information matrices for %d sources, %d free coefficients.",
        len(datasets_chi2),
        len(coeff_names),
    )

    result = {}
    for chi2 in datasets_chi2:
        F = np.array(0.5 * jax.jit(jax.hessian(chi2))(c0))
        result[chi2.name] = pd.DataFrame(F, index=coeff_names, columns=coeff_names)

    return result


def total_fisher_information_matrix(
    chi2: Chi2, best_fit_point: jnp.ndarray
) -> pd.DataFrame:
    """Fisher information matrix of the full likelihood at the best-fit point.

    ``F = 0.5 * H``, with ``H`` the Hessian of the total chi2. At a minimum of
    the chi2 it has no negative eigenvalue, even where the matrices of single
    sources do (see the module docstring); ``pca`` refuses one that has.

    To evaluate at the coefficient baseline values instead of a fitted minimum,
    set ``sm_solution: true`` in the ``gradient_descent_settings`` block.

    Parameters
    ----------
    chi2 : Chi2
        The total chi2 (data and any external contributions).
    best_fit_point : jnp.ndarray
        Best-fit coefficient vector of shape ``(n_free,)``.

    Returns
    -------
    pd.DataFrame
        Square, with coeff_names as both index and columns.
    """
    F = np.array(0.5 * jax.hessian(chi2)(best_fit_point))
    return pd.DataFrame(F, index=chi2.param_names, columns=chi2.param_names)


def _resolve_groups(
    source_names: Sequence[str], data_groups: Mapping[str, Sequence[str]]
) -> list[tuple[str, list[int]]]:
    """Map source_names to grouped (name, indices) pairs according to data_groups.

    Declared groups come first (in data_groups order), followed by ungrouped
    sources as individual entries. Groups that match no source are skipped with
    a warning.

    Parameters
    ----------
    source_names : list of str
    data_groups : dict[str, list[str]]

    Returns
    -------
    list of (str, list[int])
    """
    assigned: set = set()
    groups = []
    for group_name, members in data_groups.items():
        indices = [i for i, s in enumerate(source_names) if s in members]
        if not indices:
            log.warning("data_groups: group '%s' matched no sources.", group_name)
            continue
        groups.append((group_name, indices))
        assigned.update(indices)
    for i, name in enumerate(source_names):
        if i not in assigned:
            groups.append((name, [i]))
    return groups


def aggregate_fisher_information_matrices(
    fisher_information_matrices: dict, data_groups: Mapping | None = None
) -> dict[str, pd.DataFrame]:
    """Aggregate Fisher matrices by summing within each group.

    Parameters
    ----------
    fisher_information_matrices : dict[str, pd.DataFrame]
    data_groups : dict[str, list[str]], optional
        Maps group label to source names to merge. Sources not listed in any
        group are kept as individual entries. If None, the original dict is
        returned unchanged.

    Returns
    -------
    dict[str, pd.DataFrame]
    """
    if data_groups is None:
        return fisher_information_matrices

    fim = fisher_information_matrices
    source_names = list(fim.keys())
    groups = _resolve_groups(source_names, data_groups)
    return {
        group_name: sum(fim[source_names[i]] for i in indices)
        for group_name, indices in groups
    }


def _fisher_in_pca_basis(
    fisher_information_matrices: dict,
    data_groups: Mapping | None,
    pca: PCA,
    unrotated_fit: Fit,
) -> dict[str, pd.DataFrame]:
    """The ``aggregate_fisher_information_matrices`` of ``pcabasis``: each
    source's Fisher matrix rotated into the principal components, ``V^T F_k V``.

    When no systematic is shared across datasets, the rotated matrices sum to
    ``diag(pca.eigenvalues)``, so the normalised Fisher diagonals and the global
    information matrix coincide in this basis. A shared one enters the total
    likelihood ``pca`` diagonalises but no per-dataset block, and the two differ.
    Shares on a flat component are meaningless and logged.

    Wiring, as an ``ExplicitNode`` worker of ``produce_pcabasis``:

    - it aggregates ``fisher_information_matrices`` itself, since inside
      ``pcabasis`` the aggregate is this node;
    - ``unrotated_fit`` is unused and pins the node to ``pcabasis``: otherwise
      reportengine stores the result in ``fitcontext``, overwriting the
      coefficient-basis matrices. The rotated ``fit`` would need samples.

    Parameters
    ----------
    fisher_information_matrices : dict[str, pd.DataFrame]
    data_groups : dict[str, list[str]]
    pca : smefit.pca.PCA
        Over exactly the coefficients of the Fisher matrices.
    unrotated_fit : smefit.fit_result.Fit
        Unused; see above.

    Returns
    -------
    dict[str, pd.DataFrame]
        Source -> rotated Fisher matrix, indexed by ``pca.component_names``.
    """
    del unrotated_fit  # the namespace pin, see the docstring
    aggregated = aggregate_fisher_information_matrices(
        fisher_information_matrices, data_groups
    )
    flat = [
        name for name, is_flat in zip(pca.component_names, pca.flat_mask) if is_flat
    ]
    if flat:
        log.warning(
            "Fisher information in the PCA basis: %s flat (lambda/lambda_max < "
            "%g), so the shares of the sources in %s are not meaningful.",
            ", ".join(flat),
            pca.threshold,
            "it" if len(flat) == 1 else "them",
        )

    return {source: pca.rotate_matrix(fisher) for source, fisher in aggregated.items()}


############################
# Global Information Matrix
############################

# Same criterion, and default, as ``pca_settings.threshold``: an eigenvalue below
# this fraction of the largest is a flat direction. Not read from pca_settings,
# which would make every report runcard carry that block.
_FLAT_THRESHOLD = 1e-12
# Coefficients with at least this weight in a flat direction are named in the error.
_FLAT_NAME_WEIGHT = 0.1


# Below this a share is negative, not rounding: shares are O(1) fractions and
# rounding leaves them off by O(machine_eps).
_NEGATIVE_SHARE_TOL = 1e-6


def _warn_on_negative_shares(gim: pd.DataFrame) -> None:
    """Log the entries of ``gim`` that are negative beyond rounding.

    Parameters
    ----------
    gim : pd.DataFrame
        Index = coeff_names, columns = source_names.
    """
    negative = gim.stack()
    negative = negative[negative < -_NEGATIVE_SHARE_TOL]
    if negative.empty:
        return
    log.warning(
        "Global information matrix: %d negative share(s), from sources whose "
        "Hessian has negative curvature at the evaluation point:\n%s",
        len(negative),
        "\n".join(
            f"  {coeff} <- {source}: {value:.1%}"
            for (coeff, source), value in negative.items()
        ),
    )


def _check_invertible(fisher: np.ndarray, coeff_names: Sequence[str]) -> None:
    """Raise if ``fisher`` has a flat or negative-curvature direction.

    Along such a direction the total Fisher matrix is no covariance's inverse,
    so the variance a share is taken of is infinite or negative, and
    ``np.linalg.inv`` returns large numbers rather than an error.

    Parameters
    ----------
    fisher : np.ndarray
        The total Fisher matrix, square.
    coeff_names : list of str

    Raises
    ------
    ValueError
        Naming the coefficients that make up each offending direction.
    """
    # symmetrise: eigh reads one triangle only, see smefit.pca
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (fisher + fisher.T))
    lam_max = eigenvalues.max()

    tol = max(_FLAT_THRESHOLD, 100 * np.finfo(fisher.dtype).eps)
    bad = np.flatnonzero(eigenvalues <= tol * max(lam_max, 0.0))
    if bad.size == 0:
        return

    directions = []
    for i in bad:
        v = eigenvectors[:, i]
        names = [
            coeff_names[j]
            for j in np.argsort(-np.abs(v))
            if abs(v[j]) >= _FLAT_NAME_WEIGHT
        ]
        directions.append(f"  lambda = {eigenvalues[i]:.3e}: {', '.join(names)}")
    raise ValueError(
        f"Global information matrix: the total Fisher matrix has {bad.size} "
        f"flat or negative-curvature direction(s), so the variances it would "
        f"split between sources are not defined (lambda_max = {lam_max:.3e}):\n"
        + "\n".join(directions)
        + "\nFix or remove these coefficients, or add data constraining them; "
        "pca_spectrum shows the full spectrum."
    )


def global_information_matrix(
    aggregate_fisher_information_matrices: AggregateFisherNode,
) -> pd.DataFrame:
    """Compute the constraining power of each source on each coefficient.

    Given the per-source Fisher matrices F_k, forms the total Fisher matrix
    F = sum_k F_k and its inverse Sigma = F^{-1}. The constraining power is::

        alpha[i, k] = (Sigma @ F_k @ Sigma)[i, i] / Sigma[i, i]

    so that sum_k alpha[i, k] = 1 for every coefficient i.

    Unlike the normalised Fisher diagonals, F_k[i, i] / F[i, i], which compare
    the curvature along c_i with every other coefficient held fixed (the
    question an individual fit asks), alpha splits the variance of c_i in the
    global fit, with the others marginalised over. A source can then matter
    through correlations alone: it constrains a direction that, once fixed,
    breaks the degeneracy between c_i and other coefficients. The two agree
    when the coefficients are uncorrelated.

    A share is non-negative when F_k is positive semi-definite, as it is when
    the predictions are linear in the free parameters. With quadratic
    corrections or a non-linear ``expr`` relation, one source's chi2 can curve
    downward at the evaluation point, and its share of some coefficient comes
    out negative: that source pulls the variance up rather than down, which
    the others make up for. The module docstring explains when this happens.
    Such entries are kept and logged with a warning.

    The global fit here is the one with F = sum_k F_k, and each per-dataset
    F_k comes from that dataset's own block of the covariance matrix. So the
    variance being split ignores systematics shared across datasets; grouping
    those datasets with ``data_groups`` does not bring them back, since the
    group sums the same blocks.

    The sources are those of ``aggregate_fisher_information_matrices``, so
    ``data_groups`` are merged before the attribution, not after. Here the two
    agree, ``alpha`` being linear in F_k, but an attribution that is not (one
    evaluated numerically on a non-Gaussian posterior, say) has to see each
    group as one source.

    Parameters
    ----------
    aggregate_fisher_information_matrices : dict[str, pd.DataFrame]

    Returns
    -------
    pd.DataFrame
        Index = coeff_names, columns = source_names. Rows sum to 1.
    """
    fim = aggregate_fisher_information_matrices
    coeff_names = next(iter(fim.values())).index.tolist()
    source_names = list(fim.keys())
    matrices = [df.values for df in fim.values()]

    F_total = sum(matrices)
    _check_invertible(F_total, coeff_names)
    Sigma = np.linalg.inv(F_total)
    diag_Sigma = np.diag(Sigma)

    alpha = np.stack(
        [np.diag(Sigma @ F_k @ Sigma) / diag_Sigma for F_k in matrices],
        axis=1,
    )  # (n_ops, n_sources)

    gim = pd.DataFrame(alpha, index=coeff_names, columns=source_names)
    _warn_on_negative_shares(gim)
    return gim
