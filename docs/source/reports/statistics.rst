Statistical diagnostics
=======================

This page defines the quantities behind the sensitivity and bounds actions of
the :doc:`catalogue`.

Fisher information
------------------

The Fisher information matrix measures the curvature of the likelihood at a
point :math:`\boldsymbol{c}^*`:

.. math::

   F_{ij} = -\frac{\partial^2 \ln \mathcal{L}}{\partial c_i\, \partial c_j}
   = \frac12 \left.\frac{\partial^2 \chi^2}{\partial c_i\, \partial c_j}\right|_{\boldsymbol{c}^*} .

Through the Cramér–Rao bound it limits the covariance :math:`C` of any unbiased
estimate of the coefficients, :math:`C \ge F^{-1}`, in the sense that
:math:`C - F^{-1}` is positive semi-definite. The larger the information, the
tighter the best achievable bound. For a linear model,
:math:`F = \kappa^T {\rm cov}^{-1} \kappa` is independent of
:math:`\boldsymbol{c}^*`, and :math:`F^{-1}` is exactly the posterior covariance.
With quadratic corrections, :math:`F` depends on the point where it is evaluated.

|SMEFiT| computes :math:`F` exactly, by automatic differentiation, at the
*evaluation point*: a fit's stored best fit under ``fitcontext``, otherwise
the gradient-descent minimum, or the baseline point with
``gradient_descent_settings: {sm_solution: True}``. It does so for the
total :math:`\chi^2` and separately for each source :math:`k`, a dataset or
an external likelihood. Sources sharing a ``group`` label are summed into one.
Each dataset's matrix uses its own block of the covariance matrix, so
systematics shared across datasets are left out of the per-source matrices.

Normalised Fisher diagonals
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

   \frac{F^{(k)}_{ii}}{\sum_{k'} F^{(k')}_{ii}}

is the share of the information on :math:`c_i` that comes from source
:math:`k`, **with every other coefficient held fixed**. This is the question an
individual fit asks: which data constrain :math:`c_i` on its own. Each row of
the table sums to 100%.

Global information matrix
~~~~~~~~~~~~~~~~~~~~~~~~~

In a global fit the other coefficients are marginalised over, and a dataset can
matter only by breaking a degeneracy. Let :math:`F = \sum_k F^{(k)}` and
:math:`\Sigma = F^{-1}`. The share of the variance of :math:`c_i` owed to
source :math:`k` is

.. math::

   \alpha_{ik} = \frac{\left(\Sigma\, F^{(k)}\, \Sigma\right)_{ii}}{\Sigma_{ii}} ,
   \qquad \sum_k \alpha_{ik} = 1 .

The two measures agree when the coefficients are uncorrelated. Where they
differ, the global information matrix answers the question usually asked of
a global fit. A source can earn a large share of a coefficient it is not directly
sensitive to, by pinning a correlated one. A source that is sensitive to a
coefficient can get almost nothing, if another source already fixes that
direction.

A share is non-negative when every :math:`F^{(k)}` is positive semi-definite,
as it is for a linear model. With quadratic corrections, or away from the
minimum, a source's :math:`\chi^2` can curve downwards at the evaluation
point. It then gets a negative share, compensated by another share above 100%.
This is logged as a warning, and the heatmap's colour scale widens to show it.
The matrix needs :math:`F^{-1}`, so it is refused if :math:`F` has a flat
direction. The error names the coefficients involved.

Principal component analysis
----------------------------

The eigendecomposition of the total Fisher matrix,

.. math::

   F = V \Lambda V^T , \qquad \Lambda = {\rm diag}(\lambda_1 \ge \lambda_2 \ge \dots) ,

gives the *principal directions*: the columns of :math:`V`, which are the
combinations of coefficients the data actually constrain. The eigenvalues say how
tightly: the width allowed along direction :math:`i` is
:math:`\sigma_i = 1/\sqrt{\lambda_i}`. A direction with
:math:`\lambda_i/\lambda_{\max}` below ``pca_settings.threshold`` (default
:math:`10^{-12}`) is reported as *flat*. The data leave it unconstrained, and
the prior alone sets the posterior along it. When a direction is written as a
combination of coefficients, components below ``min_weight`` (default 0.01) are
omitted from the text, though the eigenvectors themselves are never truncated.

The analysis is diagnostic: it reads the likelihood and never changes it. With
``gradient_descent_settings: {sm_solution: True}`` it costs one Hessian
evaluation. It then answers "what would these data constrain?" before any fit
is run (template ``pca.yaml``).

Under ``pcabasis`` (:doc:`reports`), a fit is rotated into these
components, :math:`\boldsymbol{c}' = V^T \boldsymbol{c}`, so that the bounds,
histograms and correlations of the posterior are reported per component. The
per-source Fisher matrices are rotated too,
:math:`F'^{(k)} = V^T F^{(k)} V`. Their diagonals then say which datasets fix
each component.

Credible intervals
------------------

Bounds are computed from the posterior samples. Two constructions are
available, selected by ``interval_types``:

``eti``, equal-tailed (the default)
   The :math:`[\tfrac{100-p}{2}, \tfrac{100+p}{2}]` percentiles: equal
   probability is cut from each side. Always a single interval.

``hdi``, highest density
   The smallest region holding :math:`p\%` of the probability: the set where
   the posterior density is above a threshold. For a skewed posterior it is
   shorter than the ETI. For a multimodal one it splits into several pieces,
   which tables write as a union. The modes are counted with arviz and each
   mode's density is estimated with a boundary-corrected kernel density
   estimate from getdist. A shallow dip between two modes does not split the
   region, so it errs on the wide side.

For a coefficient whose prior is sign-definite (``low: 0`` or ``high: 0``), the
HDI is pinned at zero instead of leaking past it. For a Gaussian posterior the
two constructions agree. In Python, the same numbers come from
``Fit.confidence_bounds(level, interval_type)``.

Two-dimensional contours are drawn either from a kernel density estimate of the
samples or as the ellipses of their covariance matrix. The ellipses are exact
for a Gaussian posterior. Quadratic corrections make the posterior
non-Gaussian, and then only the KDE contours are faithful.

Mass reach
----------

A Wilson coefficient bound translates into the scale of new physics probed,
for couplings of order one. Let :math:`\delta c_i` be the half-width of the
credible interval of :math:`c_i/\Lambda^2` (in :math:`{\rm TeV}^{-2}`), from
its lowest edge to its highest. The mass reach is

.. math::

   \frac{\Lambda}{\sqrt{|c_i|}} = \frac{1}{\sqrt{\delta c_i}} \;\; {\rm TeV} .

The half-width measures how tightly the data constrain the coefficient, so the
reach does not depend on where the interval is centred. It stays defined when
the interval excludes zero.
