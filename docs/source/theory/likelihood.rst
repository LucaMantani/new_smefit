The likelihood
==============

Every fit in |SMEFiT|, from the analytic solution to the samplers, works with the same
likelihood. This page defines it. :doc:`fitting_methods` describes how each
method explores it.

Theory predictions
------------------

For a vector of Wilson coefficients :math:`\boldsymbol{c}`, the prediction for
the :math:`m`-th data point is

.. math::

   \sigma^{(\rm th)}_m(\boldsymbol{c}) = \sigma_{{\rm SM},m}
   + \sum_i \kappa_{m,i}\, c_i
   + \sum_{i \le j} \widetilde{\kappa}_{m,ij}\, c_i c_j \, ,

where the quadratic term is present only with ``use_quad: True``. The vector
:math:`\boldsymbol{c}` contains every coefficient that enters the theory
tables. These are the *free* coefficients being fitted, coefficients *fixed* to
a value, and coefficients *constrained* to a function of others (see
:doc:`../running/coefficients`). The map from the free parameters to
:math:`\boldsymbol{c}` can be nonlinear, for example
:math:`c_{tG} = y^2 + \tfrac12 c_{\varphi WB}^2`, so the predictions are in
general a nonlinear function of the free parameters even at linear order in
the EFT. With an ``rge`` block, :math:`\boldsymbol{c}` is first evolved from
the initial scale to the scale of each data point (:doc:`smeft`).

The whole map is a JAX function (``EFTModel.forward_map``), compiled once and
differentiated exactly wherever a gradient or a Hessian is needed.

The :math:`\chi^2`
------------------

The figure of merit is

.. math::

   \chi^2(\boldsymbol{c}) = \sum_{m,n=1}^{n_{\rm dat}}
   \left(\sigma^{(\rm exp)}_m - \sigma^{(\rm th)}_m(\boldsymbol{c})\right)
   \left({\rm cov}^{-1}\right)_{mn}
   \left(\sigma^{(\rm exp)}_n - \sigma^{(\rm th)}_n(\boldsymbol{c})\right) ,

where :math:`\sigma^{(\rm exp)}` are the measured central values and
:math:`{\rm cov}` is the covariance matrix of the fit. The covariance matrix
contains three pieces, selected by runcard flags (details in
:doc:`../inputs/covariance`):

- the **experimental** covariance, built from the statistical and systematic
  uncertainties of each dataset, including systematics correlated across
  datasets;
- the :math:`t_0` **prescription** (``use_t0: True``), which rescales the
  multiplicative systematics by the SM predictions instead of the measured
  central values, to avoid the d'Agostini bias :cite:`Ball:2009qv`;
- the **theory** covariance (``use_theory_covmat: True``), block-diagonal
  across datasets and read from the theory tables.

External likelihoods (:doc:`../inputs/external_chi2`) add their own
:math:`\chi^2` to this one.

The fit summary reports :math:`\chi^2` at the best-fit point together with
:math:`\chi^2/n_{\rm dof}`, where :math:`n_{\rm dof} = n_{\rm dat} - n_{\rm free}`.

Likelihood, prior and posterior
-------------------------------

The likelihood is Gaussian in the data,

.. math::

   \mathcal{L}(\boldsymbol{c}) \propto \exp\left(-\tfrac12 \chi^2(\boldsymbol{c})\right) ,

and Bayes' theorem combines it with a prior :math:`\pi(\boldsymbol{c})` on the
free coefficients:

.. math::

   P(\boldsymbol{c} \,|\, \mathcal{D}) = \frac{\mathcal{L}(\boldsymbol{c})\,
   \pi(\boldsymbol{c})}{\mathcal{Z}} , \qquad
   \mathcal{Z} = \int \mathcal{L}(\boldsymbol{c})\, \pi(\boldsymbol{c})\,
   d\boldsymbol{c} .

The prior is a product of independent uniform or Gaussian priors, one per free
coefficient (:doc:`../running/coefficients`). The evidence :math:`\mathcal{Z}` is
needed only to compare models, and only nested sampling estimates it.
Every fit reports two information criteria, which serve as cheaper model-comparison
measures:

.. math::

   {\rm AIC} = \chi^2_{\rm min} + 2\, n_{\rm free} , \qquad
   {\rm BIC} = \chi^2_{\rm min} + n_{\rm free} \ln n_{\rm dat} .

The Fisher information
----------------------

The curvature of the :math:`\chi^2` at a point :math:`\boldsymbol{c}^*`
defines the Fisher information matrix,

.. math::

   F_{ij} = \frac12 \left.\frac{\partial^2 \chi^2}{\partial c_i\, \partial c_j}
   \right|_{\boldsymbol{c}^*} .

It underlies the Hessian fit, the whitening transform and the diagnostics of
:doc:`../reports/statistics`. For a linear model it is independent of
:math:`\boldsymbol{c}^*` and equals the inverse covariance of the Gaussian
posterior.
