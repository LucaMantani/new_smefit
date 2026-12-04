Fitting methods
===============

|SMEFiT| offers several ways to obtain the posterior of :doc:`likelihood`. They
range from an exact closed-form solution to general-purpose samplers. This page
describes what each one computes and when it is valid. :doc:`../running/fits`
explains how to run them.

.. list-table::
   :header-rows: 1
   :widths: 22 30 24 24

   * - Method
     - Posterior
     - Evidence :math:`\mathcal{Z}`
     - Valid for
   * - Analytic
     - exact Gaussian
     - no
     - linear models only
   * - Hessian
     - Gaussian approximation at the minimum
     - no
     - any model, approximate
   * - Nested sampling (UltraNest, BlackJAX)
     - samples of the exact posterior
     - yes
     - any model, including multimodal posteriors
   * - NUTS (BlackJAX)
     - samples of the exact posterior
     - no
     - smooth, unimodal posteriors

Analytic solution
-----------------

When the predictions are linear in the free parameters, which requires
``use_quad: False`` and only linear constraints between coefficients, the
:math:`\chi^2` is a quadratic form. Its minimum and covariance then follow in
closed form. With :math:`J_{mi} = \partial \sigma^{(\rm th)}_m / \partial c_i`
the Jacobian of the predictions and
:math:`\Delta_m = \sigma^{(\rm exp)}_m - \sigma^{(\rm th)}_m(\boldsymbol{0})`
the residuals at the SM,

.. math::

   \hat{\boldsymbol{c}} = \left(J^T {\rm cov}^{-1} J\right)^{-1} J^T {\rm cov}^{-1}\, \boldsymbol{\Delta} ,
   \qquad
   {\rm Cov}(\hat{\boldsymbol{c}}) = \left(J^T {\rm cov}^{-1} J\right)^{-1} = F^{-1} .

The posterior is then exactly the Gaussian :math:`\mathcal{N}(\hat{\boldsymbol{c}}, F^{-1})`, from
which ``n_samples`` samples are drawn. The Jacobian is computed by automatic
differentiation, so the RGE evolution and linear constraints between
coefficients are handled with no extra work.

The method is exact and takes seconds, but it does not use the prior:
the result is the Gaussian likelihood alone, as if the priors were infinitely
wide. It fails when :math:`F` is singular, that is when the data leave a flat
direction. It cannot be used with quadratic corrections, nonlinear constraints
or external likelihoods.

Hessian (Laplace) approximation
-------------------------------

For a nonlinear model the posterior near its peak is approximated by a
Gaussian. The minimum :math:`\hat{\boldsymbol{c}}` is found by gradient descent
with an `optax <https://optax.readthedocs.io>`_ optimiser, and the covariance
is the inverse of the Fisher matrix at that point:

.. math::

   P(\boldsymbol{c}\,|\,\mathcal{D}) \approx
   \mathcal{N}\!\left(\hat{\boldsymbol{c}},\, F(\hat{\boldsymbol{c}})^{-1}\right),
   \qquad F_{ij}(\hat{\boldsymbol{c}}) = \frac12 \left.\frac{\partial^2\chi^2}{\partial c_i \partial c_j}\right|_{\hat{\boldsymbol{c}}} .

This method is cheap, and exact for linear models. It misses everything a
Gaussian cannot describe: skewed or multimodal posteriors, such as the
degenerate minima that quadratic corrections often create, and truncation by
the prior.

Nested sampling
---------------

Nested sampling :cite:`Skilling:2006gxv` computes the evidence

.. math::

   \mathcal{Z} = \int \mathcal{L}(\boldsymbol{c})\, \pi(\boldsymbol{c})\, d\boldsymbol{c}

and produces samples of the posterior as a by-product. It reduces this
:math:`n`-dimensional integral to a one-dimensional one over the *prior mass*

.. math::

   X(\lambda) = \int_{\mathcal{L}(\boldsymbol{c}) > \lambda} \pi(\boldsymbol{c})\, d\boldsymbol{c} ,

the fraction of the prior volume with likelihood above :math:`\lambda`, which
decreases monotonically from 1 to 0 as :math:`\lambda` grows. Writing
:math:`\mathcal{L}(X)` for the inverse function,

.. math::

   \mathcal{Z} = \int_0^1 \mathcal{L}(X)\, dX .

The algorithm draws :math:`N_{\rm live}` *live points* from the prior.
At each iteration it removes the point with the lowest likelihood
:math:`\mathcal{L}_k` and replaces it with a new prior draw subject to
:math:`\mathcal{L} > \mathcal{L}_k`. The prior mass then shrinks
geometrically, :math:`X_k \simeq e^{-k/N_{\rm live}}`, so the discarded *dead
points* trace :math:`\mathcal{L}(X)` and the integral becomes a weighted sum.
Each dead point, weighted by :math:`\mathcal{L}_k \Delta X_k`, is a sample of
the posterior. The run stops once the live points can no longer change
:math:`\mathcal{Z}` appreciably.

|SMEFiT| offers two implementations:

- **UltraNest** :cite:`Buchner:2021cql,Buchner_2019` (``run_ultranest_fit``)
  draws new points with region sampling or slice sampling. It is a robust,
  well-tested reference that runs on the CPU.
- **BlackJAX** :cite:`Cabezas:2024blackjax` (``run_blackjax_fit`` with
  ``algorithm: nested_sampling``) uses nested *slice* sampling. It replaces a
  fraction ``delete_fraction`` of the live points at every iteration, each with
  ``repeats`` :math:`\times n` slice-sampling steps. The whole algorithm is
  vectorised in JAX, so it runs on GPUs. It stops when the evidence still held
  by the live points, :math:`\log Z_{\rm live} - \log Z`, falls below
  ``log_precision``.

After a BlackJAX run, |SMEFiT| uses ``anesthetic`` :cite:`Handley:2019mfs` to
compute diagnostics of the run. Among them are the prior-to-posterior compression
:math:`D_{\rm KL}` (in nats), which sets the expected run length
:math:`N_{\rm live} D_{\rm KL}`, and the Bayesian model dimensionality
:math:`d_G` :cite:`Handley:2019pqx`. The dimensionality counts the directions
the likelihood actually constrains: a value well below :math:`n_{\rm free}`
signals flat directions.

Choice of prior volume
~~~~~~~~~~~~~~~~~~~~~~

Nested sampling explores the prior, so the prior ranges matter. A range that
is too wide slows the sampler down, because most of the volume has negligible
likelihood. A range that is too narrow cuts away part of the posterior and
biases the result. A common range for all coefficients should be avoided, since
their sensitivities differ by orders of magnitude. A practical strategy is to
start from the individual bounds (:doc:`individual_fits`), or from a Hessian
fit, and widen the ranges until every marginal posterior falls to zero well
inside its prior. Alternatively, use whitening (below), which sets the scale of
each direction from the data.

No-U-Turn Hamiltonian Monte Carlo
---------------------------------

Hamiltonian Monte Carlo treats :math:`-\log P(\boldsymbol{c}\,|\,\mathcal{D})`
as a potential energy and simulates the motion of a particle on it. It uses the gradient of the
:math:`\chi^2`, which JAX computes exactly, to propose distant points that are
still accepted with high probability. The No-U-Turn Sampler (NUTS)
:cite:`Hoffman:2011ukg` picks the trajectory length by itself. BlackJAX runs it
(``algorithm: nuts``) with ``num_chains`` independent chains in parallel, each
started from its own prior draw. A warmup phase of ``num_warmup`` draws tunes
the step size and a diagonal mass matrix, and its draws are discarded. Bounded priors are mapped
to an unconstrained space through a logit transformation, so the integrator
never hits the walls of a uniform prior.

For a smooth, unimodal posterior with many parameters, NUTS typically reaches a
given number of effective samples much faster than nested sampling. It gives no
evidence, and it can miss modes. Convergence is checked with the
rank-normalised split :math:`\widehat{R}` and the bulk and tail effective
sample sizes :cite:`Vehtari:2021rhat`: :math:`\widehat{R} < 1.01` and no
divergent transitions are the usual requirements. :doc:`../running/fits`
explains how to read the diagnostics file.

Whitening
---------

A global fit often constrains some directions in coefficient space many
orders of magnitude more tightly than others. Both samplers handle such
badly conditioned posteriors poorly. Whitening reparametrises the free
coefficients so that the likelihood is approximately isotropic. Let :math:`H` be the
Hessian of the :math:`\chi^2` at a centre point :math:`\boldsymbol{c}_0`,
regularised by a small :math:`\epsilon`. Its Cholesky factorisation is

.. math::

   H + \epsilon\, \mathbb{1} = L L^T ,

and the fit samples the whitened coordinates :math:`\boldsymbol{c}_w`, defined by

.. math::

   \boldsymbol{c} = L^{-T} \boldsymbol{c}_w + \boldsymbol{c}_0 ,

each with a uniform prior :math:`[-\sigma_{\rm prior}, \sigma_{\rm prior}]`.
For a linear model, the posterior in these coordinates is a unit Gaussian.
The centre :math:`\boldsymbol{c}_0` is the baseline point (zero by default) or
the gradient-descent best fit. The samples are transformed back to physical
coefficients before they are stored.

The whitened prior replaces the priors given in the runcard. A direction the
data do not constrain gets its scale from :math:`\epsilon` alone, so its prior
reaches out to about :math:`\sigma_{\rm prior}/\sqrt{\epsilon}`. |SMEFiT| logs
how many such directions there are.

Bayesian updating
-----------------

The posterior of one fit can serve as the prior of the next:

.. math::

   \pi_2(\boldsymbol{c}) = P(\boldsymbol{c}\,|\,\mathcal{D}_1) \propto
   \mathcal{L}_1(\boldsymbol{c})\, \pi_1(\boldsymbol{c}) .

|SMEFiT| does not approximate :math:`P(\boldsymbol{c}\,|\,\mathcal{D}_1)` from
its samples. It rebuilds the first fit's likelihood from that fit's stored
runcard and uses :math:`\log \pi_1 + \log \mathcal{L}_1` exactly. The result
is therefore identical to a joint fit to :math:`\mathcal{D}_1 \cup \mathcal{D}_2`,
as long as the two datasets share no correlated systematics. The updated
prior is not normalised by :math:`\mathcal{Z}_1`, so the :math:`\log Z` of an
update cannot be read directly as :math:`P(\mathcal{D}_2\,|\,\mathcal{D}_1)`.
