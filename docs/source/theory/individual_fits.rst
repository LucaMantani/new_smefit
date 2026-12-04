Individual fits and scans
=========================

Individual fits
---------------

An individual (one-parameter) fit varies a single coefficient :math:`c_j`
while the other free coefficients are set to zero, their SM value. Coefficients fixed to a
value keep it. A constrained coefficient is kept when its expression depends on
:math:`c_j`, and is evaluated with the other free coefficients set to zero. Individual fits ignore the correlations between
coefficients, but they are a useful baseline for a global analysis:

- the marginalised interval of a coefficient in the global fit is, by construction,
  at least as wide as its individual interval;
- they are cheap, since each is a one-dimensional problem;
- they make it easier to compare analyses that use different operator bases,
  since individual bounds from comparable data and theory should be similar.

At :math:`\Lambda = 1` TeV and with a single coefficient switched on, the
prediction becomes

.. math::

   \sigma_m^{(\rm th)}(c_j) = \sigma_{{\rm SM},m} + c_j\,\kappa_{m,j} + c_j^2\, \widetilde{\kappa}_{m,jj} \, ,

so the :math:`\chi^2` is a quartic polynomial in :math:`c_j`. At linear order it
reduces to a parabola,

.. math::

   \chi^2(c_j) = \chi^2_0 + \frac{(c_j - \hat{c}_j)^2}{\delta c_j^2} \, ,

and the 68% and 95% intervals are where :math:`\Delta\chi^2 \le 1` and
:math:`\Delta\chi^2 \le 3.84` respectively. With quadratic corrections the
quartic can have two minima, and the interval can then split into two disjoint
pieces.

In |SMEFiT| every fitting method has an individual variant
(``run_individual_analytic_fits``, ``run_individual_ultranest_fits``, …). It
runs one full fit per free coefficient and writes each to its own folder
(:doc:`../running/scans`).

:math:`\chi^2` scans
--------------------

A scan evaluates the :math:`\chi^2` on a grid of values of one coefficient,
holding the others at zero. Nothing is fitted or sampled. A scan is a quick way
to see the shape of the likelihood along each direction: whether it is
parabolic, whether there is a second minimum, or whether it is flat.

The minimum of a scan is the best fit along that direction only. It coincides
with the global best fit only when the coefficients are uncorrelated. The
:math:`\Delta\chi^2` thresholds above give valid intervals only when the scan
is parabolic.

Mass scans
----------

For a UV model with heavy mass :math:`M` and couplings fixed, the Wilson
coefficients are functions of :math:`M`, typically :math:`c_i \propto 1/M^2`
at tree level. A mass scan evaluates :math:`\chi^2(M)` on a grid of masses. At
each point the mass is also used as the matching scale, so the RGE evolution is
recomputed from :math:`\mu_0 = M` to the scale of each data point.
