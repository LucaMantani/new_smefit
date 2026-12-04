---
html_theme.sidebar_secondary.remove: true
---

```{image} ../_assets/logo.png
:width: 360
:align: center
:class: landing-logo
:alt: SMEFiT
```

:::{div} landing-tagline
A Python framework for global analyses of particle physics data in the
Standard Model Effective Field Theory.
:::

The SMEFT is a model-independent way to constrain, identify and parametrise
deviations from the Standard Model (SM). Because it correlates those deviations
across processes, it is most powerful in a global analysis that combines the
broadest possible set of measurements. Running such analyses is what SMEFiT is
for. This is the documentation of the current implementation, built on
[JAX](https://docs.jax.dev) and [reportengine](https://github.com/NNPDF/reportengine).

::::{grid} 1 2 2 2
:gutter: 3
:class-container: landing-features

:::{grid-item}
**{octicon}`graph` Differentiable likelihood**
Every prediction and $\chi^2$ is a JAX function: exact gradients, Hessians and
Fisher matrices, on a GPU when one is available.
:::

:::{grid-item}
**{octicon}`zap` Several inference engines**
Exact analytic fits, the Hessian approximation, nested sampling with UltraNest
or BlackJAX, and NUTS Hamiltonian Monte Carlo, behind one runcard.
:::

:::{grid-item}
**{octicon}`git-merge` Analyses as a graph**
A runcard lists actions; reportengine runs only what they need, and reports on
existing fits without refitting.
:::

:::{grid-item}
**{octicon}`beaker` Physics features**
RGE running, constraints between coefficients, external likelihoods,
projections, Bayesian updating, Fisher and PCA diagnostics.
:::
::::

## Where to start

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} {octicon}`rocket` Getting started
:link: getting_started/index
:link-type: doc
Install SMEFiT, point it at the database and run a first fit in a few minutes.
:::

:::{grid-item-card} {octicon}`mortar-board` Tutorial
:link: tutorial/tutorial
:link-type: doc
Constrain four-fermion operators with top-quark data, from a linear analytic
fit to a quadratic nested-sampling fit.
:::

:::{grid-item-card} {octicon}`play` Running fits
:link: running/index
:link-type: doc
Runcards, coefficients and priors, fitting methods, scans, RGE running and the
output a fit writes.
:::

:::{grid-item-card} {octicon}`graph` Reports
:link: reports/index
:link-type: doc
Plots and tables of finished fits, Fisher information, PCA and credible
intervals.
:::

:::{grid-item-card} {octicon}`book` Theory
:link: theory/index
:link-type: doc
The SMEFT expansion, the likelihood and the fitting methods.
:::

:::{grid-item-card} {octicon}`list-unordered` Reference
:link: reference/index
:link-type: doc
Every runcard key and action, the template runcards, the CLI and the Python
API.
:::
::::

## Citing SMEFiT

When using the code, please cite
*SMEFiT: a flexible toolbox for global interpretations of particle physics data
with effective field theories*, T. Giani, G. Magni, J. Rojo
{cite:p}`Giani:2023gfq`. The studies SMEFiT has been used for are listed under
[About](about.md).

```{toctree}
:hidden:

getting_started/index
Tutorial <tutorial/tutorial>
inputs/index
running/index
reports/index
theory/index
reference/index
about
```
