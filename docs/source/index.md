```{image} ../_assets/logo.png
:width: 400
:align: center
:alt: SMEFiT logo
```

# SMEFiT

SMEFiT is a Python framework for global analyses of particle physics data in the
Standard Model Effective Field Theory (SMEFT). The SMEFT is a model-independent
way to constrain, identify and parametrise deviations from the Standard Model
(SM). Because it correlates those deviations across processes, it is most
powerful in a global analysis that combines the broadest possible set of
measurements. Running such analyses is what SMEFiT is for.

This is the documentation of the current implementation, a rewrite of SMEFiT
built on [JAX](https://docs.jax.dev) and
[reportengine](https://github.com/NNPDF/reportengine):

- **Differentiable likelihood.** Every theory prediction and $\chi^2$ is a JAX
  function. Gradients, Hessians and Fisher matrices are computed exactly, and
  they run on a GPU when one is available.
- **Several inference engines behind one runcard.** These are an exact analytic
  solution for linear fits, a Gaussian (Hessian) approximation, nested
  sampling with [UltraNest](https://johannesbuchner.github.io/UltraNest/) or
  [BlackJAX](https://blackjax-devs.github.io/blackjax/), and No-U-Turn
  Hamiltonian Monte Carlo.
- **Analyses as a dependency graph.** A runcard lists *actions* (a fit, a
  table, a figure, a report), and reportengine builds and runs only what
  those actions need. The same mechanism produces reports on fits that already
  exist, without refitting anything.
- **Physics features.** These include renormalisation-group running of the Wilson
  coefficients, constraints between coefficients given as arbitrary
  expressions, external likelihoods, projections for future colliders, Bayesian
  updating of a previous fit, and Fisher-information, global-information and
  principal-component diagnostics.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Getting started
:link: getting_started/installation
:link-type: doc
Install SMEFiT, point it at the database and run a first fit in a few minutes.
:::

:::{grid-item-card} Tutorial
:link: tutorial/tutorial
:link-type: doc
Constrain two four-fermion operators with top-quark data, from a linear
analytic fit to a quadratic nested-sampling fit.
:::

:::{grid-item-card} Running fits
:link: running/runcards
:link-type: doc
Runcards, coefficients and priors, the fitting methods and their settings,
RGE running, the output a fit writes.
:::

:::{grid-item-card} Reports and diagnostics
:link: reports/reports
:link-type: doc
Plots and tables of finished fits, Fisher information, PCA and credible
intervals.
:::
::::

## Scientific publications

The SMEFiT framework has been used in the following publications:

- *A Monte Carlo global analysis of the Standard Model Effective Field Theory:
  the top quark sector*, N. P. Hartland, F. Maltoni, E. R. Nocera, J. Rojo,
  E. Slade, E. Vryonidou, C. Zhang {cite:p}`Hartland:2019bjb`.
- *Constraining the SMEFT with Bayesian reweighting*, S. van Beek,
  E. R. Nocera, J. Rojo, E. Slade {cite:p}`vanBeek:2019evb`.
- *SMEFT analysis of vector boson scattering and diboson data from the LHC
  Run II*, J. Ethier, R. Gomez-Ambrosio, G. Magni, J. Rojo
  {cite:p}`Ethier_2021`.
- *Combined SMEFT interpretation of Higgs, diboson, and top quark data from the
  LHC*, J. Ethier, G. Magni, F. Maltoni, L. Mantani, E. R. Nocera, J. Rojo,
  E. Slade, E. Vryonidou, C. Zhang {cite:p}`ethier2021combined`.
- *The automation of SMEFT-assisted constraints on UV-complete models*,
  J. ter Hoeve, G. Magni, J. Rojo, A. N. Rossia, E. Vryonidou
  {cite:p}`terHoeve:2023pvs`.
- *Mapping the SMEFT at High-Energy Colliders: from LEP and the (HL-)LHC to the
  FCC-ee*, E. Celada, T. Giani, J. ter Hoeve, L. Mantani, J. Rojo,
  A. N. Rossia, M. O. A. Thomas, E. Vryonidou {cite:p}`Celada:2024mcf`.
- *Connecting Scales: RGE Effects in the SMEFT at the LHC and Future
  Colliders*, J. ter Hoeve, L. Mantani, A. N. Rossia, J. Rojo, E. Vryonidou
  {cite:p}`terHoeve:2025gey`.
- *The Higgs trilinear coupling in the SMEFT at the HL-LHC and the FCC-ee*,
  J. ter Hoeve, L. Mantani, A. N. Rossia, J. Rojo, E. Vryonidou
  {cite:p}`Hoeve:2025yup`.

Results from these publications are collected under
[Previous studies](previous_releases/smefit20.rst).

When using the code, please cite:

- *SMEFiT: a flexible toolbox for global interpretations of particle physics
  data with effective field theories*, T. Giani, G. Magni, J. Rojo
  {cite:p}`Giani:2023gfq`.

An introductory overview of SMEFiT was presented at the following workshop:

```{raw} html
<video controls style="width:100%; max-width:700px; height:auto; display:block;">
  <source src="https://indico.cern.ch/event/1587395/attachments/3142763/5578327/GMT20250924-120121_Recording_1920x1200.mp4" type="video/mp4">
</video>
```

```{toctree}
:caption: Getting started
:maxdepth: 1
:hidden:

getting_started/installation
getting_started/local_setup
getting_started/quickstart
getting_started/ai_assistants
tutorial/tutorial
```

```{toctree}
:caption: Theory
:maxdepth: 1
:hidden:

theory/smeft
theory/likelihood
theory/fitting_methods
theory/individual_fits
```

```{toctree}
:caption: Data and theory inputs
:maxdepth: 1
:hidden:

inputs/database
inputs/data
inputs/theory_tables
inputs/covariance
inputs/projections
inputs/external_chi2
```

```{toctree}
:caption: Running fits
:maxdepth: 2
:hidden:

running/runcards
running/coefficients
running/fits
running/scans
running/rge
running/advanced
running/output
```

```{toctree}
:caption: Reports and diagnostics
:maxdepth: 2
:hidden:

reports/reports
reports/catalogue
reports/statistics
reports/dataset_table
```

```{toctree}
:caption: Sharing results
:maxdepth: 1
:hidden:

sharing/server
```

```{toctree}
:caption: Reference
:maxdepth: 1
:hidden:

reference/cli
reference/runcard_keys
reference/actions
reference/priors
reference/templates
reference/migration
API <modules/smefit>
zzz-refs
```

```{toctree}
:caption: Previous studies
:maxdepth: 1
:hidden:

previous_releases/smefit_rw
previous_releases/smefit_top
previous_releases/smefit_vbs
previous_releases/smefit20
previous_releases/smefit_uv
previous_releases/smefit30
```

```{toctree}
:caption: Collaboration
:maxdepth: 1
:hidden:

people/people
```
