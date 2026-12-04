# Quickstart

This page runs the smallest complete analysis: a linear fit of two Higgs-sector
coefficients to LEP data. It assumes SMEFiT is installed and
`smefit_setup_local` has been run ([](installation.md), [](local_setup.md)).

## 1. Copy a template runcard

Every analysis is described by a YAML *runcard*. The repository ships one
template per kind of analysis in `template_runcards/` (see
[](../reference/templates.md)). Copy one rather than editing it in place:

```bash
cp template_runcards/analytical_fit.yaml my_first_fit.yaml
```

```{literalinclude} ../../../template_runcards/analytical_fit.yaml
:language: yaml
```

`data_path: smefit_database/commondata` is a *prefix path*: `smefit_database`
is replaced by the location recorded in `.config/paths.yaml`. A runcard
written this way works unchanged on any machine where `smefit_setup_local` has
been run.

## 2. Run it

```bash
smefit my_first_fit.yaml
```

SMEFiT loads the datasets and theory predictions, builds the covariance matrix
and computes the RGE evolution from $\mu_0 = 10$ TeV down to the scale of each
data point. Then it solves the linear fit exactly:

```text
────────────────────────────────── Fit Result ──────────────────────────────────
  n_data   = 41
  n_free   = 2
  ndof     = 39
  chi2     = 41.3738
  chi2/dof = 1.0609

  Coefficient    Best fit        Std   Type
 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  OpD           -0.002269   0.023668   free
  OpWB          -0.000939   0.007656   free

────────────────────────────────────────────────────────────────────────────────
```

## 3. Look at the output

The results go into a folder named after the runcard (`-o DIR` picks another):

```text
my_first_fit/
  fit_results.json   # best fit, std, chi2, posterior samples, ...
  input/             # copy of the runcard, lockfile, hashes of every input file
  rge_matrix.pkl     # the RGE matrices, reusable by later runs
  figures/ tables/   # filled by plotting and table actions
```

Load the fit in Python:

```python
from smefit.fit_result import Fit

fit = Fit.from_folder("my_first_fit")
print(fit.confidence_bounds(95, "eti"))  # {'OpD': [(low, high)], 'OpWB': [...]}
```

[](../running/output.md) describes every file and every field of
`fit_results.json`.

## 4. Make a plot

A report runcard plots finished fits without refitting anything:

```yaml
fits:
  - {name: my_first_fit, path: '.'}

template_text: |
  # My first fit
  {@plot_posterior_contours_comparison@}
  {@coefficient_bounds_comparison_table@}

actions_:
  - report(main=True)
```

```bash
smefit my_report.yaml
open my_report/index.html
```

## Next steps

- Work through the [tutorial](../tutorial/tutorial.md).
- Read [](../running/runcards.md) and [](../running/fits.md) to choose datasets,
  coefficients and a fitting method.
- Look up datasets and operators in the database: [](../inputs/database.md).
