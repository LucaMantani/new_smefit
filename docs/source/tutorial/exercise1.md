# Exercise 1: a first fit

The first runcard fits the two coefficients to the $t\bar{t}Z$ and $t\bar{t}W$
cross sections measured by ATLAS and CMS:

```{literalinclude} runcards/ttV.yaml
:language: yaml
```

A runcard has a few parts:

- **Paths**: `data_path` and `theory_path` point at the experimental data and
  at the theory predictions.
- **Covariance flags**: the $\chi^2$ includes theory uncertainties
  (`use_theory_covmat`) and uses the $t_0$ prescription for multiplicative
  systematics (`use_t0`).
- **EFT order**: the predictions are truncated at linear order
  (`use_quad: False`).
- **`datasets`**: the data that enter the fit, with the perturbative order of
  each theory prediction. The `group` labels only organise the report tables.
- **`coefficients`**: the free coefficients and their priors.
- **`actions_`**: what to do. Here that is `run_analytic_fit`, the exact
  solution of the linear problem.

Run it:

```bash
smefit ttV.yaml
```

The fit takes a few seconds and prints a summary:

```text
────────────────────────────────── Fit Result ──────────────────────────────────
  n_data   = 21
  n_free   = 2
  ndof     = 19
  chi2     = 25.1329
  chi2/dof = 1.3228
  Coefficient    Best fit        Std   Type
 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  O81qq         -1.548389   1.395829   free
  O83qq         -6.073281   4.259265   free
────────────────────────────────────────────────────────────────────────────────
```

The results are written to the folder `ttV/`, named after the runcard. The
posterior samples are in `ttV/fit_results.json`.
