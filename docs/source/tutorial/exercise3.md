# Exercise 3: quadratic fits

So far all fits have been linear in the EFT expansion. Four-fermion operators
enter top-pair production with large $\mathcal{O}(\Lambda^{-4})$ corrections.
To include them, set `use_quad: True`. The posterior is then no longer
Gaussian, so the exact analytic solution no longer applies and the fit has to
sample it. The runcard switches to nested sampling with BlackJAX:

```{literalinclude} runcards/combined_quad.yaml
:language: yaml
:start-at: use_quad
:end-before: datasets
```

```{literalinclude} runcards/combined_quad.yaml
:language: yaml
:start-at: "# The two four-fermion"
```

```bash
smefit combined_quad.yaml
smefit report_quad.yaml
```

The prior now matters: the sampler explores only inside the uniform ranges.
This fit takes about ten seconds and also prints the log-evidence, $\log Z$.

```{figure} figures/contours_quad.png
:width: 480
:align: center

68% and 95% CL contours of the combined fit, linear versus quadratic.
```

```{figure} figures/histograms_quad.png
:width: 600
:align: center

Marginal posteriors of the two coefficients.
```

```{admonition} Question 3
:class: tip
- How do the bounds change when quadratic corrections are included? Why are the
  quadratic terms so important for these operators?
- `report_quad.yaml` quotes both equal-tailed (ETI) and highest-density (HDI)
  intervals. When would you expect them to differ?
- Run `combined.yaml` with `run_blackjax_fit` instead of `run_analytic_fit`.
  Does the sampler reproduce the analytic result? (Mind the prior range.)
```

## Where to go next

- [](../running/fits.md): the other fitting methods and when to use each.
- [](../reports/catalogue.md): every plot and table a report can contain.
- [](../reports/statistics.rst): Fisher information, the global information
  matrix and PCA, which tell you *which* data constrain *which* directions.
