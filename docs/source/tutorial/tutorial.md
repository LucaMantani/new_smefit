# Tutorial: four-fermion operators and top-quark data

*Based on the SMEFiT tutorial by Jaco ter Hoeve.*

This tutorial studies how different measurements constrain a two-dimensional
slice of the SMEFT parameter space. It goes from a linear fit that is solved
exactly to a quadratic fit sampled with nested sampling, and it uses the report
actions to compare the fits. Each fit runs in seconds on a laptop.

You need SMEFiT installed and the database configured, see [](../getting_started/installation.md)
and [](../getting_started/local_setup.md). Download the runcards into a working
directory and run everything from there:

| Runcard | Exercise |
|---|---|
| {download}`ttV.yaml <runcards/ttV.yaml>` | 1 — $t\bar{t}Z$ and $t\bar{t}W$ |
| {download}`tt_mtt.yaml <runcards/tt_mtt.yaml>` | 2 — $t\bar{t}$ invariant-mass distributions |
| {download}`combined.yaml <runcards/combined.yaml>` | 2B — both together |
| {download}`report_linear.yaml <runcards/report_linear.yaml>` | report comparing exercises 1 and 2 |
| {download}`combined_quad.yaml <runcards/combined_quad.yaml>` | 3 — quadratic corrections |
| {download}`report_quad.yaml <runcards/report_quad.yaml>` | report comparing linear and quadratic |

## The operators

Consider the four-fermion Wilson coefficients $c_{Qq}^{1,8}$ and
$c_{Qq}^{3,8}$, defined as

$$
\begin{aligned}
c_{Qq}^{1,8} &= c_{qq}^{1(i33i)} + 3 c_{qq}^{3(i33i)} \, , \\
c_{Qq}^{3,8} &= c_{qq}^{1(i33i)} - c_{qq}^{3(i33i)} \, ,
\end{aligned}
$$

with the corresponding operators on the right-hand side given by

$$
\begin{aligned}
\mathcal{O}_{qq}^{1(i33i)} &= \left(\bar{q}_i\gamma^\mu Q \right)\left(\bar{Q} \gamma_\mu q_i\right) , \\
\mathcal{O}_{qq}^{3(i33i)} &= \left(\bar{q}_i\gamma^\mu \tau^I Q \right)\left(\bar{Q} \gamma_\mu \tau^I q_i\right) .
\end{aligned}
$$

Here $q_i$ and $Q$ are the light ($i=1,2$) and heavy quark $SU(2)$ doublets, and
the $\tau^I$ are the Pauli matrices. In SMEFiT these coefficients are called
`O81qq` and `O83qq`.

```{admonition} Question 0
:class: tip
Do $\mathcal{O}_{qq}^{1(ijkl)}$ and $\mathcal{O}_{qq}^{3(ijkl)}$ define valid
SMEFT operators at dimension six? Why?
```

These operators modify processes measured at the LHC. The goal of the
exercises is to bound their coefficients and check whether the data are
compatible with the SM.

## Exercise 1: our first fit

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

## Exercise 2: adding more measurements

The same operators also modify top-quark pair production. The runcard
`tt_mtt.yaml` replaces the $t\bar{t}V$ data with differential measurements in
the invariant mass of the top pair. Apart from the `datasets` list it is
identical to the first one.

```bash
smefit tt_mtt.yaml
```

To compare the two fits, write a *report runcard*. A report runcard fits
nothing. It lists finished fits under `fits:` and the plots and tables to make
of them:

```{literalinclude} runcards/report_linear.yaml
:language: yaml
```

Each `{@...@}` tag in `template_text` is an action whose output is placed in an
HTML report. Run `smefit combined.yaml` first (see question 2B), then the
report:

```bash
smefit combined.yaml
smefit report_linear.yaml
```

Open `report_linear/index.html` to view the report. The figures are also saved
in `report_linear/figures/` and the tables as CSV files in
`report_linear/tables/`.

```{figure} figures/contours_linear.png
:width: 480
:align: center

95% CL contours from the $t\bar{t}V$ data, the $t\bar{t}$ data, and both together.
```

```{admonition} Questions 1 and 2A
:class: tip
- What do you notice about each dataset's constraint on the two operators?
  Which direction does each one leave unconstrained?
- Can the SM be excluded with either dataset alone?
- What options are there to constrain this two-dimensional parameter space further?
  Name at least three.
```

```{admonition} Question 2B
:class: tip
Write the combined runcard yourself from the two you have. Then compare it with
{download}`combined.yaml <runcards/combined.yaml>`. What does the combination
tell you about the interplay between the two classes of measurement?
```

The bounds table in the report quantifies how complementary the two sets are:

| | $t\bar{t}V$ | $t\bar{t}\ (m_{t\bar{t}})$ | combined |
|---|---|---|---|
| $c_{Qq}^{1,8}$, 95% CL | $[-4.25, 1.21]$ | $[-12.48, 1.38]$ | $[-0.99, -0.03]$ |
| $c_{Qq}^{3,8}$, 95% CL | $[-14.49, 2.25]$ | $[-11.66, 53.35]$ | $[-4.65, -1.06]$ |

The combined bounds are much tighter than those of either dataset alone. The
report's `datasets_chi2_comparison_table` gives the $\chi^2$ per data point of
every dataset, at each fit's best fit and at the SM. Use it to check that the
combination does not create tension with either dataset.

## Exercise 3: quadratic fits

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
- [](../reports/statistics.md): Fisher information, the global information
  matrix and PCA, which tell you *which* data constrain *which* directions.
