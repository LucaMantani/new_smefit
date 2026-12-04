# Exercise 2: more measurements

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
