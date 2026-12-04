# Reports

A report is a runcard whose actions produce plots and tables instead of a fit.
Reports serve two purposes: to look at finished fits without refitting
anything, and to diagnose a likelihood before fitting it at all (Fisher
information, PCA, scans).

## A first report

```yaml
fits:
  - {name: ttV, path: '.', label: '$t\bar{t}V$'}
  - {name: combined, path: '.', label: '$t\bar{t}V + t\bar{t}$'}

template_text: |
  # Bounds
  {@plot_coefficient_bounds_comparison@}
  {@coefficient_bounds_comparison_table@}

actions_:
  - report(main=True)
```

`template_text` is Markdown. Every `{@action@}` tag is replaced by the output
of that action: a figure, or a table. The `report` action renders the template
into `<output>/index.html`, with the figures in `<output>/figures/` (PDF and
PNG) and the tables in `<output>/tables/` (CSV). Open the HTML file in a
browser, or use `view_report` for a report on the server
([](../sharing/server.md)).

Actions can also run without a report, listed directly under `actions_:`.
They then only write their figure or table files:

```yaml
actions_:
  - plot_coefficient_bounds_comparison
  - coefficient_bounds_comparison_table
```

The [catalogue](catalogue.md) lists every plot and table.

## Finished fits: `fits:`

`fits:` loads fits that have already been run. Each entry is a fit folder name,
or a mapping:

```yaml
fits:
  - my_fit                                # looked up in smefit_results/fits/
  - name: other_fit
    path: '.'                             # the folder *containing* the fit
    label: '$\mathrm{NLO},\ \Lambda^{-4}$' # legend label (raw LaTeX: single-quote it)
    contours: gaussian                    # 2D contours: 'kde' (default) or 'gaussian'
```

A fit without `path` is looked up in `smefit_results/fits/` and downloaded from
the server if it is not there yet. `label` names the fit in legends and table
headings. Without one, the fit's name is used.

A report on fits needs no `datasets` or `coefficients` of its own.

## Running an action once per fit

Comparison actions take the whole `fits:` list and go anywhere in the
template. Their names end in `_comparison`. Single-fit actions run once per
fit inside a `with` block:

```yaml
template_text: |
  # All fits on one figure
  {@plot_posterior_contours_comparison@}

  # One section per fit
  {@with fits@}
  ## {@fit@}
  {@plot_posterior_correlations@}
  {@coefficient_bounds_table@}
  {@endwith@}
```

`{@fit@}` writes the name of the current fit. Use it as a heading, or the
outputs of the different fits follow one another with nothing to tell them
apart. `{@fits plot_posterior_correlations@}` is the one-line form, without
headings. Under `actions_:` the same is `- fits plot_posterior_correlations`.
Output files are named after the fit, e.g.
`figures/<fit>_plot_posterior_correlations.png`.

## A fit's own setup: `fitcontext`

Some actions need the likelihood, not just the samples: the Fisher
information, PCA, the data–theory comparison, the $\chi^2$ per dataset.
`fitcontext` rebuilds each fit's likelihood from its stored runcard:

```yaml
fits:
  - {name: combined, path: '.'}
pca_settings: {}

template_text: |
  {@with fits::fitcontext@}
  ## {@fit@}
  {@plot_fisher_diagonals_heatmap@}
  {@plot_global_information_heatmap@}
  {@plot_pca_spectrum@}
  {@plot_data_theory_comparison@}
  {@endwith@}
actions_:
  - report(main=True)
```

- The fit's datasets (with their `group:` labels), coefficients, paths,
  covariance flags, `max_scale`, `rge`, `external_chi2` and `bayesian_update`
  are taken from its runcard. Everything else, such as `params_to_plot`,
  `latex_labels` or `pca_settings`, comes from the report runcard.
- The likelihood is evaluated at the fit's stored best-fit point. For a sampler
  fit, that is the best sample.
- The fit's database must be available locally, with unchanged files: the
  inputs are checked against the fit's `input/manifest.json`. The stored RGE
  matrix is reused.
- Individual fits are refused. Their best-fit values are not one point of the
  likelihood.
- With a single `fit:` key instead of a `fits:` list, the namespace is
  `fitcontext` alone.

Without `fitcontext`, the same actions use the report runcard's own
`datasets` and `coefficients`. This is how to study a likelihood without
fitting it. The Fisher chain then evaluates at the gradient-descent best fit,
or at the baseline point with `gradient_descent_settings: {sm_solution: True}`
(template `report.yaml`).

## A fit in its principal components: `pcabasis`

Nested inside `fitcontext`, `pcabasis` rotates a fit into the principal
components of its own Fisher matrix ([](statistics.rst)). The ordinary actions
then report on the components instead of the coefficients:

```yaml
template_text: |
  {@with fits::fitcontext@}
  {@with pcabasis@}
  {@plot_coefficient_bounds@}
  {@plot_posterior_correlations@}
  {@fisher_diagonals_normalised@}
  {@endwith@}
  {@endwith@}
```

The rows are `PC1`, `PC2`, …, strongest first. The Fisher table then says which
datasets fix each component. Correlations between components that remain in
the posterior come from quadratic terms or from prior edges, which the PCA does
not see. Each fit has its own components, so there is no comparison across fits.
Template: `pca_posterior.yaml`.

## Common settings

These keys are read by every action that takes them, so the figures and tables
of one report agree:

`params_to_plot: [OtG, OpQM, ...]`
: restrict to these coefficients, in this order. Each fit keeps the ones it
  has. A list that matches nothing in any fit is an error. Inside `pcabasis`,
  name components: `[PC1, PC2]`.

`latex_labels: {OtG: '$c_{tG}^{\rm new}$', top: '$t\bar{t}$'}`
: override how a coefficient, a dataset or a group is written. Without an
  entry, coefficients get their built-in label and other names are typeset as
  they are written.

`bounds_levels: [68, 95]`
: the credible levels, in percent.

`interval_types: [eti, hdi]`
: equal-tailed and/or highest-density intervals ([](statistics.rst)).

`round_val: 3`
: the number of decimals in tables.

## Configuring an action

Every keyword parameter of an action can be set from the runcard
([](../reference/actions.md) lists them), in two ways:

```yaml
cmap: PuOr                 # top-level: applies to every action that takes it
template_text: |
  {@plot_posterior_correlations(value_fmt="{:.3f}", colorbar=False)@}
```

An action argument wins over a top-level key. Three pitfalls:

- An argument that is not a parameter of the action is **silently ignored**.
  Check the spelling against the signature.
- The same action cannot appear twice with different arguments: both
  calls produce one output, with the first set of arguments.
- Lists cannot be written as action arguments, because the template splits
  arguments on commas. Write them as top-level keys
  (`bounds_levels: [68, 95, 99.7]`).
