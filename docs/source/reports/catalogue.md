# Catalogue of plots and tables

Every figure on this page was made by SMEFiT from the fits of the
[tutorial](../tutorial/tutorial.md). Actions whose names end in `_comparison`
take the whole `fits:` list. The others take one fit, inside
`{@with fits@}` ([](reports.md)). [](../reference/actions.md) gives the full
signature of each action, and every keyword in it can be set from the runcard.

## Posterior distributions

`plot_posterior_contours` / `plot_posterior_contours_comparison`
: pairwise 2D credible contours, as a corner plot, at the `bounds_levels`. Each
  fit's `contours:` option draws them as KDE contours (`kde`, the default) or as
  ellipses from the sample covariance (`gaussian`, faithful only for a Gaussian
  posterior). `hatch` toggles the hatching. Template: `posterior_contours.yaml`.

```{image} ../tutorial/figures/contours_quad.png
:width: 380
```

`plot_posterior_histograms` / `plot_posterior_histograms_comparison`
: the marginal posterior of every free and constrained coefficient, one panel
  each, normalised. `n_bins`, `n_cols`, and for the comparison `shared_bins`
  to give every fit the same bins. Template: `posterior_histograms.yaml`.

```{image} ../tutorial/figures/histograms_quad.png
:width: 500
```

`plot_posterior_correlations`
: the correlation matrix of the free coefficients, annotated with its values.
  The colour scale is fixed to $[-1, 1]$; `cmap`, `value_fmt` and `colorbar`
  can be set. Template: `posterior_correlations.yaml`.

```{image} figures/correlations.png
:width: 320
```

## Bounds

`coefficient_bounds_table` / `coefficient_bounds_comparison_table`
: the credible intervals of every free coefficient at each of the
  `bounds_levels`, for each of the `interval_types`. A multimodal HDI is written
  as a union of pieces. Template: `coefficient_bounds_table.yaml`.

`plot_coefficient_bounds` / `plot_coefficient_bounds_comparison`
: the same intervals as horizontal bars, thick for the first level and thin for
  the second, one row per coefficient. `x_log` with `lin_thr` gives a symlog
  axis; `x_min`/`x_max` set its range. With `rescale_bounds` (the default, on a
  linear axis), a row that reaches much less far from zero than the widest one
  is multiplied by a power of ten, written in its label, so that bounds decades
  apart stay readable on one axis. One figure per interval type. Template:
  `coefficient_bounds_plot.yaml`.

```{image} figures/bounds_comparison.png
:width: 600
```

`plot_mass_reach` / `plot_mass_reach_comparison`
: the scale $\Lambda/\sqrt{|c_i|}$ probed for each coefficient, computed from the
  half-width of its credible interval ([](statistics.md)). Template:
  `mass_reach_plot.yaml`.

```{image} figures/mass_reach_comparison.png
:width: 420
```

## Fit quality

`datasets_chi2_comparison_table`
: $\chi^2/N_{\rm dat}$ of every dataset at each fit's best fit and at its
  baseline (the SM, unless `baseline_value` is set), in blocks by `group` with a
  total for each group and an overall total. `show_baseline_chi2: false` drops
  the baseline columns. Each dataset is evaluated on its own covariance block.
  Template: `datasets_chi2_table.yaml`.

`data_groups_chi2_comparison_table`
: the same with only the group totals.

`plot_data_theory_comparison`
: for each dataset, the data with their uncertainties against the SM and the
  EFT at the fit's posterior, with a ratio panel. Needs `fitcontext`. Template:
  `data_theory_comparison.yaml`.

```{image} figures/data_theory.png
:width: 420
```

## Sensitivity: Fisher information and PCA

[](statistics.md) defines these quantities. They need a likelihood: use them
under `fitcontext`, or with the report runcard's own datasets and
coefficients.

`fisher_diagonals_normalised`, `plot_fisher_diagonals_heatmap`
: the share of each coefficient's Fisher information carried by each dataset or
  `group`, with the other coefficients held fixed. Rows sum to 100%.

```{image} figures/fisher_heatmap.png
:width: 380
```

`global_information_table`, `plot_global_information_heatmap`
: the share of each coefficient's variance *in the global fit* owed to each
  source, with the other coefficients marginalised over. Rows sum to 100%.

```{image} figures/gim_heatmap.png
:width: 380
```

`pca_spectrum`, `plot_pca_spectrum`, `pca_components`, `plot_pca_components_heatmap`, `run_pca`
: the eigenvalues and eigenvectors of the Fisher matrix: which combinations of
  coefficients the data constrain, and which they leave flat. Requires a
  `pca_settings:` block, which may be empty. `run_pca` prints the analysis and
  writes `pca.json`. Templates: `pca.yaml`, `pca_posterior.yaml`.

```{image} figures/pca_spectrum.png
:width: 340
```

```{image} figures/pca_components.png
:width: 340
```

## Scans

`chi2_scan_table`, `plot_chi2_scan`
: the $\chi^2$ along each free coefficient with the others at zero
  ([](../running/scans.md)).

```{image} figures/chi2_scan.png
:width: 340
```

`mass_scan_table`
: the $\chi^2$ as a function of a UV mass. Template: `mass_scan.yaml`.

## Datasets

`dataset_table`, `write_dataset_table`
: the datasets of the runcard with their description, number of points,
  luminosity and reference. As a report table, or as a LaTeX table for a paper
  ([](dataset_table.md)).

## Utilities

`chi2_timing`, `time_chi2_vec`
: benchmark the likelihood, single and vectorised evaluation. Template:
  `time_likelihood.yaml`.
