# Migrating from the previous SMEFiT

The current SMEFiT is a rewrite of the code released as `smefit_release`
(SMEFiT 2.0 and 3.0). The physics inputs are the same: the database format of
commondata and theory files is unchanged. The interface is different. This page
maps the old commands and runcard keys onto the new ones.

## Commands

Every analysis is now a single `smefit runcard.yaml`. What to do is written in
the runcard, under `actions_:`, instead of being chosen by a mode on the
command line.

| Before | Now |
|---|---|
| `smefit A runcard.yaml` | `actions_: [run_analytic_fit]` |
| `smefit NS runcard.yaml` | `actions_: [run_ultranest_fit]`, or `run_blackjax_fit` |
| `smefit MC …` and `smefit POSTFIT …` | removed: use `run_blackjax_fit` (nested sampling or NUTS) or `run_hessian_fit` |
| `smefit R report.yaml` | a report runcard: `fits:`, `template_text`, `actions_: [report(main=True)]` ([](../reports/reports.md)) |
| `smefit SCAN runcard.yaml` | `actions_: [chi2_scan_table, plot_chi2_scan]`, or `mass_scan_table` ([](../running/scans.md)) |
| `smefit PROJ --lumi L --noise L1 --seed S` | `pseudodata_settings: {lumi_new: L, noise: L1, seed: S}` and `actions_: [write_pseudodata]` ([](../inputs/projections.md)) |
| `smefit RGE runcard.yaml` | `actions_: [rge_matrix]` |
| `--float32` | `-f32` |
| `--rotate_to_pca` | reporting in the PCA basis: `fits::fitcontext::pcabasis` ([](../reports/reports.md)). For better-conditioned sampling, use `whitening:`. |

## Runcard keys

| Before | Now |
|---|---|
| `result_ID`, `result_path` | the output folder: `-o DIR`, default the runcard name |
| `default_order`, `order` | `order` on every dataset entry |
| `cutoff_scale` | `max_scale`, global or per dataset |
| `OpX: {min: -1, max: 1}` | `OpX: {free: True, prior: {dist: uniform, low: -1, high: 1}}` |
| `OpX: {constrain: True, value: 2.0}` | `OpX: {free: False, value: 2.0}` |
| `OpX: {constrain: [{OpA: 0.5}, {OpB: -1.0}]}` | `OpX: {free: False, vars: [OpA, OpB], expr: "0.5*OpA - 1.0*OpB"}` |
| `constrain: [{m: [0.24, -2]}]` (coefficient × power of a parameter) | `expr: "0.24 * m**-2"` |
| `uv_couplings: True` | not needed: any free parameter can be used in expressions |
| `m: {is_mass: True, …}` | a mass scan with one free parameter ([](../running/scans.md)) |
| `single_parameter_fits: True` | `run_individual_*_fits` actions |
| `nlive`, `lepsilon`, `target_evidence_unc`, … | `ultranest_settings` (`ReactiveNS_settings`, `Run_settings`, `SliceSampler_settings`) |
| `mc_minimiser`, `restarts`, `chi2_threshold` | removed, with the MC method |
| `n_samples` | top-level `n_samples` (`hessian_settings.n_samples` for the Hessian fit) |
| `bounds` | removed: set the prior ranges |
| `pairwise_fits` | removed |
| `rot_to_fit_basis`, `use_multiplicative_prescription` | removed |
| `data_path: /abs/path/commondata` | still works. Prefer `smefit_database/commondata` ([](../getting_started/local_setup.md)) |

## Output

| Before | Now |
|---|---|
| `posterior.json` (`{coefficient: [samples]}`) | `fit_results.json`: samples under `samples`, with the best fit, $\chi^2$, evidence and more ([](../running/output.md)) |
| `fit_results.json` of single-parameter fits | `individual_fits/<coefficient>/fit_results.json` and a summary `fit_results.json` |

## Reports

Report runcards no longer have fixed sections. Each plot or table is an action,
placed where you want it in `template_text`:

| Before | Now |
|---|---|
| `result_IDs`, `fit_labels`, `result_path` | `fits: [{name: …, label: …, path: …}]` |
| `name`, `report_path` | the output folder |
| `coeff_info` (LaTeX names by class) | built-in labels; override with `latex_labels:`. Order and selection with `params_to_plot:` |
| `data_info` (datasets by group) | `group:` on each dataset entry of the *fit* runcard |
| `coefficients_plots: {scatter_plot, confidence_level_bar, …}` | `plot_coefficient_bounds(_comparison)`, `plot_mass_reach(_comparison)` |
| `contours_2d` | `plot_posterior_contours(_comparison)` |
| `posterior_histograms` | `plot_posterior_histograms(_comparison)` |
| `correlations` | `plot_posterior_correlations` |
| `PCA` | `pca_spectrum`, `pca_components`, `plot_pca_*`, and `pcabasis` |
| `fisher` | `fisher_diagonals_normalised`, `plot_fisher_diagonals_heatmap`, and the new global information matrix |
| `chi2_plots` | `datasets_chi2_comparison_table`, `data_groups_chi2_comparison_table`, `plot_data_theory_comparison` |
| `table` | `coefficient_bounds_table`, `coefficient_bounds_comparison_table` |

## External likelihoods

The class interface is almost the same: the constructor still takes
`coefficients` and `rge_dict`, followed by the runcard's extra keys. The
differences:

- `coefficients` is a `CoefficientGroup`, with `names` and `free_names`, and
  no longer a `CoefficientManager`;
- `compute_chi2` receives the array of **free** coefficients, in the order
  `coefficients.free_names`, and must be written in JAX;
- the instance must set an integer `num_data`;
- to support energy cuts, the constructor takes `max_scale`.

See [](../inputs/external_chi2.md).
