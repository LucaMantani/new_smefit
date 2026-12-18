---
name: smefit-analysis
description: Use this skill when running smefit fits or analyses from the command line, interpreting fit output (fit_results.json, posterior samples, chi2, log-evidence, best-fit tables), producing reports with Fisher information or global information matrix tables and heatmaps, scanning the chi2 over a coefficient or a new-physics mass scale, comparing or post-processing fits, debugging failed or slow smefit runs, or timing the likelihood.
---

# Running and interpreting smefit analyses

Assumes a runcard exists (to create or fix one, use the **smefit-runcard**
skill). References here:

- `references/actions.md` — auto-generated list of every action and the
  fit-type → action → settings-block table. Trust it over memory.
- `references/output-layout.md` — what each run writes where, and the
  `fit_results.json` schema.
- `references/troubleshooting.md` — common failures and their causes.

## Running

```bash
smefit <runcard.yaml>            # output dir = runcard filename stem
smefit <runcard.yaml> -o my_fit  # explicit output dir
smefit <runcard.yaml> -f32       # float32 precision (faster, less accurate)
```

The `smefit` CLI must run in an environment with the package installed (in the
development repo: `conda activate new_smefit`). The run executes every entry in
`actions_:`; reportengine resolves the dependency graph automatically.

First-time machines need the local path setup once (`smefit_setup_local`,
interactive — ask the user before running it): it writes `.config/paths.yaml`,
which resolves the prefix paths (`smefit_database/...`, `smefit_results/...`)
used in shareable runcards. Fits/reports shared via the server live under the
configured `smefit_results/` directory (`smefit_ls` to list, `smefit_get` to
download); a runcard referencing `smefit_results/fits/<name>/...` triggers an
automatic download when the fit is missing locally.

## Reading results

Every fit action prints a summary table (best fit, std, prior per coefficient;
chi2, chi2/dof, log Z when sampling) and writes `fit_results.json` in the
output directory. Key fields: `best_fit_point`, `std`, `samples` (full
posterior, per coefficient — null for pure best-fit runs), `chi2`,
`chi2_ndof`, `logz`, `bic`, `aic`. Details and the individual-fits layout:
`references/output-layout.md`.

- To quote a constraint on a coefficient: prefer quantiles of `samples`
  (e.g. 68%/95% central intervals via numpy) over `best_fit_point ± std` when
  samples exist — posteriors can be non-Gaussian, especially with
  `use_quad: True`.
- `chi2_ndof` far above 1 signals tension or a mis-configured covariance
  (check `use_t0` / `use_theory_covmat`).
- Compare models with `logz` (nested sampling only — it is `null` for
  `blackjax_settings.algorithm: nuts` and for the analytic/Hessian fits) or
  `bic`/`aic`, which every fit provides.
- After a `nuts` fit, read `blackjax_logs/nuts_diagnostics.json` before trusting
  the posterior: `max_rhat` should be < 1.01 and `divergences` should be 0.
  After a `nested_sampling` fit, read `blackjax_logs/nested_diagnostics.json`:
  `converged` should be true, and `d_G` (constrained directions) close to
  `n_free` — well below it means the data leaves directions unconstrained.
- A posterior that looks identical to the prior means the chosen data does not
  constrain that coefficient (check with the smefit-datasets skill:
  `smefit_db.py info <dataset>` shows the operators a dataset is sensitive to).

## Reports and Fisher information

Report runcards render `template_text` with `{@action@}` tags via the `report`
action into `<output>/index.html` (tables and figures alongside). The Fisher
chain (`fisher_diagonals_normalised`, `plot_fisher_diagonals_heatmap`)
evaluates at the gradient-descent best fit; group datasets with `group:` labels
to aggregate rows. See the smefit-runcard skill's `recipes.md` for the runcard
side.

The global information matrix (`global_information_table`,
`plot_global_information_heatmap`) is built from the same Fisher matrices.
Reading a row:

- Each cell is the share of that coefficient's variance **in the global fit**
  owed to that source; a row sums to 100%. The normalised Fisher diagonals
  instead hold every other coefficient fixed, so the two differ exactly where
  correlations matter.
- That global fit leaves out **systematics shared across datasets**: each
  dataset's Fisher matrix uses only its own block of the covariance matrix,
  and the global one is their sum. Grouping the datasets with `group:` does not
  bring these systematics back.
- A source can earn a large share of a coefficient it has no sensitivity to,
  by pinning a correlated one; and a source sensitive to a coefficient can get
  ~0% if another source already fixes that direction.
- **A negative share** (with another above 100% to compensate) can appear in
  this table and in the Fisher table: see "Negative shares" below.

### Negative shares

The Fisher matrices are half the Hessian of each source's chi2 at the
evaluation point. A negative share means that source's chi2 **curves downward**
along that coefficient there: moving away from the point lowers it at first.
It is not a numerical error and does not mean the fit failed: at a minimum of
the full chi2 the total curvature is still not negative, only its split
between sources changes.

- **When.** Only with predictions that are non-linear in the free parameters
  (quadratic EFT corrections, `use_quad: True`, or a non-linear `expr` such as
  `y**2` or `1/m**2`), and where the source's predictions barely move, to first
  order, along that parameter. Typical case: `OtG = y**2` near `y = 0`, where
  the slope `2y` vanishes. A top dataset that sees only OtG then has no
  first-order sensitivity to `y`, and if its data lie above the SM its chi2
  decreases for any `|y| > 0`. A coefficient seen mostly through its square
  behaves the same (`O8qt` in the Higgs signal strengths, through ttH).
- **Never** with predictions linear in the free parameters (`use_quad: False`
  and linear `expr` relations), at any evaluation point. RGE running is
  linear. The template runcards keep their relations linear for this reason.
- **Grouping** datasets with `group:` adds up their matrices, which can make
  a group's share positive where one of its datasets' is not.
- **Display.** The global information table logs a warning, and its heatmap
  widens its colour range to show the cell. The Fisher table logs nothing, and
  its heatmap gives a negative share the colour of the bottom of the 0–100%
  scale; the printed number is exact.
- **Not at a minimum.** If the evaluation point is not a minimum of the chi2
  (gradient descent not converged, `sm_solution: true`, or under `fitcontext`
  a sampler's best sample), a row's sources can add up to a negative number.
  The Fisher table divides by it anyway, flipping the signs, while the global
  information matrix and the PCA refuse such a matrix with an error.

The derivation, with the formula for a Gaussian dataset, is in the module
docstring of `smefit/fisher.py`.

A report can also be run over fits that already exist on disk, refitting
nothing: list them under `fits:`, and run an action once per fit by putting it
in a `{@with fits@}`…`{@endwith@}` block — `{@fit@}` heads each section with
the fit's name, without which the report gives no clue which output belongs to
which fit. `plot_posterior_correlations` is the action, drawing the posterior
correlations of each fit's free coefficients. Template:
`report_post_fit.yaml`. `plot_posterior_histograms` draws one fit's
marginal posteriors the same way, one panel per free or constrained
coefficient, and `plot_posterior_histograms_comparison` takes the whole list at
once and overlays every fit's — called plainly, outside `{@with fits@}`. One
runcard can do both. Template: `report_post_fit.yaml`.

Any action that would otherwise need the fit's setup — Fisher and global
information, PCA, … — runs on finished fits under the `fitcontext` namespace:
`{@with fits::fitcontext@}` in a template, `- fits::fitcontext <action>` under
`actions_:`. Each fit's datasets, coefficients, paths, covariance flags, RGE and
external chi2 are taken from its own runcard, with its `group:` labels, and its
stored best-fit point stands in for a gradient descent. So the fit's database
must be available locally. Individual fits are rejected; a `bayesian_update` fit
logs a warning, since the rebuilt likelihood leaves out the previous fit.
Template: `report_post_fit.yaml`. Details are in the smefit-runcard skill's
`recipes.md`.

`coefficient_bounds_table` is its tabular counterpart: per fit, the
equal-tailed 68% and 95% bounds of every free coefficient,
also written to `tables/<fit_name>_coefficient_bounds_table.csv`. It reads
individual-fit outputs too, one row per single-parameter fit. `bounds_levels`
picks other levels (in percent) and `round_val` the decimals.
`interval_types` picks the construction: `eti` (equal-tailed, default) or
`hdi` (highest-density); a list, e.g. `interval_types: [eti, hdi]`, puts them
side by side. `hdi` is defined as the region above one density threshold that collects the requested percentage of probability mass: arviz counts
the modes, getdist's boundary-corrected KDE estimates each mode's density, and
a multimodal posterior gets one disjoint piece per mode. A small mode separated
from its neighbour only by a shallow dip is counted with it, so the region errs
wide rather than splitting a unimodal posterior at noise. For a sign-definite
coefficient — a prior with `low: 0` or `high: 0` — the region is pinned at 0
rather than leaking past it; no other prior edge is a bound, and neither a
whitened fit (its stored priors are not physical) nor a `bayesian_update` (its
stored prior is the previous posterior, not the base prior) has one. Template:
`report_post_fit.yaml`. In Python the same numbers are
`Fit.from_folder(path).confidence_bounds(95, "hdi")` →
`{coeff: [(low, high), ...]}` (always one interval for `eti`;
several pieces, joined by `∪` in the table, for a multimodal `hdi` region).
`coefficient_bounds_comparison_table` is the same for all the fits at once:
one table, the bounds columns of each fit grouped under its `label` (or its
directory name), rows the union of their coefficients. It sits outside the
`{@with fits@}` loop and is written to
`tables/coefficient_bounds_comparison_table.csv`.

`datasets_chi2_comparison_table` compares the fits on their data instead:
chi2/N_dat of each dataset at each fit's best fit and at its own baseline
(`baseline_value`, the SM by default), in a block per data group
ending in the group total, empty where a fit lacks the dataset, and the overall
total last (written to `tables/datasets_chi2_comparison_table.csv`).
`data_groups_chi2_comparison_table` keeps only the group totals, a row per
group and the overall total.
`recipes.md` has the details.

Both heatmaps take `cmap`, `value_fmt` and `colorbar` as ordinary keyword
parameters, so a runcard sets them with no settings block — as a top-level key
or as an action argument, which wins. `recipes.md` has the details and the two
ways it can bite.

## chi2 scans

`chi2_scan_table` / `plot_chi2_scan` (per free coefficient, others held at
zero) and `mass_scan_table` (chi2 vs. a new-physics mass scale) evaluate the
chi2 on a grid rather than fitting. They write into `tables/` and `figures/`
and produce **no `fit_results.json`** — do not look for one. Grid size is
`chi2_scan_settings.n_points`, and the range comes from each scanned
coefficient's `uniform` prior; see the smefit-runcard skill's `recipes.md`.

Reading them:
- The scan minimum is a best-fit estimate only along that one direction; it
  does not equal a joint best fit unless the coefficients are uncorrelated.
- `Δchi2 = 1` / `3.84` around the minimum give the 68% / 95% 1D intervals for
  a Gaussian likelihood — a scan whose curve is visibly non-parabolic
  (common with `use_quad: True`) invalidates that reading, and a real fit is
  needed.
- A flat scan means the data does not constrain that direction.
- A mass scan is the expensive one: the scanned scale is used as
  `rge.init_scale`, so the RGE matrix is recomputed at every point.

## Performance checklist

1. Benchmark first: `chi2_timing` action (optional in the templates
   `ultranest_fit.yaml` and `blackjax_fit.yaml`).
2. RGE matrix computation can dominate startup — it is cached per run at
   `<output>/rge_matrix.pkl`; reuse it in later runs via `rge.rg_matrix: <fit_name>`.
3. `-f32` roughly halves memory and speeds up sampling; verify results against
   a float64 run before trusting it.
4. Prefer `run_analytic_fit` (exact, seconds) whenever the model is linear
   (`use_quad: False`, no nonlinear constraints) — samplers are overkill there.
5. UltraNest cost scales with `min_num_live_points` and the number of free
   coefficients; for quick sanity checks lower it in `ultranest_settings`.
