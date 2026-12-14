# Advanced runcard recipes

Hand-written companion to the auto-generated `runcard-keys.md` (authoritative
for key names/defaults). Each recipe shows the intent behind a block and the
pitfalls that key tables cannot convey.

## RGE running

Wilson coefficients defined at a high scale are evolved to the observable
scales before predictions are computed.

```yaml
rge:
  init_scale: 10000.0      # GeV — scale where the coefficients are defined (required)
  obs_scale: dynamic       # per-data-point scales from the theory files, or a fixed float
  smeft_accuracy: integrate  # 'integrate' (exact) or 'leadinglog' (faster)
  yukawa: top              # 'top', 'full', or 'none'
  adm_QCD: false           # true = QCD-only anomalous dimensions (EW couplings zeroed)
```

- Computing the RGE matrix can be slow; it is saved automatically under the
  run's output directory. To reuse one across runs, name the fit that saved it:
  `rg_matrix: <fit_name>` (looked up in `smefit_results/fits/` like a `fits:`
  entry). A directory holding an `rge_matrix.pkl`, or the pickle itself
  (`smefit_results/fits/<fit_name>/rge_matrix.pkl`), works too; a local
  directory with a bare name must be written `./name`. If the fit is not
  present locally, smefit automatically tries to download it from the server
  before failing.
- A `bayesian_update:` reuses the previous fit's own `rge_matrix.pkl` when it
  rebuilds that fit's likelihood; nothing to configure.
- To compute and save the matrix without running a fit, put
  `rge_matrix` under `actions_:` (the runcard still needs `datasets`,
  `coefficients` and this `rge:` block). Any fit action writes it as well.
- `rge_matrix` only covers `datasets`. Each `external_chi2` likelihood (e.g. the
  Drell-Yan ones) builds its own RGE matrix when it is loaded during a fit, and
  saves it only if its entry sets `save_rge_path`; reuse it through that
  entry's own `rg_matrix` key, which takes the same three forms.
- Drop the whole block only when coefficients are defined directly at the
  observable scale.

## Whitening (Hessian-preconditioned sampling)

```yaml
whitening:
  sigma_prior: 5.0
  eps: 1e-8
  shift: baseline           # 'baseline' (default) or 'gradient_descent'
```

Replaces per-coefficient priors: sampling happens in the whitened space where
the chi2 Hessian at the shift point is the identity, with a
`uniform[-sigma_prior, sigma_prior]` prior per direction. Useful when
coefficients have wildly different sensitivities (badly conditioned
posteriors). Individual `prior:` entries on free coefficients are ignored
while whitening is active, but free coefficients still need `free: True`.
Incompatible with `bayesian_update`.

`shift` picks the point the whitening transform is centred on:
- `baseline` (default) — the coefficients' baseline point (`baseline_value`,
  zero unless set).
- `gradient_descent` — the `gd_best_fit` point instead; this additionally
  requires a `gradient_descent_settings` block in the runcard, since it makes
  the graph depend on `gd_best_fit`.

## Choosing a BlackJAX algorithm

`run_blackjax_fit` names the backend, not the algorithm. Which sampler runs is
`blackjax_settings.algorithm`:

```yaml
blackjax_settings:
  algorithm: nuts            # nested_sampling (default) or nuts
  num_chains: 4
  num_warmup: 1000
  num_samples: 2500          # PER CHAIN; thinned down to the top-level n_samples
  target_acceptance_rate: 0.8
```

Pick `nested_sampling` when you need the log evidence for model comparison, or
when the posterior may be multimodal. Both algorithms accept `bayesian_update`,
but only `nested_sampling` gives the evidence that makes the update comparable
to the fit it updates.

Pick `nuts` for smooth, unimodal, high-dimensional posteriors: it exploits the
JAX gradient of the chi2 and typically reaches a given effective sample size far
faster than nested sampling. It writes `"logz": null` — use `bic`/`aic` for
model comparison instead. Pair it with `whitening:` (the posterior it explores
is then decorrelated and unit-scale) and keep the default float64 precision;
gradient MCMC under `-f32` is prone to divergences.

Uniform priors — including the `uniform[-sigma_prior, sigma_prior]` that
`whitening:` imposes — are sampled through a logit bijector, so prior bounds
never stall the sampler at a wall. No runcard change is needed for that.

After a `nuts` run, read `<output>/blackjax_logs/nuts_diagnostics.json`. Start
with `converged`: when it is `false` the run failed outright and the posterior
is meaningless — the log carries an `ERROR` naming which check tripped
(step-size collapse, >50% divergences, or ~zero acceptance). Otherwise:
- `max_rhat` >= 1.01 → chains have not mixed. Raise `num_warmup`/`num_samples`,
  or enable `whitening:`.
- `divergences` > 0 → the step size is too large for the posterior's curvature.
  Raise `target_acceptance_rate` towards 0.95, or enable `whitening:`.
- `min_ess` (bulk) or `min_ess_tail` below ~100 per chain → correlated draws;
  same remedies. Bulk governs the central estimate and tail the credible
  interval, so a run can pass one and fail the other. A posterior pressed
  against a prior bound also shows up here, and is fixed by widening the prior
  (or `sigma_prior`).

`rhat` and `ess` are the rank-normalised split-chain versions (Vehtari et al.
2021), which is what the 1.01 threshold is calibrated for; they detect drift
*within* a chain, which the classic Gelman-Rubin statistic cannot.

A `nested_sampling` run writes `<output>/blackjax_logs/nested_diagnostics.json`,
with the same `converged`-first layout:
- `d_G` (Bayesian model dimensionality) counts the directions the *likelihood*
  constrains. Well below `n_free` means flat directions — the same pathology
  `whitening:` reports from the Hessian, measured after the fit instead of
  before it.
- `D_KL` is the prior→posterior compression in nats, and `n_live * D_KL`
  (`expected_n_dead`) is how long the run should take. `n_dead` far below it
  means the run stopped early; lower `log_precision`.
- `logz_std` above ~1 nat means the evidence cannot support model comparison —
  raise `n_live`, since the error scales as `sqrt(D_KL/n_live)`.
- `ess_posterior` below the requested `n_samples` caps how many draws are
  stored (`n_stored`); raise `n_live` or `repeats`. It is named apart from the
  NUTS `ess` on purpose — that one is a per-parameter dict, this is a single
  count of effective weighted particles.

There is no insertion-index test (the nested-sampling analogue of R-hat):
blackjax does not expose the insertion index of replacement live points.

**Why a NUTS fit takes as long as it does.** The runtime is essentially

    time  =  draws  x  leapfrogs_per_draw  x  ms_per_gradient

and all three are reported. `ms_per_gradient` is a property of your likelihood
(dataset count, `use_quad`, RGE, external chi2) and is not something the sampler
can improve. `leapfrogs_per_draw_mean` is the multiplier that decides whether a
fit takes minutes or hours: a well-conditioned posterior needs 8-64 steps, while
`treedepth_saturation` near 1 means every draw is paying the
`2**max_num_doublings` maximum. Saturation is a statement about the posterior's
geometry, not a bug — enable or strengthen `whitening:`, or lower
`max_num_doublings` to cap the cost per draw at the price of shorter moves.

A whitening block on a badly conditioned Hessian is the usual culprit: watch for
the "regularised Hessian is ill-conditioned" warning and the count of
unconstrained directions in the `Hessian whitening:` line. Directions the data
does not constrain get their scale from `whitening.eps` rather than from the
fit, which is exactly the geometry gradient samplers handle worst. Nested
sampling is the more robust choice there.

## Sequential Bayesian updating

```yaml
bayesian_update:
  name: my_previous_fit          # the fit directory name
  path: smefit_results/fits      # optional: where to look for it (this is the default)
```

The shorthand `bayesian_update: my_previous_fit` is equivalent. The fit is
looked up exactly like a `fits:` entry — under `smefit_results/fits/` unless
`path` says otherwise, and downloaded from the server if it is not there yet.

Uses the exact posterior of a previous fit as the prior of this one. The
directory must contain `fit_results.json` and `input/runcard.yaml` (both are
written automatically by every fit run). Datasets already used in the previous
fit must NOT be repeated in this runcard, or they are double-counted.

The previous fit's likelihood is rebuilt from its runcard, so the run stops if
any of its commondata/theory files or external chi2 modules changed since it ran
(checked against its `input/manifest.json`). There is no override: the prior
pairs the previous fit's samples with its rebuilt likelihood, and with other
files the update would be biased. Restore the files, or rerun the previous fit
on the new ones.

## External chi2 modules

For likelihoods that cannot be expressed as commondata+theory files
(e.g. Drell-Yan with analytic likelihoods, optimal observables at future
colliders). Modules live in an `external_chi2/` folder (in the new_smefit repo
and in smefit_database — reference them with the matching path prefix).

```yaml
external_chi2:
  CMS_DYMee_13TeV:                     # class name inside the module
    path: new_smefit/external_chi2/drell_yan/CMS_DYMee_13TeV.py  # prefix-resolved
    use_quad: True                     # extra keys are forwarded to the class
    order: NLO_QCD
    group: drell_yan                   # optional: report/Fisher grouping (stripped before forwarding)
```

`path` and `rg_matrix` entries are prefix-resolved like all runcard paths
(`new_smefit/...`, `smefit_database/...`, `smefit_results/...`); an `rg_matrix`
may also be a fit name or a directory, and one under `smefit_results/` is
auto-downloaded from the server when missing.

Contract for the class: constructor accepts `coefficients=`, `rge_dict=`, plus
the extra keys verbatim; instance exposes `compute_chi2(coeffs)`, `num_data`,
and `param_names`. To support an energy-scale cut, the constructor also takes
`max_scale=None` and applies it to its data. If the module's data is in
commondata/theory files, load it through the API as a one-dataset runcard, and
the cut is the one `datasets` get (see "Cutting data points above an energy
scale"):

```python
from smefit.api import smefitAPI

spec = dict(
    data_path=...,
    theory_path=...,
    datasets=[{"name": NAME, "order": order, "max_scale": max_scale}],
)
data = smefitAPI.data(**spec)  # DataGroup, already cut
theory = smefitAPI.theory(**spec)  # TheoryGroup, cut the same way
```

The shipped Drell-Yan modules do exactly this. A runcard may have `external_chi2` with no `datasets:` at
all — then the fit runs on external likelihoods alone.

## chi2 scans

Two different scans share one settings block, `chi2_scan_settings:
{n_points: 50}` — the number of points per scanned direction. Neither is a
fit: nothing is sampled or optimized, the chi2 is simply evaluated on a grid,
so no `prior` is consumed as a prior. **The scan range is read from the
coefficient's `prior:` block** — it must be `dist: uniform`, whose `low`/`high`
become the grid endpoints. Any other distribution (or no prior at all) falls
back to `[-1, 1]` with a warning, which is almost never what you want.

### 1D chi2 scan per coefficient

No template runcard ships for this one — take the structure from
`mass_scan.yaml` (or any fit template) and replace the coefficients and
`actions_:` with the block below.

```yaml
coefficients:
  OpWB: {free: True, prior: {dist: uniform, low: -0.5, high: 0.5}}
  OpD:  {free: True, prior: {dist: uniform, low: -0.5, high: 0.5}}
chi2_scan_settings:
  n_points: 10
actions_:
  - chi2_scan_table       # and/or plot_chi2_scan
```

Scans **each free coefficient in turn**, holding the other free ones at zero
(fixed-value coefficients keep their values) — the same one-at-a-time
`single_free` machinery as `run_individual_*_fits`, so the cost is
`n_free × n_points` chi2 evaluations. `chi2_scan_table` writes a table with
`(coefficient, {value, chi2})` columns; `plot_chi2_scan` writes one figure per
coefficient. Both work as `{@…@}` tags in a report `template_text`.

### Mass scan (`mass_scan.yaml`)

```yaml
rge:
  init_scale: 10000.0      # overridden per scan point
  obs_scale: 91.0
coefficients:
  OtG:  {free: False, vars: [m], expr: "1/m**2"}
  OpWB: {free: False, vars: [m], expr: "1/m**2"}
  m:    {free: True, prior: {dist: uniform, low: 1, high: 10}}   # TeV
chi2_scan_settings:
  n_points: 10
actions_:
  - mass_scan_table
```

Scans the chi2 as a function of a new-physics **mass scale**: exactly one free
coefficient (the mass), with every Wilson coefficient tied to it through an
`expr:` constraint. Requirements and costs, none of them obvious:

- **Exactly one free coefficient**, or the run fails at config time with
  `mass_scan requires exactly one free coefficient`.
- The scanned value is also used as `rge.init_scale` at each point, so the
  RGE matrix (and any external chi2's) is **recomputed per scan point** — the
  scan is genuinely `n_points` × the startup cost of one fit. Keep `n_points`
  small at first. A cached `rge.rg_matrix:` is *not* reused here, since the
  whole point is a different matching scale per point.
- The prior range is a mass range **in TeV**, not a Wilson-coefficient range.
  TeV is the convention because the `expr:` output *is* a Wilson coefficient,
  and those are in TeV^-2 — so `expr: "1/m**2"` works with no conversion
  factor. `rge.init_scale` is in GeV, but the scan point is converted for you
  (`gev_per_tev` in `produce_individual_mass_rge_matrix` /
  `produce_individual_mass_ext_chi2_func`), so `rge.init_scale` in the runcard
  stays in GeV like everywhere else.

## Cutting data points above an energy scale

`max_scale` (GeV) drops every data point whose scale — the `scales` entry of its
theory file, the scale `rge.obs_scale: dynamic` runs to — is above the cut, from
the commondata and the theory alike (central values, errors, systematics,
predictions, theory covmat). A point exactly at the cut is kept.

```yaml
max_scale: 3000.0            # global cut, all datasets
datasets:
  - {name: ATLAS_tt_13TeV_ljets_2016_Mtt, order: NLO_QCD, max_scale: 1500}  # own cut
  - {name: FCCee_240_H_HADR, order: LO, max_scale: null}                     # exempt
  - {name: CMS_tt_13TeV_ljets_2016_Mtt, order: NLO_QCD}                     # global cut
```

- The entry's `max_scale` overrides the global one; `null` on an entry exempts
  that dataset. Either form alone is fine.
- A cut that removes every point of a dataset is an error, not a silent drop:
  remove the dataset or exempt it. `validate_runcard.py` catches this up front.
- A cut needs `theory_path`, as the scales live in the theory files.
- Pseudodata is generated uncut: `write_pseudodata` refuses a runcard with a
  cut. Generate on every point and apply `max_scale` in the fits that use it.
- `max_scale` is a fit setup key, so it is recorded with the fit and
  `fits::fitcontext` rebuilds the cut likelihood.
- The scale is whatever the theory file records per point; check it is the
  variable you mean to cut on (for a binned distribution, which point of the bin
  it stands for).

External likelihoods take the cut the same way: an `external_chi2` entry's own
`max_scale` overrides the global one, and `null` exempts it.

```yaml
max_scale: 1000.0
external_chi2:
  CMS_DYMee_13TeV:
    path: new_smefit/external_chi2/drell_yan/CMS_DYMee_13TeV.py
    order: NLO_QCD
    max_scale: 2000.0          # own cut; omit it for the global one
  FCCee_OO:
    path: ...
    max_scale: null            # exempt: the module takes no cut
```

- smefit works out the entry's cut and passes it to the module's constructor
  as `max_scale=`, only when there is one. The module cuts its own data, so the
  cut does whatever the module says it does: the shipped Drell-Yan modules drop
  the bins above it, like `datasets`.
- A cut that reaches a module whose constructor takes no `max_scale` is an
  error, never left uncut: exempt the entry with `max_scale: null`. Only the
  Drell-Yan modules take one at the moment, so a global cut together with any
  other external chi2 needs that `null`. `validate_runcard.py` catches this up
  front.
- See `templates/ultranest_fit.yaml`, which shows a global cut, an entry's own
  cut, a `null` exemption and a cut on an external chi2.

## Pseudodata / projections

```yaml
pseudodata_settings:
  lumi_new: 3000          # rescale statistical errors to this luminosity (fb^-1)
  noise: L0               # L0 = central values on theory, L1 = fluctuated
  seed: 42                # only used for L1
  fred_tot: 0.5           # reduce total systematics by this factor
  fred_sys: 1.0           # reduce correlated systematics by this factor
actions_:
  - write_pseudodata
```

Writes projected datasets to `<output>/pseudodata/*.yaml` (plus theory JSON
copies for `_proj` datasets), ready to be used as `data_path` in a future-
collider fit.

## Dataset table for a paper

```yaml
data_path: smefit_database/commondata
datasets:                        # the fit's own list; `group:` sections the table
  - {name: ATLAS_tt_8TeV_ljets_Mtt, order: NLO_QCD, group: LHC-top}
  - {name: LEP_eeWW_182GeV, order: LO, group: LEP}
fetch_bibtex: True               # optional (default False): cite via INSPIRE
compile_pdf: True                # optional (default False): also a PDF preview
dataset_table_caption: "Datasets included in the fit."  # optional, LaTeX as is
dataset_table_label: tab:datasets                       # optional, for \ref
actions_:
  - write_dataset_table
```

Writes `<output>/dataset_table.tex`, an `xltabular` (a `longtable` as wide as
the line, so it fits any text width) with one row per dataset
(name, commondata `description`, `n_dat`, luminosity, reference) and the total
number of points. Only `datasets` and `data_path` are read, so a fit runcard
can run it as is, with no theory tables or coefficients involved. A group's
datasets are listed together, under one heading, in runcard order: groups
come in order of first appearance, so an interleaved runcard is regrouped.

- The references come from the commondata `arxiv` field. By default each is
  written as an `\href` to arXiv/INSPIRE, which needs no network and no `.bib`.
  A URL there that is not an INSPIRE record (a CERN repository record, a
  talk) is always linked, labelled with its site. A file with no `arxiv`
  field cites the arXiv numbers its `description` mentions, with a warning
  per dataset since that is a guess. The datasets left with no reference at
  all are named together in a single warning.
- `fetch_bibtex: True` looks them up on INSPIRE instead: the table `\cite`s
  them with INSPIRE keys, and `<output>/dataset_table.bib` holds their BibTeX.
  A reference INSPIRE cannot resolve (or all of them, when it is unreachable)
  falls back to its link, with a warning. A paper is written to the `.bib`
  once, however many datasets cite it.
- Each `.bib` entry links to its paper: through the `doi` INSPIRE writes (to
  the journal), or, for a paper with no DOI, a `url` to its INSPIRE record.
  Whether the bibliography shows them as links is up to its style: `JHEP.bst`,
  `utphys.bst` and revtex's `apsrev4-2` do; with `unsrtnat`, define
  `\newcommand{\doi}[1]{\href{https://doi.org/#1}{doi:#1}}` first.
- A URL inside a description becomes a short link labelled with its site
  (`HEPData`, `Indico`, ...), so it cannot run out of its column.
- The paper needs `\usepackage{array,booktabs,xltabular,hyperref}`, and
  `amsmath` for the INSPIRE titles.
- `compile_pdf: True` also writes `<output>/dataset_table_preview.tex`, a
  document holding the table (and its bibliography) at a 483pt text width, and
  compiles it into `dataset_table_preview.pdf` with pdflatex (+ bibtex),
  rerunning until LaTeX stops asking. The auxiliary files stay in a scratch
  folder. Without pdflatex, or on a LaTeX error, it warns and writes no PDF
  (keeping `dataset_table_preview.log` on an error); the table is written
  either way.
- `{@dataset_table@}` in a report shows the same rows in the same order, and
  the total, without the lookup. Its references, and the URLs of its
  descriptions, are short links labelled as in the LaTeX table; they are
  markdown, so `tables/dataset_table.csv` holds them as `[label](url)`.

## Reports and Fisher information

Use a `template_text` block with `{@action@}` tags and the `report` action:

```yaml
template_text: |
  # Fisher information
  {@fisher_diagonals_normalised@}
  {@plot_fisher_diagonals_heatmap@}
  # Global information matrix
  {@global_information_table@}
  {@plot_global_information_heatmap@}
actions_:
  - report
```

- The Fisher chain evaluates at the gradient-descent best fit, so
  `optimizer_settings` / `gradient_descent_settings` apply (defaults are fine;
  `gradient_descent_settings: {sm_solution: True}` skips optimization and uses
  the SM point).
- Add `group: <label>` to dataset entries (and external chi2 blocks) to
  aggregate Fisher matrices per group instead of per dataset. The global
  information matrix is computed from those aggregated matrices, so it groups
  the same way.
- **Which one to show.** `fisher_diagonals_normalised` compares curvature along
  each coefficient with all others held fixed — the individual-fit view.
  `global_information_table` splits each coefficient's variance in the
  *global* fit between sources, others marginalised, so it credits a source
  that matters only by breaking a degeneracy. They agree when the coefficients
  are uncorrelated; for a global fit the GIM is usually the question asked.
- The GIM inverts the total Fisher matrix, so it raises if that has a flat
  direction (an unconstrained coefficient or combination) and names the
  coefficients involved. Fix or drop them, or add data; the `run_pca`
  action (`report_pre_fit.yaml` template) shows the spectrum.
- `plot_fisher_diagonals_heatmap` and `plot_global_information_heatmap` take
  the same `cmap`, `value_fmt` and `colorbar` as the correlation heatmap — see "Configuring an action" below.
  `value_fmt: "{:.2f}"` is the one worth knowing: the default single decimal
  rounds a small but non-zero share to `0.0`.

## Reporting on fits that have already been run

`fits:` loads finished fit directories, so a runcard can report on them without
refitting anything — no `datasets`, `coefficients` or covariance flags needed.
Template: `report_post_fit.yaml`, which holds every report below, each explained;
delete the sections you do not need.

```yaml
fits:
  - {name: analytical_fit, path: '.', label: '$\mathrm{Analytic}$'}
  - {name: ultranest_fit, path: '.', label: '$\mathrm{UltraNest}$'}

template_text: |
  # Posterior correlations
  {@with fits@}
  ## {@fit@}
  {@plot_posterior_correlations@}
  {@endwith@}
actions_:
  - report(main=True)
```

- `path` is the directory *containing* the fit; drop it to look the fit up in
  `smefit_results/fits`, downloading it from the server if it is not there.
- A `{@with fits@}`…`{@endwith@}` block runs everything inside it once per fit,
  and `{@fit@}` renders that fit's name — use it for a heading, or the report
  stacks every fit's output with nothing saying which is which. `{@fits
  <action>@}` is the one-line form, and gives up the heading.
- Outside a report, prefix the action with the namespace in `actions_`,
  space-separated: `- fits plot_posterior_correlations`. Either way outputs are
  named after the fit (`<fit_name>_plot_posterior_correlations.pdf`), and
  heatmaps are headed with the fit's `label` (its name when it has none).
- `plot_posterior_correlations` reads the posterior samples in each fit's
  `fit_results.json` and correlates the **free** coefficients. Every cell is
  annotated with its value, so there is no separate table. It rejects a fit run
  with `run_individual_*_fits`: its coefficients were never sampled together.

### Marginal posterior histograms

`plot_posterior_histograms` draws the marginal posterior of every free and
`expr`-constrained coefficient of one fit (fixed ones are left out), one panel
each, so it goes inside `{@with fits@}`. `plot_posterior_histograms_comparison`
overlays **every fit under `fits:`** in its own colour — one figure for the
whole list, so it is called plainly. One runcard can do both.
Template: `report_post_fit.yaml`.

```yaml
fits:
  - {name: analytical_fit, path: '.', label: '$\mathrm{Analytic}$'}
  - {name: ultranest_fit, path: '.', label: '$\mathrm{UltraNest}$'}
template_text: |
  {@plot_posterior_histograms_comparison@}
  {@with fits@}
  ## {@fit@}
  {@plot_posterior_histograms@}
  {@endwith@}
actions_:
  - report(main=True)
```

- `n_bins` (default 30) bins per fit; `n_cols` (default 4) panels per row;
  `params_to_plot` picks and orders the panels — in the comparison, on the
  union of the fits' coefficients.
- In the comparison each fit is binned over its own range, so a narrow
  posterior beside a wide one keeps all its bins. `shared_bins: true` gives
  every fit on a panel the same bins instead, so the bars line up. The
  single-fit plot does not take it.
- Histograms are normalised, so fits with different numbers of samples
  compare directly. The legend names each fit by its `label`.
- A coefficient one fit did not sample just has no histogram from it. Fits run
  with `run_individual_*_fits` are accepted by both: the marginals are what
  each sampled.
- `show_best_fit: true` marks each fit's stored best-fit point in its colour:
  a dashed line on the histograms, a dot on the bars of
  `plot_coefficient_bounds(_comparison)`, a cross on
  `plot_posterior_contours(_comparison)`. A top-level key, so one switch marks
  every posterior plot of the report. The point maximises the likelihood, not
  the marginal drawn, so it need not sit at a histogram's peak or inside an
  interval; a sampler's is its best sample, and an individual fit's is each
  coefficient's own best fit.

### Any action on a finished fit: `fitcontext`

`fitcontext` puts a fit's own setup in scope, so an action that builds a
likelihood runs on a fit already run, with no `datasets`/`coefficients` in this
runcard. The Fisher, global information and PCA actions are the usual ones.
Template: `report_post_fit.yaml`.

```yaml
fits:
  - {name: ultranest_fit, path: '.', label: '$\mathrm{UltraNest}$'}

template_text: |
  {@with fits::fitcontext@}
  ## {@fit@}
  {@fisher_diagonals_normalised@}
  {@plot_fisher_diagonals_heatmap@}
  {@global_information_table@}
  {@plot_global_information_heatmap@}
  {@endwith@}
actions_:
  - report(main=True)
```

- Under `actions_:` the same is `- fits::fitcontext pca_spectrum`; with a
  single `fit:` key it is `fitcontext` alone.
- Taken from each fit: `datasets` (with their `group:` labels), `coefficients`,
  `data_path`, `theory_path`, `use_quad`, `use_t0`, `use_theory_covmat`, `rge`,
  `external_chi2`, `bayesian_update`. Everything else — `params_to_plot`,
  `latex_labels`, `pca_settings`, … — is this runcard's. A setup key the fit does
  not set must not be set here either: it is refused, as it would otherwise
  stand in for the fit's default.
- Without `fitcontext`, as in `report_pre_fit.yaml`, the actions read this runcard's own
  setup.
- The fit's stored best fit is the `best_fit_point` of the context, so
  `gradient_descent_settings` has no effect. For a sampler fit that point is the
  best sample rather than the exact minimum. With quadratic corrections it can
  have negative curvature, which the global information matrix refuses.
- The fit's database must be available locally, and so must the previous fit of
  a `bayesian_update` (downloaded if missing). Its RGE matrix is reused, but an
  external likelihood is rebuilt as its entry says, so it reruns its RGE unless
  the entry names an `rg_matrix`.
- A `run_individual_*_fits` fit is rejected: its best-fit values are not a joint
  point. A `bayesian_update` fit logs a warning, as the rebuilt likelihood covers
  only the data of the update and not the previous fit.
- The PCA actions need a `pca_settings:` block in this runcard, which may be empty
  and applies to every fit. PCA also refuses negative curvature, and the error
  stops the whole run, not just that fit's section.
- For one output per fit use the table and figure actions —
  `- fits::fitcontext pca_spectrum`, `pca_components`, `plot_pca_spectrum` —
  which reportengine names after the namespace
  (`tables/<fit_name>_fitcontext_pca_spectrum.csv`). `run_pca` writes a single
  `pca.json`, so it is for one fit only.

### A fit in its PCA basis: `pcabasis`

`pcabasis`, nested under `fitcontext`, rotates the fit's posterior into the
principal components of its own Fisher matrix. The actions inside it are the
ordinary ones — `plot_coefficient_bounds`, `coefficient_bounds_table`,
`plot_posterior_histograms`, `plot_posterior_contours`,
`plot_posterior_correlations`, `fisher_diagonals_normalised`,
`plot_fisher_diagonals_heatmap` — now with one row (or panel) per component.
Template: `report_post_fit.yaml` (part 3).

```yaml
fits:
  - {name: analytical_fit, path: '.'}
pca_settings: {}

template_text: |
  {@with fits::fitcontext@}
  ## {@fit@}
  {@with pcabasis@}
  {@plot_coefficient_bounds@}
  {@coefficient_bounds_table@}
  {@plot_posterior_histograms@}
  {@plot_posterior_correlations@}
  {@fisher_diagonals_normalised@}
  {@plot_fisher_diagonals_heatmap@}
  {@endwith@}
  {@endwith@}
actions_:
  - report(main=True)
```

- Under `actions_:` it is `- fits::fitcontext::pcabasis coefficient_bounds_table`.
  Outputs carry the namespace in their name
  (`<fit_name>_fitcontext_pcabasis_coefficient_bounds_table.csv`), so they sit
  beside the coefficient-basis ones without clashing.
- The Fisher routines read the per-dataset Fisher matrices rotated into the
  components, so a row says which datasets fix that component. When no
  systematic is shared across datasets they sum to a diagonal matrix in this
  basis, and `global_information_table` gives the same numbers as
  `fisher_diagonals_normalised`. A shared one (a common luminosity, say) enters
  the likelihood the PCA is taken of but no per-dataset matrix, and the two
  tables then differ. A flat component's Fisher shares are noise and logged as
  such; `global_information_table` refuses it.
- It needs a likelihood to take the PCA of: `fits::pcabasis` alone, in a runcard
  of fits only, is refused. Everything the `fitcontext` recipe says about the
  PCA applies — a `pca_settings:` block, and no negative curvature at the
  fit's stored best fit, which a sampler fit with quadratics may have.
- `params_to_plot` is read as everywhere else, so inside `pcabasis` it must name
  components: `[PC2, PC1]`. A list naming only coefficients selects nothing
  there and stops the run; one serving both bases names both,
  `[OpD, PC2, PC1]`, each basis keeping the names it has.
- A component is a unit-norm combination of coefficients, so its bounds are in
  the same units. The bounds plot labels its axis `c_i` in either basis.
- The components diagonalise the Fisher matrix at the best fit, so their
  posterior correlations vanish only as far as the likelihood is Gaussian
  there: correlations in `plot_posterior_correlations` signal quadratic terms
  or prior edges that the PCA does not see.
- There is no comparison across fits: each has its own PCA, so `PC1` is a
  different direction in each. A `run_individual_*_fits` fit is rejected.

### Coefficient bounds table

`coefficient_bounds_table` tabulates, per fit, the confidence bounds of every
free coefficient. Template:
`report_post_fit.yaml`.

```yaml
template_text: |
  # Coefficient bounds
  {@with fits@}
  ## {@fit@}
  {@coefficient_bounds_table@}
  {@endwith@}
```

- One table per fit, one `<level>% CL` interval column per level;
  written to `tables/<fit_name>_coefficient_bounds_table.csv` as well as into
  the report.
- Bounds are **equal-tailed** percentiles of the posterior samples: 68% is the
  16th–84th percentile. Only free coefficients get a row; a fit that stored no
  samples raises.
- Unlike the correlation heatmap it **accepts a `run_individual_*_fits`
  output**: each coefficient's row comes from its own single-parameter fit.
- `bounds_levels` picks the levels, in percent (`95`, not `0.95` — that raises).
  Default `[68, 95]`. A single number works as an action argument
  (`{@coefficient_bounds_table(bounds_levels=90)@}`), but **a list has to be a
  top-level key**: the template parser splits action arguments on commas.

  ```yaml
  bounds_levels: [68, 95, 99.7]
  ```
- `round_val` sets the decimals of every cell (default `3`). It is separate
  from the heatmaps' `value_fmt`.
- `params_to_plot` restricts and orders the rows, as for the heatmaps below.

#### One table for all the fits

`coefficient_bounds_comparison_table` puts the fits side by side instead: one
table for the whole `fits:` list, the columns of each fit's own bounds table
grouped under that fit. It goes **outside** the `{@with fits@}` loop:

```yaml
template_text: |
  # Coefficient bounds
  {@coefficient_bounds_comparison_table@}
```

- Each fit is headed by the `label` of its `fits` entry, or by its directory
  name when there is none; two fits resolving to the same heading raise.
- Rows are the union of the fits' coefficients, in order of first appearance;
  a coefficient a fit did not sample is `nan` in its columns.
- It takes `bounds_levels`, `interval_types`, `params_to_plot` and `round_val`
  itself, as a top-level key or as an action argument, with the same meaning
  and defaults as `coefficient_bounds_table`. With `bounds_levels: 95` and the
  default interval type the table has exactly one column per fit.
- `params_to_plot` selects from the union, so its order holds whichever fit has
  which coefficient, and a fit with none of them keeps its columns, all `nan`.
  A list that selects nothing from any fit raises.
- Written to `tables/coefficient_bounds_comparison_table.csv`. The per-fit CSVs
  are only written if the report also asks for `coefficient_bounds_table`.

#### The chi2 of each dataset, fit by fit

`datasets_chi2_comparison_table` compares how well each fit describes its
data: the chi2 per data point of every dataset, at each fit's stored best-fit
point and at its baseline. Like the bounds comparison it takes the whole
`fits:` list and goes
**outside** any `{@with fits@}` loop; a runcard of `fits:` alone is enough,
since each fit's likelihood is rebuilt from its own setup (as under
`fits::fitcontext`):

```yaml
template_text: |
  # Dataset chi2
  {@datasets_chi2_comparison_table@}
```

- One table, in a block per data group, from the `group:` of each dataset
  (and external chi2) in each fit's own runcard; datasets without one are under
  `Other`, last. A dataset two fits put in different groups is listed under
  both. A single table rather than one per group, so that every group is drawn
  at the same column widths.
- Columns: a block per fit, headed by its label: its own `N_dat`, then its
  `chi2/N_dat` in two sub-columns, `best fit` and `baseline`. `N_dat` is per
  fit because fits may differ in their datasets (or their points, e.g. with
  different `data_path`s). The baseline is the
  fit's own (the `baseline_value` of its free coefficients, zero unless set, so
  the SM by default), so fits with different baselines are each compared with
  theirs and no SM fit is needed. `show_baseline_chi2: false` (a top-level
  key, or an action argument) leaves the `baseline` columns out. A dataset a fit does not have is empty in all
  of that fit's columns.
  `round_val` (default 3) sets the decimals.
- Each block ends in a `Total` row, the group's summed chi2 over its summed
  data points, fit by fit; the last row, `All` / `Total`, is the same over
  every dataset. The group is the first level of the index, so the report and
  the `.tex` draw a block per group; the CSV has no separator rows.
- In a `Total`, each fit's `N_dat` and `chi2/N_dat` are over the datasets of
  the block it has.
- Each dataset is evaluated on its own block of the fit covariance matrix:
  correlations between datasets are left out, of the totals too.
- Written to `tables/datasets_chi2_comparison_table.csv`, and as LaTeX to
  `tables/datasets_chi2_comparison_table.tex`, like every report table.
- Fits run one coefficient at a time (`run_individual_*_fits`) are refused:
  their best-fit values are not one point of the likelihood.

`data_groups_chi2_comparison_table` is the same comparison with only the
group totals: one row per data group (in the same order, `Other` last), then
`Total` over every dataset. It takes the same keys (`show_baseline_chi2`,
`round_val`), and its rows are exactly the `Total` rows of
`datasets_chi2_comparison_table`, so the two can go in one report:

```yaml
template_text: |
  # Chi2 by data group
  {@data_groups_chi2_comparison_table@}
```

Written to `tables/data_groups_chi2_comparison_table.csv` and `.tex`.

### Configuring an action

There is no settings block for how a figure looks, and none is needed: an
action's keyword parameters are resolved by reportengine like any other
resource, so a runcard sets them three ways.

As a **top-level key**, applying everywhere the parameter appears — the same
mechanism as `n_samples`, `seed` or `tol`:

```yaml
cmap: PuOr
colorbar: False
```

As an **action argument**, in a template or in `actions_`:

```yaml
template_text: |
  {@fits plot_posterior_correlations(cmap="PuOr", colorbar=False)@}
actions_:
  - fits plot_posterior_correlations(value_fmt="{:.3f}")
```

Argument values are parsed as YAML, so strings, numbers and booleans work.
**An action argument beats a top-level key** when both name the same
parameter — the specific wins.

The correlation, Fisher and global information heatmaps all take `cmap`,
`value_fmt` and `colorbar`, and they share those names, so one top-level `cmap:`
sets all three; use an action argument where they should differ. What is *not*
settable is what would stop two plots being comparable: the colour scale
([-1, 1] for correlations, 0–100% for Fisher and the GIM — the GIM's widening
only when a share falls outside it, see the smefit-analysis skill),
square cells, and the correlation heatmap's heading, which is always the fit's
label so that every heatmap says which fit it is.

### Choosing which coefficients a report shows

`params_to_plot` restricts every routine that takes it to the coefficients
named, in the order named — a global fit's correlation heatmap is unreadable
with tens of operators on a side, and the interesting block is a handful of
them.

```yaml
params_to_plot: [OtG, OtW, OpQM, OpQ3]
```

It is the mechanism above, but the one key meant to be shared: sharing keeps a
report's figures and tables talking about the same operators in the same order.
Taken today by `plot_posterior_correlations`, `plot_posterior_histograms(_comparison)`, `fisher_diagonals_normalised`,
`global_information_table` and `coefficient_bounds_table` — so the Fisher and
GIM tables' CSVs and the heatmaps drawn from them are restricted together, and a bounds table lists the same operators as
the correlation heatmap beside it. An action argument still overrides it for one figure.

- Write it as a YAML list of coefficient names — the raw names, not their LaTeX
  labels. Nothing validates the list, so a name is either matched or skipped.
- **Order is the runcard's**, not alphabetical: write operators in the order
  they should be read, grouped by sector if that helps.
- **Each fit keeps the largest subset it has.** A name a given fit never fitted
  is left out of that fit's heatmap and logged, so one list can head several
  fits with different coefficients. A list matching *nothing* raises instead —
  that is a misspelling, not a subset.

Three things to know about the mechanism:

- **An argument that is not a parameter of the action is silently ignored.**
  reportengine matches arguments against the action's signature
  (`_make_callspec`, `reportengine/resourcebuilder.py`) and drops the rest, so
  `cmpa="PuOr"` does nothing and says nothing. Check the spelling against the
  signature in `actions.md`.
- **The same action cannot appear twice with different arguments.** The node's
  namespace key is built from the action's *name* only
  (`_create_default_key`), so both calls collapse to one node and one output
  file: the first set of arguments wins, the second is dropped silently. Two
  variants of one figure need two providers.
- **A parameter has to be a parameter.** Only what a provider declares can be
  set this way, which is the deliberate limit on how much of a plot a runcard
  controls — see `smefit-dev` before adding one.

## Precision and performance

- `smefit <runcard> -f32` switches JAX to float32 — faster, but check
  convergence.
- `chi2_timing` as an action benchmarks the likelihood before committing to an
  expensive sampler; it is an optional action in the `ultranest_fit.yaml` and
  `blackjax_fit.yaml` templates.
- For samplers, start from the template settings; increase
  `min_num_live_points` / `n_live` only when posteriors look under-resolved.
