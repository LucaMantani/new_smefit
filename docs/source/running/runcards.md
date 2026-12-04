# Runcards

A runcard is a YAML file that describes an analysis completely: the data, the
theory settings, the coefficients, and the actions to perform. It is run with

```bash
smefit runcard.yaml [-o output_folder]
```

and everything the run writes goes into the output folder, which defaults to the
runcard's name ([](output.md)).

## How a runcard is executed

SMEFiT is built on [reportengine](https://github.com/NNPDF/reportengine). The
runcard lists *actions* under `actions_:`. Every action is a Python function,
and its arguments are resources: `data`, `theory`, `fit_covmat`, `chi2`,
`prior`, …. reportengine builds each resource from runcard keys or from other
resources, so a run computes exactly what its actions need and nothing else.
The analytic fit needs the $\chi^2$, which needs the data, the theory and the
covariance matrix, and so on down to the runcard keys.

Two consequences follow:

- A key that no action needs is ignored. A misspelled key is ignored too, with
  only a warning in the log. Check a runcard with the validator before a long
  run:

  ```bash
  python .agents/skills/smefit-runcard/scripts/validate_runcard.py my_runcard.yaml
  ```

  It reports unknown keys, missing datasets and operators, an action paired
  with the wrong settings block, and so on. `smefit --dry my_runcard.yaml`
  builds the whole dependency graph without running anything.
- An action's keyword parameters are resources too. They can be set as a
  top-level key or as an argument of the action ([](../reports/reports.md)).

## Anatomy

```yaml
# --- inputs -----------------------------------------------------------------
data_path: smefit_database/commondata      # experimental data (see Paths below)
theory_path: smefit_database/theory        # theory tables

# --- likelihood -------------------------------------------------------------
use_quad: False            # include O(1/Lambda^4) terms?
use_t0: True               # t0 prescription for multiplicative systematics
use_theory_covmat: True    # add the theory covariance matrix
max_scale: 3000            # optional: drop data points above 3 TeV

rge:                       # optional: coefficients defined at a high scale
  init_scale: 10000.0

datasets:
  - {name: LEP1_EWPOs_2006, order: LO, group: LEP}
  - {name: ATLAS_tt_13TeV_ljets_2016_Mtt, order: NLO_QCD, group: top}

coefficients:
  OpWB: {free: True, prior: {dist: uniform, low: -0.5, high: 0.5}}
  OpD:  {free: True, prior: {dist: uniform, low: -0.5, high: 0.5}}
  OpBox: {free: False, value: 0.0}

# --- what to do -------------------------------------------------------------
ultranest_settings:        # the settings block of the chosen action
  Run_settings: {min_num_live_points: 500}
actions_:
  - run_ultranest_fit
```

The covariance flags are described in [](../inputs/covariance.rst),
coefficients and priors in [](coefficients.md), the fitting actions and
their settings blocks in [](fits.md), and `rge` in [](rge.md).
[](../reference/runcard_keys.md) lists every key with its default.

## Paths

Every path in a runcard can be absolute, or start with a *prefix* defined in the
machine-specific `.config/paths.yaml` ([](../getting_started/local_setup.md)):

| Prefix | Points to |
|---|---|
| `smefit_database/` | the database clone: `commondata`, `theory`, `external_chi2` |
| `new_smefit/` | this repository, e.g. its `external_chi2/` modules |
| `smefit_results/` | local fits and reports, synchronised with the server |

A runcard written with prefixes runs unchanged on any machine where
`smefit_setup_local` has been run, so it can be shared as it is. A fit
referenced under `smefit_results/` (in `fits:`, `bayesian_update:` or
`rg_matrix:`) is downloaded from the server automatically if it is not
available locally.

## Datasets

Each entry of `datasets:` is a mapping:

| Key | Meaning |
|---|---|
| `name` | the dataset, as in `commondata/<name>.yaml` and `theory/<name>.json` |
| `order` | the perturbative order of the EFT predictions: a key of the theory file, e.g. `LO`, `NLO_QCD` |
| `theory_cov` | optional: the theory covariance variant (default `current`, or `zero` for none) |
| `stat_unc`, `syst_unc` | optional: `zero` switches off the statistical or systematic uncertainties of this dataset ([](../inputs/data.md)) |
| `group` | optional: a label that aggregates datasets in report tables and Fisher matrices |
| `max_scale` | optional: an energy cut for this dataset only (below) |

## Cutting data above an energy scale

`max_scale` (in GeV) removes every data point whose scale, the `scales` entry
of its theory file, lies above the cut. The point is removed from the data, the
predictions and the covariance matrices alike. A point exactly at the cut is
kept. This is how the validity of the EFT expansion is tested, by fitting with
progressively lower cuts.

```yaml
max_scale: 3000.0                       # global cut
datasets:
  - {name: ATLAS_tt_13TeV_ljets_2016_Mtt, order: NLO_QCD, max_scale: 1500}  # its own cut
  - {name: FCCee_240_H_HADR, order: LO, max_scale: null}                     # exempt
  - {name: CMS_tt_13TeV_ljets_2016_Mtt, order: NLO_QCD}                     # global cut
```

- A dataset's own `max_scale` overrides the global one, and `null` exempts it.
- A cut that removes every point of a dataset is an error: drop the dataset or
  exempt it.
- External likelihoods take the cut in the same way, through their own entry
  ([](../inputs/external_chi2.md)).
- For a binned distribution, check which point of each bin the theory file's
  scale stands for.

## Actions and namespaces

`actions_:` lists what to run, in order. [](../reference/actions.md) lists
every action. An action can be preceded by a *namespace*, which runs it once
for each element of a list:

```yaml
actions_:
  - run_analytic_fit                           # once
  - fits plot_posterior_correlations           # once per entry of `fits:`
  - fits::fitcontext fisher_diagonals_normalised   # per fit, in that fit's own setup
```

Namespaces are mostly used in reports, see [](../reports/reports.md). Each
template runcard in `template_runcards/` is a working example of one kind of
analysis ([](../reference/templates.md)).
