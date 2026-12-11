# smefit output layout

`smefit <runcard.yaml> [-o DIR]` writes everything under one output directory
(default: the runcard filename stem, created in the working directory).

```
<output>/
  input/
    runcard.yaml          # copy of the runcard (reportengine bookkeeping;
                          #  required later by bayesian_update)
    lockfile.yaml         # reportengine lockfile
    manifest.json         # written by every run_*_fit action: sha256 of each
                          #  commondata/theory file and external chi2 module,
                          #  database and smefit git commits
  figures/  tables/       # created on every run; populated by table/figure actions
                          #  (Fisher, chi2_scan_table, mass_scan_table,
                          #   plot_chi2_scan_<coefficient>.*); each table is
                          #  <name>.csv (tab separated) and <name>.tex, a
                          #  booktabs longtable to \input (not dataset_table);
                          #  in the report, a "Copy LaTeX" button follows
                          #  each such table
  fit_results.json        # written by every run_*_fit action
  ultranest_logs/         # UltraNest working dir (resume data, diagnostics)
  blackjax_logs/          # BlackJAX log dir
    nested_samples.csv    #  algorithm: nested_sampling — anesthetic NestedSamples
    nested_diagnostics.json # algorithm: nested_sampling — `converged` verdict,
                          #  logZ/D_KL/logL_P/d_G (with errors), ess_posterior
                          #  and its efficiency, termination margin
    nuts_samples.csv      #  algorithm: nuts — thinned draws, one column per parameter
    nuts_diagnostics.json #  algorithm: nuts — `converged` verdict first, then
                          #  split R-hat, bulk + tail ESS, divergences, step
                          #  sizes, and the cost
                          #  model (leapfrogs_per_draw_*, tree_depth_*,
                          #  treedepth_saturation, total_gradient_evaluations,
                          #  ms_per_gradient)
  rge_matrix.pkl          # RGE matrices per scale, saved when an rge block ran;
                          #  reusable via rge.rg_matrix in later runcards
  pseudodata/             # written by the write_pseudodata action
    <dataset>.yaml        # projected commondata (+ theory JSON copies for _proj sets)
  dataset_table.tex       # write_dataset_table: LaTeX xltabular of the datasets
  dataset_table.bib       #  and the INSPIRE BibTeX it cites (only with
                          #  fetch_bibtex: true)
  dataset_table_preview.tex  # compile_pdf: true — the table as a PDF document,
  dataset_table_preview.pdf  #  compiled with pdflatex (no auxiliaries kept)
  index.html              # report action output, alongside the index.md it was
  index.md                #  rendered from, plus report.css / report.template
```

Table and figure actions (Fisher, chi2/mass scans) write only into `tables/`
and `figures/` — a run whose `actions_:` contains no `run_*_fit` produces no
`fit_results.json` at all. `@figuregen` actions such as `plot_chi2_scan` emit
one file per yielded item, suffixed with its name
(`figures/plot_chi2_scan_<coefficient>.png`).

## fit_results.json schema (joint fit)

Written by `FitResult.write` (`smefit/fit_result.py`):

| Field | Meaning |
|---|---|
| `free_parameters` | names of the fitted coefficients |
| `num_data`, `n_free`, `ndof` | data points, free parameters, `num_data - n_free` |
| `max_loglikelihood` | log-likelihood at the best-fit point |
| `chi2`, `chi2_ndof` | chi2 at best fit and per degree of freedom |
| `logz` | log-evidence (nested sampling only, else null) |
| `best_fit_point` | `{coefficient: value}` — includes derived (constrained) coefficients |
| `std` | `{coefficient: standard deviation}` |
| `bic`, `aic` | information criteria |
| `samples` | `{coefficient: [posterior samples]}` — null for pure best-fit runs |
| `prior_specs` | the prior each free coefficient used |
| `whitening_transformation`, `whitening_active` | set when the fit ran in whitened space |

Load a fit back in Python with `Fit.from_folder("<output>")` (takes the
directory, not the file): it reads this file *and* `input/runcard.yaml`, so the
fit comes back with how it was configured — `use_quad`, `fit_type`,
`individual_fit` — alongside its numbers, under `.fit_results`.
`FitResult.from_json("<output>")` reads this file alone, and plain `json.load`
does for quick lookups.

What the fit was *computed from* — its `eft_model`, `theory`, `chi2` — is not
stored; rebuild it through the API from the loaded fit:

```python
from smefit.api import smefitAPI
from smefit.fit_result import Fit

fit = Fit.from_folder("<output>")
model = smefitAPI.eft_model(**fit.rebuild_runcard())
```

`rebuild_runcard()` is the fit's runcard with its own `rge_matrix.pkl` as
`rge.rg_matrix`, so the RGE is not rerun. It needs the fit's database present
locally. The matrices themselves are `fit.rge_cache` (an `RGECache`, loaded on
first use).

A runcard names paths, not versions, so `rebuild_runcard()` also checks the
inputs it would rebuild from against the fit's `input/manifest.json`
(an `InputManifest`, `smefit/input_manifest.py`):

- a commondata/theory file or external chi2 module whose content **changed**
  since the fit ran raises a `ValueError`, naming the files: the rebuilt
  likelihood would not be the fit's. In Python,
  `rebuild_runcard(allow_changed_inputs=True)` rebuilds from the current files
  anyway, with a warning; a `bayesian_update` never does;
- a **missing** input file, and a different smefit commit, are only
  warned about.

Fits written before the manifest was introduced have none and are not checked.
Only the module file of an external chi2 is hashed — anything it loads by
itself is not covered.

## fit_results.json schema (individual fits)

`run_individual_*_fits` writes a single merged top-level `fit_results.json`,
via `FitResultGroup.write`. There is no file per coefficient: each fit's slice
of this payload is a complete single-fit result, and `FitResultGroup.from_payload`
reads it back as such.

| Field | Meaning |
|---|---|
| `free_parameters` | the coefficients fitted, each on its own |
| `num_data`, `n_free` | data points, and how many coefficients were fitted |
| `best_fit_point` | `{coefficient: value}` |
| `std` | `{coefficient: standard deviation}` |
| `chi2`, `chi2_ndof`, `logz` | per-coefficient dictionaries here, not scalars |
| `ndof`, `bic`, `aic` | per-coefficient dictionaries too, each fit's own value |
| `samples` | `{coefficient: [posterior samples]}` — null for pure best-fit runs |
| `prior_specs` | the prior each coefficient used |
| `whitening_active` | whether the fits ran in whitened space |

Nothing in the payload records that the fit was run one coefficient at a time —
that is read off the `run_individual_*_fits` action in `input/runcard.yaml`,
which is why `Fit.from_folder` needs the whole directory. It hands back a
`FitResultGroup`, one genuine single-parameter `FitResult` per coefficient.

## Reading constraints from samples

```python
import json, numpy as np

d = json.load(open("<output>/fit_results.json"))
s = np.array(d["samples"]["OpWB"])
lo, hi = np.percentile(s, [2.5, 97.5])  # 95% interval
```
