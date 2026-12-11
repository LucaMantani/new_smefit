# Individual fits and scans

These analyses look at one coefficient at a time
([](../theory/individual_fits.rst)).

## Individual fits

Every fitting action has a variant that fits each free coefficient on its own,
with the other free coefficients set to zero:

| Joint fit | Individual fits |
|---|---|
| `run_analytic_fit` | `run_individual_analytic_fits` |
| `run_hessian_fit` | `run_individual_hessian_fits` |
| `run_ultranest_fit` | `run_individual_ultranest_fits` |
| `run_blackjax_fit` | `run_individual_blackjax_fits` |

They read the same settings blocks as the joint fit. Each coefficient's fit is
written to `<output>/individual_fits/<coefficient>/`, and a summary of all
of them to `<output>/fit_results.json` ([](output.md)). The reports accept
individual fits wherever per-coefficient results make sense: bounds tables and
plots, histograms, mass reach. They refuse them where a joint posterior is
needed, such as correlations or Fisher information. Template:
`blackjax_individual_fit.yaml`.

## $\chi^2$ scans

A scan evaluates the $\chi^2$ on a grid along each free coefficient in turn,
holding the others at zero. Nothing is fitted:

```yaml
coefficients:
  OpWB: {free: True, prior: {dist: uniform, low: -0.5, high: 0.5}}
  OpD:  {free: True, prior: {dist: uniform, low: -0.5, high: 0.5}}
chi2_scan_settings:
  n_points: 50              # grid points per coefficient
actions_:
  - chi2_scan_table         # the values, as a table
  - plot_chi2_scan          # one figure per coefficient
```

The grid spans each coefficient's `uniform` prior. A coefficient with any other
prior, or none, is scanned over $[-1, 1]$ with a warning. The scan costs
$n_{\rm free} \times n_{\rm points}$ evaluations of the $\chi^2$, and writes
only to `tables/` and `figures/`: there is no `fit_results.json`.

## Mass scans

A mass scan evaluates the $\chi^2$ as a function of the mass of a UV model,
with every Wilson coefficient tied to that mass by an expression:

```yaml
rge:
  init_scale: 10000.0      # replaced by the mass at every scan point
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

Template: `mass_scan.yaml`.


- There must be exactly one free coefficient, the mass. Its uniform prior is
  the scanned range, **in TeV**. Wilson coefficients are in TeV⁻², so
  `expr: "1/m**2"` needs no conversion.
- At every point the mass is also the matching scale: `rge.init_scale` is set
  to it (converted to GeV), and the RGE matrix is recomputed. A mass scan
  therefore costs `n_points` times the start-up cost of a fit. Start with a
  small `n_points`. A cached `rg_matrix` is not used.
- The result is the `mass_scan_table` action, written to `tables/`.
