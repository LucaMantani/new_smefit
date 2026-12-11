# Theory tables

Each dataset comes with a JSON file `theory/<name>.json` holding the SM and
EFT predictions for each of its data points:

```text
{
  "best_sm": [ ... ],
  "scales": [ ... ],
  "theory_cov_current": [[ ... ], ... ],
  "LO": {
    "SM": [ ... ],
    "OtG": [ ... ],
    "OtG*OtG": [ ... ],
    "OtG*OpWB": [ ... ],
    ...
  },
  "NLO_QCD": { ... }
}
```

| Key | Content |
|---|---|
| `best_sm` | the best available SM prediction for each point. This is $\sigma_{\rm SM}$ in the fit. |
| `scales` | the energy scale of each point in GeV. Used by RGE running (`obs_scale: dynamic`) and by `max_scale` cuts. |
| `theory_cov_<variant>` | an `n_dat` × `n_dat` theory covariance matrix, used with `use_theory_covmat: True` |
| `LO`, `NLO_QCD`, … | the EFT predictions at one perturbative order, one key per order |

Inside each order:

- `"SM"` is the SM prediction at that order. It is kept for reference: the fit
  always uses `best_sm`.
- `"<Op>"` is the linear coefficient $\kappa_{i}$ of operator `<Op>`.
- `"<OpA>*<OpB>"` is the quadratic coefficient $\widetilde{\kappa}_{ij}$,
  stored once per pair. It is read only with `use_quad: True`.

The prediction for each point is then

$$
\sigma^{(\rm th)} = \sigma_{\rm SM}^{\rm best}
+ \sum_i \kappa_i^{(\rm order)}\, c_i
+ \sum_{i \le j} \widetilde{\kappa}_{ij}^{(\rm order)}\, c_i c_j ,
$$

with the coefficients in units of $\mathrm{TeV}^{-2}$ ($\Lambda = 1$ TeV). The
EFT terms are always given in the Warsaw basis.

## Choosing the order and the theory covariance

Each dataset entry in a runcard picks its order and, optionally, its theory
covariance variant:

```yaml
datasets:
  - {name: ATLAS_tt_13TeV_ljets_2016_Mtt, order: NLO_QCD}
  - {name: FCCee_Zdata, order: LO, theory_cov: aggressive}   # reads theory_cov_aggressive
  - {name: LEP1_EWPOs_2006, order: LO, theory_cov: zero}     # no theory covariance for this one
```

The available orders and variants differ from dataset to dataset. Some
datasets have unusual ones, such as `NLO_EW_only_for_ZH`. They are the keys of
the theory file: `smefit_db.py info <name>` lists them ([](database.md)). The
default `theory_cov` is `current`.
