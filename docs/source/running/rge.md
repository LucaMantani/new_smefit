# Renormalisation-group running

The Wilson coefficients run with the energy scale. When they are defined at a
high scale $\mu_0$, for instance the mass of the new physics, they have to be
evolved down to the scale of each measurement before the predictions are
computed. In SMEFiT this is turned on by an `rge` block:

```yaml
rge:
  init_scale: 10000.0        # GeV: the scale mu_0 of the fitted coefficients (required)
  obs_scale: dynamic         # 'dynamic': each point's own scale; or a fixed scale in GeV
  smeft_accuracy: integrate  # 'integrate' (numerical solution) or 'leadinglog' (faster)
  yukawa: top                # Yukawa couplings kept in the running: 'top', 'full' or 'none'
  adm_QCD: False             # True: QCD anomalous dimensions only
```

With `obs_scale: dynamic`, each data point is evolved to its own scale, the
`scales` entry of its theory file. A fixed `obs_scale` evolves all points to
the same scale. The evolution is computed with the `wilson` package
{cite:p}`Aebischer:2018bkb` and is linear in the coefficients, so it is
precomputed as one matrix per scale ([](../theory/smeft.rst)). Running mixes
operators: a coefficient fitted at $\mu_0$ can affect a measurement that does
not depend on it directly at the observable scale.

Leave out the `rge` block when the coefficients are defined at the scale of the
observables.

## Reusing the RGE matrix

Computing the RGE matrix can take minutes. Every run that uses it saves the
matrices to `<output>/rge_matrix.pkl`, and a later run can reuse them:

```yaml
rge:
  init_scale: 10000.0
  rg_matrix: my_previous_fit      # a fit name, looked up in smefit_results/fits/
```

`rg_matrix` can be:

- a fit name, looked up like a `fits:` entry and downloaded from the server if
  it is missing locally;
- a folder containing an `rge_matrix.pkl`, written `./name` when it is a local
  folder with a bare name;
- the pickle file itself.

The stored matrices are keyed by scale. If the new run needs scales or
coefficients the file does not have, only the missing ones are computed. To
compute and save the matrix without running a fit, run the `rge_matrix`
action:

```yaml
actions_:
  - rge_matrix
```

The fit's `rge_matrix.pkl` covers the `datasets` only. External likelihoods
build their own when they are loaded, and can save and reuse it through their
own `save_rge_path` and `rg_matrix` keys ([](../inputs/external_chi2.md)).

Template: `rge.yaml`.
