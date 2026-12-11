# Whitening and Bayesian updating

## Whitening

```yaml
whitening:
  sigma_prior: 5.0     # whitened prior: uniform in [-sigma_prior, sigma_prior] per direction
  eps: 1e-8            # regularisation of the Hessian
  shift: baseline      # centre: 'baseline' (default) or 'gradient_descent'
```

Whitening reparametrises the free coefficients so that the $\chi^2$ is
approximately isotropic around a centre point, and the sampler explores
that well-conditioned space ([](../theory/fitting_methods.rst)). It helps
whenever the coefficients' sensitivities differ by orders of magnitude, which
is the rule in global fits. It is strongly recommended with NUTS.

- The priors of the free coefficients are replaced by
  $[-\sigma_{\rm prior}, \sigma_{\rm prior}]$ in every whitened direction. The
  `prior:` entries in the runcard are ignored, but each free coefficient still
  needs `free: True`. Choose `sigma_prior` large enough that the posterior
  falls to zero inside it.
- `shift: baseline` centres the transform on the coefficients' `baseline_value`
  (zero by default). `shift: gradient_descent` centres it on the
  gradient-descent best fit, which is better when the posterior is far from the
  SM. That option also needs a `gradient_descent_settings` block, and
  `optimizer_settings` if the defaults do not suit.
- Directions that the data do not constrain get their scale from `eps` alone:
  their prior reaches out to about $\sigma_{\rm prior}/\sqrt{\epsilon}$. The log
  reports the condition number of the Hessian and how many directions fall
  below `eps`. Many unconstrained directions are a reason to prefer nested
  sampling over NUTS.
- Whitening cannot be combined with `bayesian_update`.

The stored samples are always in physical coefficients.

## Bayesian updating

```yaml
bayesian_update:
  name: my_previous_fit          # the fit folder
  path: smefit_results/fits      # optional: where to look (this is the default)
```

or simply `bayesian_update: my_previous_fit`. The posterior of the previous fit
becomes the prior of this one, computed exactly by rebuilding the previous
fit's likelihood from its stored runcard
([](../theory/fitting_methods.rst)). The previous fit is looked up like a
`fits:` entry and downloaded from the server if it is missing.

- Do not repeat the datasets of the previous fit, or they are counted twice.
- The previous fit's folder must contain `fit_results.json` and
  `input/runcard.yaml`, which every fit writes, and its database must be
  available locally. Its stored RGE matrix is reused.
- If any commondata file, theory file or external module of the previous fit
  has changed since it was run, the update stops. These are checked against the
  hashes in its `input/manifest.json`. Restore the files, or rerun the previous
  fit.
- The update works with `run_blackjax_fit`, with either algorithm, but not with
  `run_ultranest_fit`.
