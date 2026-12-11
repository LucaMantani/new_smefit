# Running fits

A fit is an action under `actions_:`, together with its settings block. They
must agree: `run_ultranest_fit` reads `ultranest_settings`, `run_blackjax_fit`
reads `blackjax_settings`, and so on. [](../theory/fitting_methods.rst)
explains what each method computes.

| Fit | Action | Settings | Use it when |
|---|---|---|---|
| Analytic | `run_analytic_fit` | none | the model is linear: exact, seconds |
| Hessian | `run_hessian_fit` | `optimizer_settings`, `gradient_descent_settings`, `hessian_settings` | a quick Gaussian approximation of a nonlinear fit |
| UltraNest | `run_ultranest_fit` | `ultranest_settings` | the reference nested sampler on the CPU, with the evidence |
| BlackJAX nested sampling | `run_blackjax_fit` | `blackjax_settings` with `algorithm: nested_sampling` | nested sampling on the GPU, with the evidence; multimodal posteriors |
| BlackJAX NUTS | `run_blackjax_fit` | `blackjax_settings` with `algorithm: nuts` | smooth, high-dimensional posteriors when the evidence is not needed |

Every fit action writes `fit_results.json` and prints a summary: best fit,
standard deviation and prior of each coefficient, $\chi^2$, $\chi^2/n_{\rm dof}$
and, for nested sampling, $\log Z$ ([](output.md)). Each also has a
one-coefficient-at-a-time variant, `run_individual_*_fits` ([](scans.md)).

A fit's posterior is stored as `n_samples` samples, 10000 by default. Set
it as a top-level key (the Hessian fit reads it from `hessian_settings`
instead):

```yaml
n_samples: 20000
```

## Analytic

```yaml
use_quad: False
actions_:
  - run_analytic_fit
```

This is the exact solution of the linear problem: no settings, no prior, and
a result within seconds even with many coefficients. It requires
`use_quad: False`, only linear constraints between coefficients, and no
`external_chi2`. Template: `analytical_fit.yaml`. The random `seed` of the
Gaussian sampling can be set as a top-level key.

## Hessian

```yaml
optimizer_settings:
  optimizer: adam                       # any optax optimiser
  optimizer_hyperparams: {learning_rate: 0.001}
  clipnorm: null                        # optional gradient clipping
  scheduler: null                       # optional optax learning-rate schedule
gradient_descent_settings:
  n_steps: 2000
  tol: 1.0e-8                           # stop when the gradient norm is below this
hessian_settings:
  n_samples: 10000
  seed: 42
actions_:
  - run_hessian_fit
```

Gradient descent finds the minimum of the $\chi^2$, starting from the
`baseline_value` of each coefficient. The posterior is then the Gaussian
defined by the inverse Hessian there. Any [optax](https://optax.readthedocs.io)
optimiser and schedule can be named, with its arguments passed verbatim:

```yaml
optimizer_settings:
  optimizer: adam
  optimizer_hyperparams: {learning_rate: 1.0e-3}
  scheduler:
    name: linear_schedule
    params: {init_value: 1.0e-3, end_value: 1.0e-6, transition_begin: 3000, transition_steps: 10000}
```

Check in the log that the descent converged, and raise `n_steps` if it did not.
Template: `hessian_fit.yaml`.

## UltraNest

```yaml
ultranest_settings:
  ReactiveNS_settings:          # passed to ultranest.ReactiveNestedSampler
    vectorized: False
    ndraw_max: 500
  Run_settings:                 # passed to ReactiveNestedSampler.run
    min_num_live_points: 400
    min_ess: 50
    frac_remain: 0.01
  SliceSampler_settings:        # optional: use a slice step sampler
    nsteps: 100
  ultranest_seed: 123456
  sampler_plot: False           # write UltraNest's own diagnostic plots
actions_:
  - run_ultranest_fit
```

The three sub-blocks are passed straight to
[UltraNest](https://johannesbuchner.github.io/UltraNest/): any argument of
`ReactiveNestedSampler` or of its `run` method can be set. With
`SliceSampler_settings`, new points are drawn with a slice step sampler instead of
region sampling, which scales better with the number of dimensions. The
sampler's working files go to `<output>/ultranest_logs/`, and with
`resume: True` in `ReactiveNS_settings` an interrupted run continues from them.
Template: `ultranest_fit.yaml`.

## BlackJAX nested sampling

```yaml
blackjax_settings:
  algorithm: nested_sampling
  n_live: 500             # live points
  repeats: 3              # slice-sampling steps per dimension, per replacement
  delete_fraction: 0.5    # fraction of live points replaced per iteration
  log_precision: -2       # stop when log Z_live - log Z < this
  seed: 0
actions_:
  - run_blackjax_fit
```

The whole run is compiled with JAX, so it runs on a GPU when one is available.
After the run, `<output>/blackjax_logs/nested_diagnostics.json` holds the
diagnostics, `converged` first:

`logz`, `logz_std`
: the evidence and its uncertainty. If the uncertainty is above about 1 nat,
  the evidence cannot support a model comparison: raise `n_live`, since the
  error scales as $\sqrt{D_{\rm KL}/n_{\rm live}}$.

`D_KL`
: the compression from prior to posterior, in nats. The run should take about
  `n_live * D_KL` dead points. If it took far fewer, it stopped early: lower
  `log_precision`.

`d_G`
: the Bayesian model dimensionality, the number of directions the data
  constrain. A value well below the number of free coefficients means that
  some directions are flat.

`ess_posterior`
: the effective number of posterior samples. It caps how many samples are
  stored: if it is below `n_samples`, raise `n_live` or `repeats`, or lower
  `n_samples`.

Template: `blackjax_ns_fit.yaml`.

## BlackJAX NUTS

```yaml
blackjax_settings:
  algorithm: nuts
  num_chains: 4                # run in parallel
  num_warmup: 1000             # adaptation draws, discarded
  num_samples: 2500            # draws per chain, thinned to n_samples
  target_acceptance_rate: 0.8  # raise towards 0.95 if divergences appear
  max_num_doublings: 10        # cap on the trajectory length, 2**10 steps
  seed: 0
whitening:                     # strongly recommended with NUTS
  sigma_prior: 10.0
actions_:
  - run_blackjax_fit
```

NUTS uses the exact gradient of the $\chi^2$. On a smooth, unimodal posterior
it reaches a given number of effective samples far faster than nested sampling,
but it gives no evidence (`logz` is `null`): compare models with `bic`/`aic`
instead. Use it with `whitening:` and in double precision. Gradient MCMC in
`-f32` is prone to divergences.

Read `<output>/blackjax_logs/nuts_diagnostics.json` before trusting the
posterior. If `converged` is `false`, the run failed outright: the log names
the check that failed. Otherwise:

| Diagnostic | Healthy | If not |
|---|---|---|
| `max_rhat` | < 1.01 | chains have not mixed: raise `num_warmup`/`num_samples`, or enable whitening |
| `divergences` | 0 | the step size is too large for the curvature: raise `target_acceptance_rate`, or enable whitening |
| `min_ess`, `min_ess_tail` | ≳ 100 per chain | correlated draws, same remedies. A posterior pressed against a prior bound also shows here: widen the prior. |
| `treedepth_saturation` | ≪ 1 | every draw pays the maximum trajectory length: the posterior is badly conditioned. Enable or strengthen whitening. |

The run time is `draws × leapfrogs_per_draw × ms_per_gradient`, and all three
factors are reported. `ms_per_gradient` is the cost of the likelihood.
`leapfrogs_per_draw_mean` reflects the geometry of the posterior: 8–64 steps
for a well-conditioned one, up to `2**max_num_doublings` for a badly
conditioned one. Template: `blackjax_nuts_fit.yaml`.

## Precision and performance

- Use `run_analytic_fit` whenever the model is linear. Samplers are overkill
  there.
- Benchmark the likelihood before an expensive run with the `chi2_timing`
  action (template `time_likelihood.yaml`).
- `smefit -f32` runs in single precision: faster and lighter on memory. Check
  the result against a double-precision run before relying on it.
- The RGE matrix often dominates the start-up time. Every run saves it, and
  later runs can reuse it ([](rge.md)).
- The cost of nested sampling grows with the number of live points and with
  the number of free coefficients. Make quick checks with fewer live points.
