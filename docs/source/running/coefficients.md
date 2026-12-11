# Coefficients and priors

The `coefficients:` block lists every coefficient that enters the analysis.
Each entry is `Name: {...}`, and each coefficient is one of three kinds. The
rules below are checked when the runcard is read, and a violation stops the run
at once.

## Free coefficients

A free coefficient is fitted:

```yaml
coefficients:
  OpWB: {free: True, prior: {dist: uniform, low: -0.5, high: 0.5}}
  OtG:  {free: True, prior: {dist: gaussian, mean: 0.0, std: 1.0}}
```

- `free: True` is the default.
- `prior` is the prior distribution: `uniform` with `low`/`high`, or
  `gaussian` (alias `normal`) with `mean`/`std`. It is used only by the
  samplers (UltraNest, BlackJAX) and to set the range of scans. The analytic and
  Hessian fits ignore it. With `whitening` or `bayesian_update` the prior is
  replaced automatically ([](advanced.md)).
- `baseline_value` (default `0.0`) is the coefficient's reference point: where
  gradient descent starts, the point returned by
  `gradient_descent_settings: {sm_solution: True}`, the centre of the whitening
  transform, and the "baseline" column of the $\chi^2$ comparison tables. It
  can be set to a non-zero value, for instance when the reference model is not
  the SM.

A free coefficient does not have to be a Wilson coefficient. An auxiliary
parameter that is used only inside expressions (below), such as a coupling or a
mass, is declared in the same way.

## Fixed coefficients

```yaml
  OpBox: {free: False, value: 0.1}
```

The coefficient is set to `value` and not fitted. `prior`, `expr` and `vars`
are not allowed.

## Constrained coefficients

A coefficient can be a function of others:

```yaml
  OtG:
    free: False
    vars: [y, OpWB]
    expr: "y**2 + 0.5*OpWB**2"
```

- `expr` is an expression in the names listed in `vars`. `vars` must be
  non-empty and list coefficients defined in the same runcard, free or fixed.
- The expression is evaluated with no Python built-ins. The only functions and
  constants available are `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`,
  `tan` and `pi`, all from JAX, so the constraint stays differentiable.
- `prior` and `value` are not allowed.

Constraints express relations imposed by theory or by other data:

```yaml
  # electroweak-precision relations among Higgs-sector coefficients
  OpqMi: {free: False, vars: [OpD, OpWB], expr: "0.9248*OpD + 1.8347*OpWB"}
  O3pq:  {free: False, vars: [OpD, OpWB], expr: "-0.8415*OpD - 1.8347*OpWB"}
```

and they define UV models matched onto the SMEFT, where the Wilson
coefficients are functions of a few couplings and masses:

```yaml
  # a heavy vector-like quark: one coupling g, mass m in TeV
  g: {free: True, prior: {dist: uniform, low: -3.0, high: 3.0}}
  m: {free: False, value: 2.0}
  Opt: {free: False, vars: [g, m], expr: "g**2 / m**2"}
  Otp: {free: False, vars: [g, m], expr: "-0.5 * g**2 / m**2"}
```

A nonlinear constraint makes the predictions nonlinear in the free
parameters, even with `use_quad: False`. The analytic fit then no longer
applies.

## Which coefficients enter the fit

Only the coefficients in the runcard enter the model. Operators that appear in
the theory files but not in the runcard are fixed to zero. If a coefficient
enters no prediction and no expression, SMEFiT logs a warning naming it. Such
a coefficient is constrained only by its prior, or by an external likelihood.
A misspelled operator name is the usual cause.

Coefficient names must match the keys of the theory files exactly. Look them
up in the database ([](../inputs/database.md)) rather than guessing.

## Priors

```{include} ../../../.agents/skills/smefit-runcard/references/priors.md
:start-line: 4
```
