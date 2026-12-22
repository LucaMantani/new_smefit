# Plan: fold the marginal pulls of #216 into `pull_types`

Temporary working note for PR #216. Delete this file before the PR is merged.

## Why

Luca's review of #213 (point 1) asked for one pull action with several pull types:
#213 provides `plot_coefficient_pulls`, the `pull_types` key, `Fit.pulls` and the
`likelihood_ratio` type; #216 should only add the `eti` and `hdi` types, not a second
action. #213 has done its part, and the pulls there are now **signed** (bars point left
for a negative best fit, on an axis symmetric about zero).

## Where #216 stands (rebased onto #213)

- `plot_marginal_pulls` (`smefit/figures.py`) is still a separate action, with one figure
  per entry of `interval_types`. It already draws through #213's shared `_pull_figure`.
- `Fit.marginal_pulls(interval_type, params)` (`smefit/fit_result.py`) returns
  `{name: (pull, is_lower_bound) | None}`, the same structure as `Fit.pulls`, but the pull
  is **unsigned**. It is computed by `credible_pull` (`smefit/credible_intervals.py`).
- So the marginal-pull figure is currently misleading: on the signed axis its left half is
  empty, and a coefficient whose posterior sits below zero is drawn to the right (a
  posterior centred at -0.6 shows +1.50).

## Decide first: the default pull type

`_DEFAULT_PULL_TYPES` in `smefit/fit_result.py` is what a report plots when the runcard
sets no `pull_types`.

- **Keep `likelihood_ratio`.** Reports on one-at-a-time fits keep working with no key. A
  joint fit needs `pull_types: [eti]` (otherwise: "Likelihood-ratio pulls require
  one-parameter fits").
- **Switch to `eti`, as Luca suggested.** Any fit with posterior samples works with no key,
  joint fits included. A one-at-a-time fit saved without samples needs
  `pull_types: [likelihood_ratio]`.

## Steps

1. **Sign the marginal pulls** in `credible_pull`. Multiply the pull found by
   `_bisect_pull` by the sign of the posterior median, i.e. by the side of zero that holds
   more than half of the posterior. Leave `is_lower_bound` meaning "at least this far from
   zero". For a prior that stops at zero the sign follows from the support, and a pull of
   0 stays 0. Note the corner case in the docstring: for two modes either side of zero the
   HDI pull can be large while the sign only says which side holds more of the posterior.
2. **Register the types** in `_PULL_TYPES` (`smefit/fit_result.py`), next to
   `likelihood_ratio`:
   `"eti": PullType("ETI", <calls fit.marginal_pulls("eti", params)>)`, and the same for
   `"hdi"`. Consider making `marginal_pulls` private (`_marginal_pulls`), like
   `_likelihood_ratio_pulls`, so that `Fit.pulls` is the only entry point.
3. **Remove `plot_marginal_pulls`** from `smefit/figures.py`. Add `eti`/`hdi` bullets to
   the `plot_coefficient_pulls` docstring: posterior samples needed, nothing rebuilt, any fit
   including global fits and Bayesian updates, no ETI pull when the prior stops at zero
   (n/a row), and a value marked `>`/`<` when it is beyond what the samples resolve. Update
   the docstrings of `parse_pull_types` (`smefit/config.py`) and `_pull_figure`, which says
   its input is "the return value of `Fit.pulls`".
4. **Apply the default** chosen above: `_DEFAULT_PULL_TYPES`, plus the docstrings that name
   it (`parse_pull_types`, `plot_coefficient_pulls`).
5. **Template.** In `template_runcards/report_post_fit.yaml`, the comment near the top
   (lines ~33-44) and the "### Pulls" section of `template_text` (around
   `{@plot_marginal_pulls@}`): use `{@plot_coefficient_pulls@}`, say the pulls are signed,
   and mention `pull_types`. Do not edit the copy under
   `.agents/skills/smefit-runcard/templates/`: the generator writes it.
6. **Tests.**
   - Port the five `test_plot_marginal_pulls_*` tests in `tests/test_figures.py` to
     `plot_coefficient_pulls(..., pull_types=[...])`.
   - Add sign tests: in `tests/test_credible_intervals.py` (posterior below zero gives a
     negative pull, above zero a positive one, for both types) and in
     `tests/test_fit_result.py` (`Fit.pulls("eti", ...)` and `Fit.pulls("hdi", ...)`).
   - Extend the `parse_pull_types` tests in `tests/test_config.py` to accept `eti`/`hdi`.
   - Resolve a report through reportengine with `pull_types: [eti, hdi]` on a saved joint
     fit (as `test_plot_coefficient_pulls_from_saved_fit` does for one-at-a-time fits).
7. **Check.** Run `python scripts/generate_skill_reference.py`, then
   `pre-commit run --all-files`, then `pytest -m "not slow"`. To check the plots by eye,
   reuse `~/template_reports/` (template fits on the real database): run a report on
   `ultranest_fit` with `pull_types: [eti, hdi]`, and one on `individual_ultranest_fits`
   with `pull_types: [likelihood_ratio, eti]`. For a coefficient fitted both ways, the
   likelihood-ratio and ETI bars should point the same way.
8. **Wrap up.** Update the #216 description (one action, `pull_types: [eti, hdi]`, signed
   pulls, the default) and delete this file.
