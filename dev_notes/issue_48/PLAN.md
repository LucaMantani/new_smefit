# Issue #48: negative numbers in the Fisher information

Working notes for branch `fix_negative_fisher_info`, branched from `main` at
e6f5872. This folder is scaffolding for the fix: **delete it before the branch
is merged.**

## Status (2026-12-11)

- Diagnosis done and reproduced on a toy model (`repro_issue48.py` here).
- Plan below, with one decision still open: how external chi2 modules are
  handled (see "Open decision").
- No code changed yet.

## The issue

> When doing the numerical calculation of the fisher info with gradient
> descent, eg with the template runcard, some small negative numbers appear.
> They seem to be related to the parameter y entering quadratically in OtG,
> but we don't understand why.

## Diagnosis

`fisher_information_matrices` and `total_fisher_information_matrix`
(`smefit/fisher.py`) compute F = ½·∇²χ², the *observed* information. For a
Gaussian χ² = rᵀC⁻¹r with residuals r = d − T(θ):

    ½ ∇²χ² = JᵀC⁻¹J  −  Σₐ (C⁻¹r)ₐ · ∂²Tₐ/∂θ∂θ

- **JᵀC⁻¹J** (J = ∂T/∂θ) is the Fisher (expected) information. It is positive
  semi-definite for every dataset at every point.
- **The second term** is proportional to the residuals and has no fixed sign.
  It is non-zero whenever the predictions are non-linear in the free
  coefficients: either through non-linear constraints like `y**2`, or through
  quadratic EFT corrections (`use_quad: True`).

### Why `y` in particular

`template_runcards/report.yaml` sets `OtG = y**2 + 0.5*OpWB**2` and
`OpBox = 100*y`. Through `OpBox`, the Higgs data pin the fit at y ≈ 0. There
∂OtG/∂y = 2y ≈ 0, so the top datasets have no JᵀC⁻¹J term in `y` and only the
residual term is left:

    F_yy(top dataset) = −2 · rᵀC⁻¹ · ℓ_OtG

This is negative for every top dataset whose data lie above the SM along `OtG`.
`OpWB` picks up the same kind of term (∂²OtG/∂OpWB² = 1), but its large JᵀC⁻¹J
term from other datasets hides it.

This is not a numerical bug. That dataset's χ² really does curve downward in
`y` at that point, because moving |y| up moves `OtG` towards its data. But it
is not information, and it breaks the reading of the report tables as shares:

- `fisher_diagonals_normalised` (`smefit/tables.py`) can show negative entries
  and entries above 1, with no warning.
- `global_information_matrix` gives negative shares. Since the issue was opened
  these are logged by `_warn_on_negative_shares`, and a total matrix with
  negative curvature is refused by `_check_invertible`. Both treat the symptom,
  not the cause.

### Reproduction

`repro_issue48.py` builds the template's coefficient block (free: `OpD`,
`OpWB`, `y`), an `OtG`-only "TOP" dataset with data above the SM, and a
Higgs-like dataset on the SM. At y = 0:

| TOP dataset | F_yy | F_OpWB,OpWB |
|---|---|---|
| current code (½·Hessian) | **−7.6** | **−3.8** |
| expected Fisher JᵀC⁻¹J | 0 | 0 |

−7.6 is exactly −2·rᵀC⁻¹·ℓ_OtG. For the Higgs dataset, whose data are on the
SM, the two definitions agree.

The full template could not be run here, because this machine has no
`smefit_database`. Re-run `template_runcards/report.yaml` somewhere that has
one, to confirm the real numbers.

## Plan

1. **Each chi2 computes its own Fisher information.** Add
   `Chi2.fisher_information(point)` (`smefit/chi2.py`), in the spirit of
   `Chi2.whitened`:
   - Data-based chi2s, built by `build_chi2` and `build_datasets_chi2`, return
     JᵀC⁻¹J, with J = `jax.jacfwd(eft_model.forward_map)` restricted to the
     dataset's rows. J is (ndata, n_free), so this is also lighter on memory
     than the current Hessian.
   - The total chi2 assembled in `smefitConfig._build_chi2_impl`
     (`smefit/config.py`) returns its data part plus the Fisher matrices of
     its external parts.
   - Any other chi2 (black box) falls back to ½·Hessian.
   - Simplest wiring: an optional `fisher_fn` argument to `Chi2`, with `None`
     meaning ½·Hessian.
2. **`smefit/fisher.py` uses it.** `fisher_information_matrices` and
   `total_fisher_information_matrix` switch together: the PCA-basis identity in
   `_fisher_in_pca_basis` (rotated per-source matrices sum to
   `diag(pca.eigenvalues)`) holds only if both use the same definition. Update
   the docstrings in `fisher.py` and `pca.py`, which define F = ½·∇²χ².
   - `hessian_fit` (`smefit/hessian_fit.py`) is **not** changed: its Gaussian
     approximation around the best fit needs the true Hessian there.
3. **Downstream effects:**
   - Shares from data-based sources become non-negative, so
     `_warn_on_negative_shares` only matters for externals.
   - `fisher_diagonals_normalised` divides 0 by 0 when no source constrains a
     coefficient at the evaluation point. It should log which coefficient
     instead of quietly writing NaN.
   - A coefficient that enters *only* non-linearly (e.g. `y` only through
     `OtG`, at y = 0) now makes `_check_invertible` raise its flat-direction
     error. That is correct: no source carries information on it at that
     point. Say so in the docstring.
4. **Tests** (`tests/test_fisher.py`):
   - A regression test for this issue: an `OtG = y**2 + ...` constraint with
     data above the SM must give per-dataset matrices with no negative
     eigenvalues, and F_yy = 0 at y = 0 (the current code gives −7.6).
   - Quadratic EFT terms evaluated away from the data: the matrix equals
     JᵀC⁻¹J.
   - The existing tests on linear models should pass unchanged, since both
     definitions agree there.
   - `test_fisher_uses_best_fit_point` uses a black-box `Chi2`, so it now
     checks the fallback (13 at c = 1). Add a data-based version, where the
     expected value is 9.
   - Total Fisher with externals = data part + external fallback.
   - Fix the "F = 0.5·H" comments in `tests/test_pca.py` and
     `tests/test_fitcontext.py`.
5. **Docs and checks:**
   - Update the Fisher wording in the `smefit-analysis` and `smefit-dev`
     skills.
   - Run `python scripts/generate_skill_reference.py` to check nothing is
     stale (no new runcard key is planned).
   - Run `pytest -m "not slow"` and `pre-commit run --all-files`.
   - Re-run the template report with the database and confirm the Fisher table
     has no negative entries.

## Open decision: external chi2 modules

Externals expose only `compute_chi2(coeffs)` and `num_data`
(`smefit/external_chi2.py`), so smefit cannot form JᵀC⁻¹J for them. The
template's `CMS_DYMee_13TeV` is not even Gaussian: it is a Poisson likelihood.

- **Option A (recommended for this branch):** keep ½·Hessian for externals,
  and log a warning naming the source whenever its matrix has a negative
  eigenvalue.
- **Option B:** also add an optional `fisher_information(coeffs)` method to
  the external-module interface, used when present. The Drell–Yan modules
  would implement it as Σ ∂t∂t/t (Poisson). This changes a user-facing
  interface (document it in the `smefit-dev` skill), so it is better as a
  follow-up.

Note that even linear externals, such as the optimal-observable modules, can
pick up negative curvature through non-linear constraints like `y**2`, since
they are differentiated with respect to the free coefficients. Under option A
they get the warning. Under option B they would need the method too.
