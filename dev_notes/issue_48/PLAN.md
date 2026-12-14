# Issue #48: negative numbers in the Fisher information

Working notes for branch `fix_negative_fisher_info`, branched from `main` at
e6f5872. This folder is scaffolding for the fix: **delete it before the branch
is merged.**

## Status (2026-12-14)

- Diagnosis done, reproduced on a toy model (`repro_issue48.py`) and
  **confirmed on the real template** (`real_template_check.py`, see
  "Reproduction").
- **Decided:** external likelihoods follow option A (see "External
  likelihoods").
- `main` merged in on 2026-12-14 (merge commit d1c1d3a). It brings PR #189,
  which keeps the per-dataset covariance blocks of `build_datasets_chi2` in
  NumPy; step 1 of the plan has to respect that (see there).
- One point still open: whether to keep a check that the evaluation point is
  a minimum (see "Open points").
- **Out of scope (decided 2026-12-14):** a posterior-averaged Fisher matrix,
  which would let the quadratic terms count beyond the local slope, goes to a
  separate issue and a separate PR: issue #208 (see "Out of scope").
- **On hold (2026-12-14):** which definition to use is being discussed with
  the collaborators: keep the current ½·Hessian, or switch to JᵀC⁻¹J as
  planned here (see "Current vs proposed"). Nothing is implemented until that
  is settled.
- No smefit code changed yet.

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
  parameters of the fit: either through non-linear constraints like `y**2`,
  or through quadratic EFT corrections (`use_quad: True`).

### What `y` is

In the template runcards `y` is a free parameter of the fit that is **not a
Wilson coefficient**: no theory table has predictions for it (checked: no
theory file in the database has a `y` entry). It enters only through two
constrained Wilson coefficients, like a UV coupling with matching-like
relations:

    OtG   = y**2 + 0.5*OpWB**2
    OpBox = 100*y

The relations look made up to exercise the `expr` constraints rather than
taken from a real model; the same block is in most template runcards. smefit
calls everything in the `coefficients:` block a "coefficient", which is why
the code and these notes treat `y` alongside OpWB and OpD.

The Fisher information is always taken with respect to the free parameters
of the fit, whatever they are. In any fit to UV couplings, where the Wilson
coefficients are non-linear functions of the parameters (the direction of
PR #158), the current code would give negative entries routinely. The fix is
not specific to the template.

### Why `y` in particular

Through `OpBox`, the Higgs data pin the fit at y ≈ 0. There ∂OtG/∂y = 2y ≈ 0,
so the top datasets have almost no JᵀC⁻¹J term in `y` and the residual term
dominates:

    F_yy(top dataset) ≈ −2 · rᵀC⁻¹ · ℓ_OtG

This is negative for every top dataset whose data lie above the SM along
`OtG`. `OpWB` picks up the same kind of term (∂²OtG/∂OpWB² = 1, half of
∂²OtG/∂y² = 2), but its large JᵀC⁻¹J term from other datasets hides it in
the total.

This is not a numerical bug. Along `y`, y = 0 is a local *maximum* of each
top dataset's χ²: the top data prefer OtG > 0, and moving y either way
increases OtG. But it is not information, and it breaks the reading of the
report tables as shares:

- `fisher_diagonals_normalised` (`smefit/tables.py`) can show negative entries
  and entries above 1, with no warning.
- `global_information_matrix` gives negative shares. These are logged by
  `_warn_on_negative_shares`, and a total matrix with negative curvature is
  refused by `_check_invertible`. Both treat the symptom, not the cause.

## Reproduction

### Toy model (`repro_issue48.py`)

Builds the template's coefficient block (free: `OpD`, `OpWB`, `y`), an
`OtG`-only "TOP" dataset with data above the SM, and a Higgs-like dataset on
the SM. At y = 0:

| TOP dataset | F_yy | F_OpWB,OpWB |
|---|---|---|
| current code (½·Hessian) | **−7.6** | **−3.8** |
| expected Fisher JᵀC⁻¹J | 0 | 0 |

−7.6 is exactly −2·rᵀC⁻¹·ℓ_OtG. For the Higgs dataset, whose data are on the
SM, the two definitions agree. Unchanged after merging `main`.

### Real template (`real_template_check.py`, 2026-12-14)

    python dev_notes/issue_48/real_template_check.py /path/to/smefit_database

Datasets and external likelihood of `template_runcards/report.yaml`, at the
gradient-descent best fit (OpD = −0.0049, OpWB = 0.00053, y = 0.0051).
Identical before and after merging `main`.

- **37 of 72 sources** have a negative eigenvalue under the current code, with
  60 negative diagonal entries over OpD, OpWB and y.
- **22 are top datasets that see only OtG**: exactly the mechanism above.
  Their y entry is always twice their OpWB entry.
- **The other 15** (Higgs, diboson, LEP, ttZ) show it in OpD and OpWB too,
  where the quadratic EFT terms contribute. So it is not only about `y`, and
  the fix has to be the general JᵀC⁻¹J, not a special case for constrained
  parameters.

| Source | Entry | Current (½·Hessian) | Fisher (JᵀC⁻¹J) |
|---|---|---|---|
| CMS_tt2D_8TeV_dilep_MttYtt | F_yy | −96.6 | +0.017 |
| ATLAS_tt_8TeV_ljets_Mtt | F_yy | −25.8 | +0.0024 |
| CMS_WZ_13TeV_2022_pTZ | F_OpD,OpD | −0.027 | +0.005 |
| LEP_eeWW_198GeV | F_OpWB,OpWB | −0.008 | +0.013 |
| CMS_ggF_aa_13TeV | smallest eigenvalue | −186 | ≈ 0 |

- **The total barely changes.** Summed over sources, the diagonal agrees to
  three digits and the smallest eigenvalue goes from 8.61·10³ to 8.65·10³.
  The fix changes how the information is split among sources (Fisher table,
  global information shares), and hardly changes the total or the PCA
  spectrum built from it.
- **The external `CMS_DYMee_13TeV` has no negative eigenvalue** here.
- The expected matrices have eigenvalues that are zero only up to round-off
  (down to about −1e−16). Tests must compare with a tolerance relative to the
  matrix scale, not with `>= 0`.

## Negative curvature, convergence and quadratic terms (discussion 2026-12-14)

- **Per-dataset negative curvature does not mean the fit fails.** At the
  global best fit, one dataset's χ² can curve downward because that point is
  not that dataset's own minimum. The *total* χ² still curves upward there
  (on the template, total smallest eigenvalue +8.6·10³).
- **When it happens:** only when the predictions are non-linear in the fit
  parameters. With linear EFT predictions and no non-linear `expr`, χ² is
  exactly quadratic, its Hessian is 2JᵀC⁻¹J everywhere, and the two
  definitions coincide.
- **Quadratic EFT terms do not prevent it; they are one of its causes.** One
  observable σ = σ_SM(1 + a·c + b·c²) measured at the SM gives
  χ² ∝ (a·c + b·c²)², with two minima (c = 0 and c = −a/b) and negative
  curvature between them (at c = −a/(2b)). What quadratic terms do guarantee
  is that χ² grows like c⁴ far from the SM (except along directions where the
  quadratic term vanishes): the likelihood is bounded, but not convex.
- **The real convergence risk is in the total χ²**: several minima, or a
  stationary point that is not a minimum. Example for this kind of model: if
  `y` entered only as y², y = 0 would be a stationary point, and gradient
  descent, which starts at the baseline y = 0 with exactly zero gradient in y,
  would never leave it. In the template `OpBox = 100*y` adds a linear term
  that avoids this. Nested sampling copes with several minima; the Hessian fit
  assumes a single Gaussian peak.
- **Consequence for this fix:** today a negative eigenvalue of the *total*
  ½·Hessian makes `_check_invertible` raise in `global_information_matrix`,
  which incidentally flags an evaluation point that is not a minimum (e.g.
  gradient descent stuck). JᵀC⁻¹J is never negative, so switching the total
  to it drops that signal. See "Open points".

### Is an absolute value missing? Is the formula valid only at minima?

- **No absolute value is missing.** The Fisher information is the average over
  possible data of the curvature: I(θ) = E_data[½∇²χ²] = JᵀC⁻¹J. The residual
  term averages to zero, because data generated at θ have residuals of zero
  mean. Positivity comes from the form JᵀC⁻¹J. An absolute value would also
  give wrong numbers: |½·H_yy| = 7.6 for the toy top dataset at y = 0, whose
  true information on y is 0 (it sees only y², so it cannot tell y from −y).
- **Not "only at minima" either.** ½∇²χ² equals JᵀC⁻¹J when the residual term
  vanishes: linear predictions, or data exactly equal to the predictions at
  the point. Equivalently, **JᵀC⁻¹J at θ is the curvature of the χ² computed
  with Asimov data generated at θ**, for which θ is every dataset's own
  minimum. This is a good one-line explanation for the `fisher.py` docstring.
- At the best fit, the *total* ½∇²χ² is positive (a minimum) and close to the
  Fisher information if the fit is good (template: 8.61·10³ vs 8.65·10³);
  this is why `hessian_fit` keeps it. A single dataset is generally not at its
  own minimum there, so its matrix is not.

### Doesn't JᵀC⁻¹J bring us back to linear fits?

- It is local: the quadratic terms enter through the slope at the evaluation
  point, J(θ) = L + 2Qθ (and the chain rule through `expr`, e.g.
  ∂OtG/∂y = 2y). **At the SM point it is exactly the linear fit's Fisher.**
- At the template's best fit it is not: the quadratic terms change the total
  diagonal by 0.05 % (OpD), 0.6 % (OpWB) and 6 % (y). The 6 % comes from
  OpBox = 100·y ≈ 0.5 at the best fit; the largest per-dataset changes are in
  the Higgs signal strengths (ATLAS/CMS SSinc).
- The current matrix does not do better: at the SM point the quadratic terms
  reach it only through the residual term −2·rᵀC⁻¹Q, which vanishes for SM
  Asimov data. So its "quadratic information" is quadratic term × data
  fluctuation, the sign-indefinite term of this issue.
- No matrix taken at a single point can describe the quartic χ² at finite
  distance. Counting the quadratic terms beyond the local slope needs more
  than one point: see "Out of scope".

### UV parameters that enter only through matching relations

- **How J is computed.** With free UV couplings g and Wilson coefficients
  c(g) given by `expr` relations, J follows from the chain rule:
  J = (∂T/∂c)·(∂c/∂g), so I_g = (∂c/∂g)ᵀ · I_c · (∂c/∂g), with I_c the
  Fisher information on the Wilson coefficients. Nothing extra is needed: the
  relations are evaluated with JAX functions, so
  `jax.jacfwd(eft_model.forward_map)` differentiates through them.
- **Checked on the template.** For CMS_tt2D_8TeV_dilep_MttYtt, which sees
  only OtG = y² + 0.5·OpWB², both entries give the same I_OtG ≈ 165:
  F_yy = 0.0174 = (2y)²·I_OtG at y = 0.00514, and
  F_OpWB,OpWB = 4.63·10⁻⁵ = (OpWB)²·I_OtG at OpWB = 0.00053.
- **No linear term ⇒ zero at g = 0, and correctly so.** For tree-level
  matching c ∝ g²/M², ∂c/∂g = 2g/M² vanishes at g = 0, so
  I_g = 4g²·I_c/M⁴ = 0 there for every dataset. The predictions do not change
  to first order in g; with data at the SM, χ² − χ²_min grows like g⁴, so there
  is no Gaussian information on g at that point.
- **The current definition does not rescue this.** At g = 0 it gives
  ½ ∂²χ²/∂g² = −2·rᵀC⁻¹L/M², the residual term alone: pure data fluctuation,
  either sign, zero for SM Asimov data. Shares built from it are ratios of
  fluctuations.
- **In the report**, such a parameter triggers the 0/0 message in the Fisher
  table and the flat-direction error in the global information table (plan
  step 3), which is the honest outcome.
- **What gives meaningful numbers for such models:**
  - the information on the Wilson coefficients, or on g², where the
    dependence is linear, translated to g with the chain rule ("how much does
    this dataset constrain g²?" is the well-posed question);
  - evaluating at the best fit when it lies away from g = 0
    (I_g = 4ĝ²·I_c/M⁴), keeping in mind that such posteriors are often
    symmetric in ±g or pile up at g = 0;
  - the posterior-averaged Fisher of issue #208, which gives
    E[4g²]·I_c/M⁴: non-zero, and growing with how far the posterior extends.

### What the SMEFiT papers define (literature check, 2026-12-14)

- **No meaning is given to negative values:** neither paper below contains
  the word "negative".
- **Ethier et al. 2021** (arXiv:2105.00006, Sect. 3):
  - Eq. (3.4): Iᵢⱼ(c) = −E[∂² ln f(σ_exp|c)/∂cᵢ∂cⱼ], with the Cramér–Rao
    bound C ≥ I⁻¹ in Eq. (3.5), citing information geometry (Brehmer, Kling,
    Plehn, Tait, arXiv:1712.02350).
  - Eq. (3.10) writes the second derivative out with quadratic EFT terms:
    (σₘ,ᵢ + Σ cₗσₘ,ᵢₗ)(σₘ,ⱼ + …)/δ² + σₘ,ᵢⱼ(σₘ^th − σₘ^exp)/δ², i.e.
    JᵀC⁻¹J plus the residual term. **This is exactly what smefit computes
    now** (at the best fit, with the full covariance).
  - The expectation "can be evaluated by averaging over the N_rep replicas (or
    N_spl samples) that provide a sampling of the probability density in the
    space of coefficients".
  - Fig. 3.1, quadratic panel: "evaluated using the best-fit values of the
    corresponding global baseline fit".
- **SMEFiT toolbox paper** (arXiv:2302.06660, Eq. 10): same definition, with E
  described as "the expectation value over the Wilson coefficients", evaluated
  "in terms of the full covariance matrix".
- **The two equations use different expectations.** In Eq. (3.4) and the
  Cramér–Rao bound the expectation is over the *data* at fixed c, as in the
  cited information-geometry work: then E[σ^exp] = σ^th(c), the residual term
  averages to zero and Eq. (3.10) reduces to JᵀC⁻¹J. The bound (3.5) only
  holds for that definition; a matrix with negative entries cannot bound a
  covariance. Eq. (3.10) keeps the residual term because the expectation is
  reinterpreted as an average over coefficient samples with the data held
  fixed, then evaluated at a single point.
- **So the papers' starting point (Eq. 3.4 with the bound) supports JᵀC⁻¹J**;
  only the explicit formula (3.10) keeps the extra term.
- **Statistics literature:** the current quantity is the *observed
  information*. Efron & Hinkley (1978, Biometrika 65:457) argued for preferring
  it to the expected information, but for the full likelihood at its maximum,
  where it is positive. No source found that gives a meaning to negative values
  of one dataset's share of the curvature; the natural reading is that the
  dataset's χ² curves downward at the point (tension, shape), not information.
- **Issue #208 combines the two ingredients:** first the expectation over data
  (JᵀC⁻¹J at each point), then the average over posterior samples that the
  2021 paper describes. Posted as a comment on #208:
  https://github.com/LucaMantani/new_smefit/issues/208#issuecomment-7694810044

## Current vs proposed

| | Current: ½·Hessian of each source's χ² | Proposed: JᵀC⁻¹J for data, ½·Hessian for externals |
|---|---|---|
| Name in statistics | observed information | Fisher (expected) information |
| Data-based source | JᵀC⁻¹J − Σₐ (C⁻¹r)ₐ ∂²Tₐ | JᵀC⁻¹J |
| Depends on the measured values | yes, through the residuals r | no: only on the slopes of the predictions and the covariance |
| Can be negative | yes, when predictions are non-linear and r ≠ 0 | no |
| Meaning | curvature of the source's actual χ² at the point | curvature the source's χ² would have for Asimov data at the point |
| Linear predictions, no non-linear `expr` | identical | identical |
| At the SM point (`sm_solution: true`) | linear Fisher + quadratic term × data fluctuation | linear Fisher |
| At the best fit | quadratic terms through J and through the residual term | quadratic terms through J only |
| External likelihoods | ½·Hessian | ½·Hessian, plus a warning when it has a negative eigenvalue |
| Total matrix on the template | smallest eigenvalue 8.61·10³ | 8.65·10³ |
| `hessian_fit` | total Hessian | unchanged |
| Compilation | one Hessian per source | one Jacobian, compiled once |

What the template report shows (groups as in `report.yaml`; entries that
change):

| Table | Parameter, group | Current | Proposed |
|---|---|---|---|
| Fisher | y, LHC-Higgs | 1.002 | 1.000 |
| Fisher | y, LHC-top | −0.001 | 0.000 |
| Fisher | OpWB, LEP / LHC-Higgs | 0.624 / 0.375 | 0.623 / 0.376 |
| Global information | y, LHC-top | −0.002 | 0.000 |
| Global information | y, LEP / LHC-Higgs | 0.050 / 0.952 | 0.049 / 0.951 |
| Global information | OpWB, LHC-top | −0.001 | 0.000 |
| Global information | OpD, LEP / LHC-Higgs | 0.568 / 0.431 | 0.569 / 0.430 |

These are the "small negative numbers" of the issue. They are small on the
template because the Higgs data dominate `y`. The per-dataset matrices differ
much more (−96.6 vs +0.017 for CMS_tt2D_8TeV_dilep_MttYtt), but each is small
next to the total (7.3·10⁴ on y). Where nothing pins the non-linear parameter
through a linear dependence, the effect is large: in the toy the top dataset's
−7.6 outweighs the Higgs dataset's +5.

## Plan

1. **Each chi2 computes its own Fisher information.** Add
   `Chi2.fisher_information(point)` (`smefit/chi2.py`), in the spirit of
   `Chi2.whitened`:
   - Data-based chi2s, built by `build_chi2` and `build_datasets_chi2`, return
     JᵀC⁻¹J, with J = ∂T/∂θ restricted to the dataset's rows.
   - The total chi2 assembled in `smefitConfig._build_chi2_impl`
     (`smefit/config.py`) returns its data part plus the matrices of its
     external parts.
   - Any other chi2 (black box, externals) falls back to ½·Hessian.
   - Simplest wiring: an optional `fisher_fn` argument to `Chi2`, with `None`
     meaning ½·Hessian.
   - **Constraint from PR #189:** do not build one `jax.jacfwd` per dataset,
     and do not slice J per dataset in `jnp`. Each new `jax.jacfwd`/`jax.jit`
     wrapper compiles separately, and so does every eager `jnp` op on a block
     of a new shape: that would bring back the per-dataset compilation PR #189
     removed. Instead, create **one** jitted Jacobian of
     `eft_model.forward_map` in `build_datasets_chi2`, shared by all the
     per-dataset `fisher_fn`s (it compiles once), convert its output to NumPy,
     and do the row slicing and JᵀC⁻¹J in NumPy with the inverse blocks that
     `build_datasets_chi2` already computes. Evaluating the full Jacobian once
     per dataset is cheap next to a compilation; caching the last point is an
     option.
   - This is also lighter than today, where every source compiles its own
     `jax.hessian`.
2. **`smefit/fisher.py` uses it.** `fisher_information_matrices` and
   `total_fisher_information_matrix` switch together: the PCA-basis identity in
   `_fisher_in_pca_basis` (rotated per-source matrices sum to
   `diag(pca.eigenvalues)`) holds only if both use the same definition. Update
   the docstrings in `fisher.py` and `pca.py`, which define F = ½·∇²χ².
   The docstring of `global_information_matrix` has a paragraph presenting
   negative shares as expected with quadratic corrections: rewrite it (negative
   shares can then only come from externals).
   - `hessian_fit` (`smefit/hessian_fit.py`) is **not** changed: its Gaussian
     approximation around the best fit needs the true Hessian there.
3. **Downstream effects:**
   - Shares from data-based sources become non-negative, so
     `_warn_on_negative_shares` only matters for externals.
   - `fisher_diagonals_normalised` divides 0 by 0 when no source constrains a
     coefficient at the evaluation point. It should log which coefficient
     instead of quietly writing NaN.
   - A parameter that enters *only* non-linearly (e.g. `y` only through `OtG`,
     at y = 0) now makes `_check_invertible` raise its flat-direction error.
     That is correct: no source carries information on it at that point. Say
     so in the docstring. (Not the case in the template, where `OpBox = 100*y`
     gives `y` a linear dependence.)
   - The negative-curvature branch of `_check_invertible` can no longer
     trigger for data-only fits; see "Open points" for what replaces it.
4. **Tests** (`tests/test_fisher.py`):
   - A test for this issue: an `OtG = y**2 + ...` constraint with data above
     the SM must give per-dataset matrices with no negative eigenvalues (beyond
     round-off), and F_yy = 0 at y = 0 (the current code gives −7.6).
   - Quadratic EFT terms evaluated away from the data: the matrix equals
     JᵀC⁻¹J.
   - The existing tests on linear models should pass unchanged, since both
     definitions agree there.
   - `test_fisher_uses_best_fit_point` uses a black-box `Chi2`, so it now
     checks the fallback (13 at c = 1). Add a data-based version, where the
     expected value is 9.
   - Total Fisher with externals = data part + external fallback.
   - Option A: an external whose ½·Hessian has a negative eigenvalue logs a
     warning naming it.
   - A test that building the per-dataset Fisher matrices does not compile once
     per dataset (same approach as `tests/test_loading_compilations.py`).
   - Fix the "F = 0.5·H" comments in `tests/test_pca.py` and
     `tests/test_fitcontext.py`.
   - Comparisons with zero use a tolerance relative to the matrix scale.
5. **Docs and checks:**
   - Update the Fisher wording in the `smefit-analysis` and `smefit-dev`
     skills.
   - Run `python scripts/generate_skill_reference.py` to check nothing is
     stale (no new runcard key is planned).
   - Run `pytest -m "not slow"` and `pre-commit run --all-files`.
   - Re-run `real_template_check.py` and the template report, and confirm the
     Fisher table has no negative entries from data-based sources.

## External likelihoods: option A (decided 2026-12-14)

Externals expose only `compute_chi2(coeffs)` and `num_data`
(`smefit/external_chi2.py`), so smefit cannot form JᵀC⁻¹J for them. The
template's `CMS_DYMee_13TeV` is not even Gaussian: it is a Poisson likelihood.

- **Option A (chosen):** keep ½·Hessian for externals, and log a warning
  naming the source whenever its matrix has a negative eigenvalue. On the
  template that warning stays silent: the external is not affected.
- **Option B (possible follow-up, separate PR):** an optional
  `fisher_information(coeffs)` method in the external-module interface, used
  when present (e.g. Σ ∂t ∂t / t for the Poisson Drell–Yan modules). It
  changes the interface external authors write against, so it would need
  documenting in the `smefit-dev` skill.

Even linear externals, such as the optimal-observable modules, can pick up
negative curvature through non-linear constraints like `y**2`, since they are
differentiated with respect to the free parameters. Under option A they get
the warning.

## Out of scope: posterior-averaged Fisher (separate issue and PR)

Decided 2026-12-14: not on this branch. Opened as issue #208
(https://github.com/LucaMantani/new_smefit/issues/208). To let the quadratic terms count
beyond the local slope, average the Fisher matrix over the posterior samples
of a quadratic fit:

    F̄ = E_posterior[ J(θ)ᵀ C⁻¹ J(θ) ]

- With J = L + 2Qθ it contains 4·E[(Qθ)ᵀC⁻¹(Qθ)], so the quadratic terms
  count according to how far the posterior extends, even when it is centred
  on the SM.
- Never negative; adds up over datasets, so the shares and the PCA identity
  still work; reduces to the point Fisher for a narrow posterior or a linear
  model.
- Same idea as the prior-averaged Fisher information in the Bayesian
  Cramér–Rao bound (Van Trees inequality).
- Needs posterior samples, so it works only under `fitcontext` (on a fit that
  has run), not with gradient descent alone.
- Strongest motivation: UV models with no linear term (c ∝ g²), where the
  point Fisher on g is exactly zero at the SM and the average, E[4g²]·I_c/M⁴,
  is not (see "UV parameters that enter only through matching relations").
  Not yet posted on #208.
- Ties to SMEFiT's published definition (Eq. 3.10 of arXiv:2105.00006 averages
  over coefficient samples): posted as a comment on #208 on 2026-12-14.
- It builds on `Chi2.fisher_information(point)` from this branch: the average
  is that function evaluated on the samples.

## Open points

0. **Which definition to use** (on hold, 2026-12-14): to be decided with the
   collaborators. Keeping ½·Hessian means issue #48 is closed by documenting
   and warning about negative entries rather than removing them; switching to
   JᵀC⁻¹J is the plan above. Note that JᵀC⁻¹J equals the linear fit's Fisher
   only at the SM point: at the template's best fit the quadratic terms change
   its total diagonal by up to 6 % (y). In the terms of the SMEFiT papers:
   keeping ½·Hessian means keeping Eq. (3.10) of arXiv:2105.00006 as written;
   switching means Eq. (3.4) with the expectation over data, consistent with
   the Cramér–Rao bound (3.5) (see "What the SMEFiT papers define").
1. **Check that the evaluation point is a minimum** (proposed 2026-12-14, not
   decided). Since the total switches to JᵀC⁻¹J, keep computing the smallest
   eigenvalue of the total ½·Hessian at the evaluation point and warn when it
   is negative ("this point is not a minimum of the χ²; gradient descent may
   not have converged"). To decide:
   - whether to do it at all, and where (`total_fisher_information_matrix`,
     or next to the gradient-descent result);
   - what to do under `gradient_descent_settings: {sm_solution: true}`, where
     the point is the baseline and not a minimum by design: skip the check,
     or reword the message.
