# Issue #48: negative numbers in the Fisher information

Working notes for branch `fix_negative_fisher_info`, branched from `main` at
e6f5872. This folder is scaffolding for the fix: **delete it before the branch
is merged.**

## Status (2026-12-17)

**Decided with the collaborators: keep the ½·Hessian definition**, for its
flexibility and generality (it needs nothing but a χ², so it serves external
likelihoods too). Instead of switching definition, this branch

1. **documents when and why negative entries appear.** The derivation is in the
   module docstring of `smefit/fisher.py`, and the other places point to it:
   the docstrings of `fisher_information_matrices`,
   `total_fisher_information_matrix`, `global_information_matrix`, the two
   tables and the two heatmaps; "Negative shares" in the `smefit-analysis`
   skill (plus `troubleshooting.md`); a bullet in the `smefit-runcard` skill's
   `coefficients.md`; and the text of the report in `report_post_fit.yaml`.
2. **changes the template runcards so their reports show none:**
   - `OtG = y + 0.5*OpWB` instead of `y**2 + 0.5*OpWB**2`, in every template
     that has the block (`report_pre_fit`, `ultranest_fit`, `blackjax_fit`,
     `hessian_fit`, `rge`);
   - `O8qt` removed from `ultranest_fit.yaml`. The Higgs signal strengths see it
     through ttH, mostly through its square, so the Higgs group took about −5%
     of its row (and Top +105%) whatever the `y` relation, with or without RGE;
   - `report_post_fit.yaml`'s `params_to_plot` example names `Oeu` instead.

Checked with `check_template_shares.py` (gradient-descent best fit; the
`square` variant reproduces the issue) and with real runs on database
`b96febea`:

| Setup | Before | After |
|---|---|---|
| `report_pre_fit.yaml` | LHC-top and LHC-4H negative for OpD, OpWB, y; y ← LHC-Higgs 1.0016 | all shares in [0, 1], grouped matrices have no negative eigenvalue |
| `ultranest_fit.yaml` (GD point) | O8qt ← Higgs −0.056, Top 1.052; Top slightly negative on OpD, OpWB, y | all in [0, 1], also in the PCA basis |
| `blackjax_fit.yaml`, `hessian_fit.yaml` | one −0.0000 global share (Drell–Yan on OpWB, BlackJAX setup) | all in [0, 1], also in the PCA basis |
| real `smefit` runs: `report_pre_fit.yaml`; `analytical_fit.yaml` + `ultranest_fit.yaml`, then `report_post_fit.yaml` | — | every Fisher, global information and PCA-basis Fisher table in [0, 1]; no negative-share warning |

Single datasets still have negative entries with the linear relation (19 of
72 sources in `report_pre_fit.yaml`, from the quadratic EFT terms), but the
group sums the reports show are positive.

Alternatives tried and not adopted:

- **`OtG = y**2 + 0.5*OpWB`** (2026-12-17): the `y` row keeps its negatives
  (`report_pre_fit.yaml`: y ← LHC-top −0.0015 Fisher, −0.0017 global; the
  same as with the original relation). The slope 2y still vanishes where
  `OpBox = 100*y` holds `y`; only the OpWB entries go.
- **Keep `y**2 + 0.5*OpWB**2`, change the datasets instead** (2026-12-18):
  - `report_pre_fit.yaml`: dropping the 24 datasets with a negative `y` entry
    (16 of 38 LHC-top, 7 of 8 LHC-4H, `ATLAS_WhelF_8TeV`) gives clean tables.
    But they are exactly the datasets whose data pull OtG up. LHC-top's `y`
    entry becomes +45.7, of which 0.014 is first-order sensitivity
    (JᵀC⁻¹J): the share is positive only because of which data were kept.
  - `ultranest_fit.yaml` with `O8qt`: needs the Higgs signal strengths
    replaced by WH, ZH, ggF→ZZ and ggF→γγ (no ttH), `CMS_tt_13TeV_Mtt` replaced
    by `CMS_tt_13TeV_ljets_2016_Mtt`, and no `rge` block (the running feeds
    `O8qt` into the Higgs data). Clean at the gradient-descent point, but the
    real UltraNest run then gives OpD ← Drell–Yan −0.0004 in the global table
    at the fit's best sample.
  - In both, the signs depend on the measured central values and on the
    evaluation point, so a database update or `sm_solution: true` can bring
    them back. The linear relation removes the `y**2` cause for any data and
    point.

Everything below this section is the analysis that led to the decision. The
JᵀC⁻¹J switch it plans ("Current vs proposed", "Plan", "External
likelihoods", "Open points") was **not adopted**; the posterior-averaged
Fisher remains issue #208.

## The issue

> When doing the numerical calculation of the fisher info with gradient
> descent, eg with the template runcard, some small negative numbers appear.
> They seem to be related to the parameter y entering quadratically in OtG,
> but we don't understand why.

## Diagnosis

`fisher_information_matrices` and `total_fisher_information_matrix`
(`smefit/fisher.py`) compute F = ½·∇²χ², the *observed* information. For a
Gaussian χ² = rᵀC⁻¹r with fixed, positive-definite covariance C and residuals
r = d − T(θ), the decomposition is

    ½ ∇²χ² = JᵀC⁻¹J  −  Σₐ (C⁻¹r)ₐ · ∂²Tₐ/∂θ∂θ

- **JᵀC⁻¹J** (J = ∂T/∂θ) is the Fisher (expected) information. It is positive
  semi-definite for every dataset at every point.
- **The second term** is proportional to the residuals and has no fixed sign.
  Non-linear constraints like `y**2` and quadratic EFT corrections
  (`use_quad: True`) can both make it nonzero.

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
of the fit, whatever they are. In fits to UV couplings, non-linear matching
relations (as in PR #158) can therefore give negative observed diagonals or
eigenvalues even when the EFT predictions are linear in the Wilson coefficients.

### Why `y` in particular

Through `OpBox`, the Higgs data pin the fit at y ≈ 0. There ∂OtG/∂y = 2y ≈ 0,
so the top datasets have almost no JᵀC⁻¹J term in `y` and the residual term
dominates:

    F_yy(top dataset) ≈ −2 · rᵀC⁻¹ · ℓ_OtG

This is negative for every top dataset whose data lie above the SM along
`OtG`. `OpWB` picks up the same kind of term (∂²OtG/∂OpWB² = 1, half of
∂²OtG/∂y² = 2), but its large JᵀC⁻¹J term from other datasets hides it in
the total.

For an OtG-only dataset that favours increasing OtG at y = 0, moving y
either way increases OtG and initially lowers χ². The negative observed
curvature describes a local maximum along y. Both report tables use that
curvature.

- `fisher_diagonals_normalised` (`smefit/tables.py`) can show negative entries
  and entries above 1, with no warning.
- `global_information_matrix` gives negative shares. These are logged by
  `_warn_on_negative_shares`. `_check_invertible` rejects a sum of source
  matrices with a flat or negative eigenvalue.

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
  Their observed y diagonal is approximately twice their OpWB diagonal at
  this point, where the residual term dominates.
- **The other 15** (Higgs, diboson, LEP, ttZ) show it in OpD and OpWB too,
  where the quadratic EFT terms contribute. This motivates differentiating
  the complete prediction in the proposed calculation.

| Source | Entry | Current (½·Hessian) | Fisher (JᵀC⁻¹J) |
|---|---|---|---|
| CMS_tt2D_8TeV_dilep_MttYtt | F_yy | −96.6 | +0.017 |
| ATLAS_tt_8TeV_ljets_Mtt | F_yy | −25.8 | +0.0024 |
| CMS_WZ_13TeV_2022_pTZ | F_OpD,OpD | −0.027 | +0.005 |
| LEP_eeWW_198GeV | F_OpWB,OpWB | −0.008 | +0.013 |
| CMS_ggF_aa_13TeV | smallest eigenvalue | −186 | ≈ 0 |

The source sum in `real_template_check.py` uses each dataset's own covariance
block. PCA uses the full covariance, including systematics shared across
datasets. A separate check on SMEFiT `570492a` with `smefit_database`
`b96febea` found 756 nonzero off-block entries (counting both triangles).
At the same best fit, the two smallest-eigenvalue comparisons are

| Matrix | Current ½·Hessian | Proposed, including the observed external |
|---|---:|---:|
| Sum of source matrices, used for global information shares | 8,607.72 | 8,648.85 |
| Full likelihood, used for PCA | 8,607.74 | 8,648.85 |

For the second row, the current calculation differentiates the complete χ².
The proposed calculation uses all prediction rows in JᵀC⁻¹J with the full C,
then adds the external half-Hessian. The smallest PCA eigenvalue changes by
0.48% on this template.

- **The external `CMS_DYMee_13TeV` has no negative eigenvalue** here. Its
  smaller positive eigenvalue is 0.00481 using the observed half-Hessian
  and 0.00145 using the Poisson expected information computed from its bin
  means. A sign check alone cannot distinguish the two prescriptions.
- The expected matrices have eigenvalues that are zero only up to round-off
  (down to about −1e−16). Tests must compare with a tolerance relative to the
  matrix scale, not with `>= 0`.

## Negative curvature, convergence and quadratic terms (discussion 2026-12-14)

- **Per-dataset negative curvature does not mean the fit fails.** At the
  global best fit, one dataset's χ² can curve downward because that point is
  not that dataset's own minimum. The *total* χ² still curves upward there
  (on the template, total smallest eigenvalue +8.6·10³).
- **For Gaussian data with fixed covariance,** the residual-curvature term
  requires non-linear predictions. When the predictions are linear in the
  free parameters, χ² is quadratic and its Hessian is 2JᵀC⁻¹J everywhere.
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
- **Convergence diagnostics:** today PCA checks the observed half-Hessian of
  the full χ². The global information table checks the sum of the source
  matrices, which omits cross-dataset correlations. Under option A even the
  full report matrix can have a negative eigenvalue at a genuine minimum.
  An optimizer diagnostic would need the observed curvature of the fitted
  objective (see "Open points").

### Is an absolute value missing? Is the formula valid only at minima?

- **No absolute value is missing.** The Fisher information is the average over
  possible data of the curvature: I(θ) = E_data[½∇²χ²] = JᵀC⁻¹J. The residual
  term averages to zero, because data generated at θ have residuals of zero
  mean. Positivity comes from the form JᵀC⁻¹J. An absolute value would also
  give the toy top dataset |½·H_yy| = 7.6 at y = 0, where the slope of its
  prediction vanishes.
- **Not "only at minima" either.** ½∇²χ² equals JᵀC⁻¹J when the residual term
  vanishes: linear predictions, or data exactly equal to the predictions at
  the point. Equivalently, **JᵀC⁻¹J at θ is half the Hessian of χ² with
  Asimov data generated at θ**. Each Gaussian dataset has a minimum there.
- At a minimum, the full observed half-Hessian is positive
  semidefinite. `hessian_fit` uses it for the local Gaussian approximation
  to the fitted likelihood. The size of the residual-curvature term determines
  how closely the observed and expected matrices agree.

### Doesn't JᵀC⁻¹J bring us back to linear fits?

- It is local: the quadratic terms enter through the slope at the evaluation
  point, J(θ) = L + 2Qθ for symmetric Q (and the chain rule through `expr`,
  e.g. ∂OtG/∂y = 2y). At zero Wilson coefficients the Gaussian data Fisher
  agrees with the linear EFT calculation at the same point.
- At the template's best fit the quadratic terms change the total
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
- **No linear term ⇒ zero at g = 0.** For tree-level matching c = g²/M²,
  ∂c/∂g = 2g/M² vanishes at g = 0, so the expected information
  I_g = 4g²·I_c/M⁴ vanishes there. For a dataset sensitive to c at first
  order, SM Asimov data give χ² − χ²_min proportional to g⁴ at leading order.
- **The current definition does not rescue this.** At g = 0 it gives
  ½ ∂²χ²/∂g² = −2·rᵀC⁻¹L/M², the residual term alone: pure data fluctuation,
  either sign, zero for SM Asimov data. Shares built from it are ratios of
  fluctuations.
- **In a data-only report**, such a parameter has an undefined row in the
  Fisher table and makes the global information matrix singular. The
  likelihood can still bound g through its quartic dependence (plan step 3).
- **What gives meaningful numbers for such models:**
  - the information on the Wilson coefficients, or on g², where the
    dependence is linear, translated to g with the chain rule ("how much does
    this dataset constrain g²?" is the well-posed question);
  - evaluating at the best fit when it lies away from g = 0
    (I_g = 4ĝ²·I_c/M⁴), keeping in mind that such posteriors are often
    symmetric in ±g or pile up at g = 0;
  - the posterior-averaged Fisher of issue #208, which gives
    4 E[g² I_c(c(g))]/M⁴ for c = g²/M². The average can be positive even
    for a posterior centred on zero.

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
| Statistic reported | observed information | Fisher (expected) information for Gaussian data, observed information for externals |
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

### A negative row total at a joint minimum

The template's three row totals are positive. For a counterexample under
option A, take two independent unit-variance Gaussian residuals, c and
1 + c², and an external likelihood with χ²_ext(c) = (1 − c²)².

    χ²_data(c) = c² + (1 + c²)²
    χ²_ext(c)  = (1 − c²)²
    χ²_fit(c)  = 2 + c² + 2c⁴

The unique minimum is c = 0. The Gaussian residual slopes are 1 and 0, so
the expected data contribution is +1. The observed external half-Hessian is
−2. Dividing by their sum of −1 would assign the data −100% and the external
+200%, even though the full observed half-Hessian is +1. Multiplying the
external χ² by ½ instead gives exact cancellation and division by zero.
Both cases need an explicit outcome in the normalised Fisher table.

## Plan

1. **Each chi2 computes its own Fisher information.** Add
   `Chi2.fisher_information(point)` (`smefit/chi2.py`), in the spirit of
   `Chi2.whitened`:
   - In `build_datasets_chi2`, dataset k uses Jₖᵀ(Cₖₖ)⁻¹Jₖ, with Jₖ
     restricted to its rows and Cₖₖ its marginal covariance block.
   - The data contribution to the total uses JᵀC⁻¹J with the full fit
     covariance, as `build_chi2` does for the data likelihood.
     `smefitConfig._build_chi2_impl` adds each external contribution once
     and supports external-only fits.
   - Any other chi2 (black box, externals) falls back to ½·Hessian.
   - Simplest wiring: an optional `fisher_fn` argument to `Chi2`, with `None`
     meaning ½·Hessian.
   - Preserve the choice in `Chi2.whitened`. For physical parameters
     c = Ww + s, its matrix at w is Wᵀ F(Ww + s) W.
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
   `total_fisher_information_matrix` use the new method at the same point.
   PCA diagonalises the full matrix. With block-diagonal data covariance
   the rotated source matrices sum to `diag(pca.eigenvalues)`. With shared
   systematics, preserve the distinction between the full matrix and the sum
   of independently inverted blocks. `hessian_fit` continues to use the
   observed half-Hessian of the full χ² for its Gaussian approximation.
3. **Report behaviour under the proposed definition.**
   - Identify the external sources using observed information in Fisher,
     global-information and PCA reports, including when a source is grouped.
     Label the prescription even when every eigenvalue is positive.
   - For each row of `fisher_diagonals_normalised`, let D be the sum of its
     source diagonals and A the sum of their absolute values. Use source
     diagonals in the displayed basis before grouping so cancellation within a
     group can be identified. If A = 0, mark the row undefined and name the
     coefficient with all-zero contributions. If A > 0 and D is negative,
     zero, or positive only within round-off relative to A, mark the row
     undefined and report the signed total. Otherwise divide by D and retain
     any signed shares. This keeps small, uniformly positive rows meaningful.
   - The Fisher heatmap should mask undefined rows and extend its colour
     range to cover finite negative shares and shares above 100% when present.
   - `global_information_matrix` splits a local variance estimate obtained
     by inverting the sum of the source matrices. Its interpretation depends
     on the covariance blocks and external prescription used. Keep the
     positive-definiteness check on that sum and the warning for negative
     shares. In a nonlinear fit, the posterior variance can differ from this
     local estimate.
   - Update PCA summaries and errors as well as docstrings. A zero expected
     eigenvalue for Gaussian data means zero first-order sensitivity in that
     direction at that point. A small eigenvalue below the threshold indicates
     weak local sensitivity. Quartic dependence can still constrain the
     posterior width. For a materially negative mixed matrix, explain the
     observed external contribution and the unavailable Gaussian width.
4. **Tests.**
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
   - In `tests/test_fisher.py`, add a nonlinear two-dataset case with
     cross-dataset covariance. Compare the total with a direct full-C
     contraction and each source with its block contraction. Exercise the
     PCA rotation with and without the correlation.
   - For a mixed fit, check the full data contraction plus an independently
     computed external half-Hessian. For an external-only fit, check the
     fallback by itself. A loaded external with positive curvature should
     appear in the report's fallback list. A materially negative eigenvalue
     should also trigger a warning naming the external.
   - Count compilations while evaluating per-dataset matrices at one point
     for several dataset shapes. Follow `tests/test_loading_compilations.py`
     and check that all Gaussian datasets share the compiled Jacobian.
   - In `tests/test_fitcontext.py`, replace the observed-Hessian expectations
     for the per-source, full, per-fit, grouped-external and PCA outputs.
     Compute the expected data matrix from the model Jacobian and covariance
     at each stored point. At the existing nonlinear fixture's stored best
     fit, the observed spectrum is approximately (−14.28, 684.58) and the
     expected spectrum is (0, 275.48) to numerical precision. Require PCA to
     succeed and flag one locally flat direction there. In `tests/test_pca.py`,
     retain the rejection of a materially negative matrix and check the
     revised diagnostic.
   - Exercise table and heatmap rows with zero contributions, exact and
     near cancellation, and a negative total (the joint-minimum example).
     Include cancellation within a group. With diagonals +2 and −1 the
     positive total gives 200% and −100%, both visible in the heatmap.
   - Comparisons with zero use a tolerance relative to the matrix scale.
5. **Docs and checks:**
   - Update the Fisher wording in the `smefit-analysis` and `smefit-dev`
     skills.
   - Run `python scripts/generate_skill_reference.py` to check nothing is
     stale (no new runcard key is planned).
   - Run `pytest -m "not slow"` and `pre-commit run --all-files`.
   - Re-run `real_template_check.py` as a reference and compare the actual
     report providers against it. Check the source shares and the external
     label on `report.yaml`. Compare the production PCA spectrum against a
     separate full-covariance contraction plus the external half-Hessian.

## External likelihoods: option A (decided 2026-12-14)

Externals expose only `compute_chi2(coeffs)` and `num_data`
(`smefit/external_chi2.py`), so smefit cannot form JᵀC⁻¹J for them. The
template's `CMS_DYMee_13TeV` is not even Gaussian: it is a Poisson likelihood.

- **Option A (chosen).** Keep ½·Hessian for externals and warn when a
  source's matrix has a negative eigenvalue beyond numerical tolerance.
  The proposed report also identifies each fallback by source. The template's
  Drell–Yan external illustrates why the label matters even when the warning
  is silent.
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

- With symmetric Q and J = L + 2Qθ it contains 4·E[(Qθ)ᵀC⁻¹(Qθ)]. The
  quadratic terms then contribute according to how far the posterior extends,
  even when it is centred on the SM.
- The Gaussian data contribution stays positive semidefinite under averaging.
  Additivity across datasets still requires block-diagonal covariance when
  each dataset uses its own covariance block. A linear model gives the same
  Fisher at every point. A narrow posterior approaches the point Fisher.
- Same idea as the prior-averaged Fisher information in the Bayesian
  Cramér–Rao bound (Van Trees inequality).
- Needs posterior samples, so it works only under `fitcontext` (on a fit that
  has run), not with gradient descent alone.
- Strongest motivation: UV models with c = g²/M², where the point Fisher on
  g vanishes at the SM. The average 4 E[g² I_c(c(g))]/M⁴ can be positive.
  I_c can be taken outside the expectation when it is constant over the samples.
  Not yet posted on #208.
- For the comparison with the coefficient average in Eq. (3.10) of
  arXiv:2105.00006, see "What the SMEFiT papers define".
- The proposed data calculation could reuse `Chi2.fisher_information(point)`
  on the samples. For externals, averaging the option A fallback would
  average observed Hessians and would inherit their sign ambiguity.

## Open points

0. **Which quantity should the report publish?** Still open with collaborators.
   The observed half-Hessian describes the local shape of the measured χ².
   Keeping it calls for documenting signed source contributions. The proposed
   JᵀC⁻¹J describes local expected sensitivity for Gaussian data, with the
   named external fallback above. A comparison with a published result
   should specify whether it used a point evaluation or a coefficient average.
1. **Check that the evaluation point is a minimum**.
   Since the total switches to JᵀC⁻¹J, keep computing the smallest
   eigenvalue of the total ½·Hessian at the evaluation point and warn when it
   is negative ("this point is not a minimum of the χ²; gradient descent may
   not have converged"). To decide:
   - whether to do it at all, and where (`total_fisher_information_matrix`,
     or next to the gradient-descent result);
   - what to do under `gradient_descent_settings: {sm_solution: true}`, where
     the point is the baseline and not a minimum by design: skip the check,
     or reword the message.
