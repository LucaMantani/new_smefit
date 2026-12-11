# Projections

SMEFiT can turn existing measurements into *pseudodata* for a future run or
collider: the same observables and binning, with central values set by a
theory hypothesis and uncertainties rescaled to a new luminosity. This is how
HL-LHC projections are made, for example. The pseudodata are written as ordinary
commondata files, so a later fit uses them like any other dataset.

## Method

Start from a measurement with $n_{\rm bin}$ points, central values $D_i$,
relative statistical uncertainties $\tilde\delta_i^{\rm (stat)}$ and
systematics $\tilde\delta_{k,i}^{\rm (sys)}$. Let $T_i$ be the theory
prediction under the chosen hypothesis: the SM, or the SM plus the EFT at fixed
values of the coefficients.

**Central values.** Level-0 pseudodata (`noise: L0`) put the central values
exactly on the prediction, $\mathcal{O}_i^{\rm (exp)} = T_i$. Level-1
pseudodata (`noise: L1`) fluctuate them according to the projected
uncertainties,

$$
\mathcal{O}_i^{\rm (exp)} = T_i\left(1 + r_i\,\delta_i^{\rm (stat)}
+ \sum_{k=1}^{n_{\rm sys}} r_{k,i}\,\delta_{k,i}^{\rm (sys)}\right),
$$

with $r_i$ and $r_{k,i}$ standard Gaussian random numbers, correlated as the
systematics are. In practice the values are drawn from a multivariate Gaussian
with the projected covariance matrix. That matrix also contains the theory
covariance when `use_theory_covmat: True`.

**Statistical uncertainties** scale as the square root of the number of events.
They are first moved from the measured to the predicted central value, by a factor
$\sqrt{T_i/D_i}$. Then they are rescaled from the original luminosity
$\mathcal{L}$ (the `luminosity` of the commondata file) to the new one:

$$
\delta_i^{\rm (stat)} = \tilde\delta_i^{\rm (stat)}
\sqrt{\frac{\mathcal{L}}{\mathcal{L}_{\rm new}}} .
$$

**Systematic uncertainties** cannot be extrapolated from first principles.
They are reduced by a common factor that models improvements in the
experimental performance:

$$
\delta_{k,i}^{\rm (sys)} = f_{\rm red}^{\rm sys}\,\tilde\delta_{k,i}^{\rm (sys)} .
$$

The HL-LHC projection studies {cite:p}`Cepeda:2019klc` adopt
$f_{\rm red}^{\rm sys} = 1/2$ in their optimistic scenario. Multiplicative
systematics are first moved to the predicted central value, as in the $t_0$
prescription.

**Datasets without a statistical/systematic breakdown**, those whose
statistical uncertainties are all zero, have their total uncertainty reduced
by $f_{\rm red}^{\rm tot}$ instead. A value of about $1/3$ is the typical
choice. When the uncertainties of such a dataset are an artificial
decomposition of a covariance matrix, only the diagonal can be rescaled, and
the correlations are lost.

## Creating projections

A projection runcard lists the datasets to project and the
`pseudodata_settings`, and runs the `write_pseudodata` action:

```{literalinclude} ../../../template_runcards/projections.yaml
:language: yaml
```

`pseudodata_settings`:

`lumi_new`
: the target luminosity in fb⁻¹. Without it the uncertainties are not rescaled
  and the files keep their names. This is a closure test: the same data, with
  central values replaced by the prediction.

`noise`
: `L0` (central values on the prediction, the default) or `L1` (fluctuated).

`seed`
: the random seed for `L1`.

`fred_sys`, `fred_tot`
: the reduction factors $f_{\rm red}^{\rm sys}$ and $f_{\rm red}^{\rm tot}$.
  Both default to 1, no reduction. They are applied only together with
  `lumi_new`.

`coefficients`
: the EFT hypothesis. Every coefficient must be fixed: a `value`, or an
  `expr` of other fixed ones. Leave the block out to project the SM.

Run it like any runcard:

```bash
smefit my_projection.yaml
```

The projected datasets go to `<output>/pseudodata/`. With `lumi_new`, each
file gets the suffix `_proj`, and a copy of the dataset's theory file is written
under that name to `<output>/pseudodata_theory/`, so that the pair can be used
together. Every systematic is
written as `ADD`, since it is already in absolute units.

## Using projections

Point `data_path` and `theory_path` at the two folders, or copy the files into
a database:

```yaml
data_path: /path/to/my_projection/pseudodata
theory_path: /path/to/my_projection/pseudodata_theory
datasets:
  - {name: ATLAS_tt_13TeV_ljets_2016_Mtt_proj, order: NLO_QCD}
```

Pseudodata are always generated from every data point. `write_pseudodata`
refuses a runcard with a `max_scale` cut, so apply the cut in the fits that use
the pseudodata instead. Projected datasets for future colliders that are
maintained centrally live in `smefit_database/commondata_projections_L0/`.
