# Experimental data

Each measurement is a YAML file `commondata/<name>.yaml`. For example:

```yaml
dataset_name: CMS_ttZ_13TeV_pTZ
doi: 10.17182/hepdata.91636.v2/t1
location: Data from Figure 5a
arxiv: '1907.11270'
hepdata: https://www.hepdata.net/record/ins1746445?version=2&table=...
units: fb/GeV
description: absolute differential ttZ production cross section in the full phase space as a function of the transverse momentum of the Z boson
luminosity: 77.5
num_data: 4
num_sys: 1
data_central: [3.834, 4.809, 2.115, 0.3299]
statistical_error: [0.558, 0.512, 0.251, 0.0574]
systematics:
  - [0.4110, 0.3790, 0.1625, 0.0324]
sys_names: [UNCORR]
sys_type: [ADD]
```

| Key | Content |
|---|---|
| `dataset_name` | must equal the file name |
| `doi`, `arxiv`, `hepdata`, `location`, `description` | where the measurement comes from |
| `units` | units of the central values |
| `luminosity` | integrated luminosity in fb⁻¹, a number or one per point. Used by projections. |
| `num_data`, `num_sys` | number of data points and of systematic sources |
| `data_central` | central values, `num_data` of them |
| `statistical_error` | statistical uncertainties, `num_data` of them |
| `systematics` | systematic uncertainties in absolute units, a `num_sys` × `num_data` matrix |
| `sys_names` | how each systematic is correlated (below) |
| `sys_type` | `ADD` (additive) or `MULT` (multiplicative: scales with the central value) |

For a single data point, scalars can replace the lists, and for a single systematic
`sys_names` and `sys_type` can be plain strings.

The provenance fields feed the dataset table written by `write_dataset_table`
([](../reports/catalogue.md#datasets)). Quote arXiv numbers (`'1907.11270'`). An
unquoted one is read as a number and loses its trailing zero.

## Correlations

`sys_names` says how each systematic is correlated:

`UNCORR`, `THEORYUNCORR`
: uncorrelated between data points; added in quadrature to the diagonal.

`CORR`, `THEORYCORR`
: fully correlated between the data points of this dataset.

any other name
: fully correlated between all the data points of **all** datasets carrying a
  systematic of the same name. A common luminosity uncertainty is the typical
  example.

[](covariance.rst) builds the covariance matrix from them step by step.

Both kinds of systematic are written in absolute units. A `MULT` one is
proportional to the central value: with `use_t0: True` it is rescaled to the SM
prediction instead of the measured value (the $t_0$ prescription, see
[](covariance.rst)).

## Turning uncertainties off per dataset

Two optional keys on a dataset entry of a runcard zero out the statistical or
systematic uncertainties of that dataset, for closure tests and projections:

```yaml
datasets:
  - {name: DATASET_A, order: LO, stat_unc: zero}                                    # stat off
  - {name: DATASET_B, order: LO, syst_unc: zero}                                    # syst off
  - {name: DATASET_C, order: LO, stat_unc: zero, syst_unc: zero, theory_cov: zero}  # everything off
```

The default, `current`, uses the uncertainties as they are in the file. A
warning is logged whenever one is zeroed. A dataset with every uncertainty
zeroed has a singular covariance block. SMEFiT checks every dataset's block and
stops with a single error that names all the datasets affected.

## Covariance-matrix-only datasets

Some measurements publish only a covariance matrix. Decompose it into
correlated systematics before writing the file. Diagonalising it,

$$
\text{cov}_{ij} = \sum_k u_{ik}\,\lambda_k\,u_{jk} = \sum_k \sigma^k_i \sigma^k_j ,
\qquad \sigma^k_i = \sqrt{\lambda_k}\, u_{ik} ,
$$

gives `num_data` artificial systematics $\sigma^k$. Write them with
`sys_names: CORR` and `statistical_error` set to zero.
