# The SMEFiT database

The experimental data and theory predictions are not part of the code. They
live in a separate repository,
[smefit_database](https://github.com/LHCfitNikhef/smefit_database), which
`smefit_setup_local` offers to clone ([](../getting_started/local_setup.md)).
Runcards refer to it through the `smefit_database` path prefix:

```yaml
data_path: smefit_database/commondata
theory_path: smefit_database/theory
```

## Layout

```text
smefit_database/
  data_summary.yaml            # catalogue: every dataset, grouped by experiment
  operators_implemented.yaml   # catalogue: every Wilson coefficient, with its WCxf definition
  ext_likelihood_summary.yaml  # catalogue: external likelihoods, as ready-to-paste runcard blocks
  commondata/                  # <dataset>.yaml — measurements, one file per dataset
  commondata_projections_L0/   # projected datasets for future colliders
  theory/                      # <dataset>.json — SM and EFT predictions, same names as commondata
  external_chi2/               # Python modules for external likelihoods, with their data
  runcards/                    # example runcards maintained with the database
```

A dataset is identified by its name: `commondata/<name>.yaml` holds the
measurement ([](data.md)) and `theory/<name>.json` the predictions
([](theory_tables.md)). Every dataset listed in a runcard needs both files.

`data_summary.yaml` lists the datasets by experiment, with the recommended
perturbative order and the orders available in the theory file:

```yaml
ATLAS:
  - {name: ATLAS_ttZ_13TeV_pTZ, order: NLO_QCD, allowed_orders: [LO, NLO_QCD]}
```

## Querying the database

The `smefit-datasets` skill ships a small command-line tool for exploring the
database. It needs only the standard library and PyYAML, and it reads the
database location from `.config/paths.yaml`:

```bash
DB=.agents/skills/smefit-datasets/scripts/smefit_db.py
python $DB locate                  # where is the clone? prints the runcard paths
python $DB search ttZ              # datasets matching a keyword or experiment
python $DB info CMS_ttZ_13TeV_pTZ  # metadata, orders and the operators it depends on
python $DB operators Opt           # implemented Wilson coefficients matching a pattern
python $DB ext Optimal             # external likelihoods, as runcard blocks
```

Every subcommand takes `--json` for machine-readable output.

## Operator names

Coefficient names in a runcard must match the keys of the theory files
exactly: `OtG`, `OpWB`, `O81qq`, …. The master list, with the definition of
each coefficient in the [WCxf](https://wcxf.github.io) Warsaw basis, is
`operators_implemented.yaml`. Only the coefficients listed in a runcard enter
the fit: operators in the theory files that the runcard leaves out are not
varied.
