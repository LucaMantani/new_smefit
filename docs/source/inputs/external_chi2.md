# External likelihoods

Some likelihoods do not fit the commondata-plus-theory-table format: a
Poisson likelihood for high-mass Drell–Yan tails, optimal observables at future
lepton colliders with their own inverse covariance matrices, low-energy
constraints. SMEFiT includes them as *external* $\chi^2$ modules, which add
their contribution to the global $\chi^2$.

## Using an external likelihood

Each entry under `external_chi2:` names a class and the Python file that
defines it:

```yaml
external_chi2:
  CMS_DYMee_13TeV:                       # the class name, inside the module
    path: new_smefit/external_chi2/drell_yan/CMS_DYMee_13TeV.py
    order: NLO_QCD                       # any other key goes to the constructor
    use_quad: True
    group: LHC-DY                        # optional: groups it in report tables
```

- `path` uses the same path prefixes as every runcard path. Modules ship in
  this repository (`new_smefit/external_chi2/`) and in the database
  (`smefit_database/external_chi2/`).
- `group` is read by SMEFiT for the report and Fisher tables, and is not passed
  on to the module. Every other key is passed verbatim to the constructor.
- `max_scale` sets an energy cut for this likelihood only, and `null` exempts
  it from a global cut ([](../running/runcards.md)).
- `rg_matrix` reuses a stored RGE matrix: a fit name, a folder or a pickle,
  like `rge.rg_matrix` ([](../running/rge.md)).

`smefit_db.py ext` lists the likelihoods in the database as ready-to-paste
runcard blocks ([](database.md)). A runcard may also have external likelihoods
and no `datasets:` at all.

## Writing one

The class must follow this contract:

- the constructor accepts `coefficients=` (the `CoefficientGroup` of the fit)
  and `rge_dict=` (the runcard's `rge` block, or `None`), plus the extra keys
  of its runcard entry. To support an energy cut it must also accept
  `max_scale=None`. SMEFiT refuses to apply a cut to a module whose constructor
  does not take it;
- the instance has an integer attribute `num_data`, the number of data points
  it contributes;
- `compute_chi2(values)` returns the $\chi^2$ for `values`, the array of free
  coefficients in the order `coefficients.free_names`.

Write `compute_chi2` with `jax.numpy`. The total $\chi^2$ is compiled and
differentiated: the Hessian fit, NUTS, whitening and the Fisher information all
need its gradient.

The simplest way to obtain predictions is SMEFiT's own model. Load the module's
data through the API as a one-dataset runcard, and the energy cut and the RGE
are applied exactly as for ordinary datasets:

```python
import jax.numpy as jnp

from smefit.api import smefitAPI
from smefit.model import EFTModel
from smefit.rge import build_rge_matrix


class MyLikelihood:
    def __init__(self, coefficients, rge_dict=None, order="LO", max_scale=None):
        spec = dict(
            data_path="/path/to/commondata",
            theory_path="/path/to/theory",
            datasets=[{"name": "MY_DATASET", "order": order, "max_scale": max_scale}],
        )
        data = smefitAPI.data(**spec)  # DataGroup, already cut
        theory = smefitAPI.theory(**spec)  # TheoryGroup, cut the same way

        rge_matrix = None
        if rge_dict is not None:
            rge_matrix = build_rge_matrix(
                rge_dict=rge_dict,
                coeff_list=sorted(coefficients.names),
                theory_group=theory,
            )

        self.model = EFTModel(theory, coefficients, False, rge_matrix=rge_matrix)
        self.data_cv = data.cv
        self.inv_covmat = jnp.linalg.inv(data.exp_covmat)
        self.num_data = data.num_data

    def compute_chi2(self, values):
        residuals = self.data_cv - self.model.forward_map(values)
        return residuals @ self.inv_covmat @ residuals
```

The Drell–Yan modules in `external_chi2/drell_yan/` are complete examples,
including a Poisson likelihood, the $t_0$ prescription and the reuse of a stored
RGE matrix through `rg_matrix` and `save_rge_path`.

```{note}
An external likelihood builds its own RGE matrix when it is loaded. The
`rge_matrix.pkl` of a fit covers only the `datasets`.
```
