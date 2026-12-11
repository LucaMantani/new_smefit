# Output and the Python API

```{include} ../../../.agents/skills/smefit-analysis/references/output-layout.md
:start-line: 1
```

## Working with fits in Python

`Fit.from_folder` is the entry point for post-processing:

```python
from smefit.fit_result import Fit

fit = Fit.from_folder("smefit_results/fits/my_fit")
fit.fit_results.best_fit_point  # {coefficient: value}
fit.confidence_bounds(95, "eti")  # {coefficient: [(low, high)]}
fit.confidence_bounds(95, "hdi")  # several pieces for a multimodal posterior
```

Every resource of the dependency graph can also be computed directly through
the reportengine API, `smefit.api.smefitAPI`, with the runcard keys as keyword
arguments:

```python
from smefit.api import smefitAPI

spec = dict(
    data_path="smefit_database/commondata",
    theory_path="smefit_database/theory",
    datasets=[{"name": "LEP1_EWPOs_2006", "order": "LO"}],
    coefficients={"OpWB": {"free": True}, "OpD": {"free": True}},
    use_quad=False,
)
chi2 = smefitAPI.chi2(**spec)  # the chi2, a JAX function of the free coefficients
data = smefitAPI.data(**spec)  # DataGroup: central values, uncertainties
```

The API pages of this documentation list every class and function.
