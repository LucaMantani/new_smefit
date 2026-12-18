"""Toy reproduction of issue #48: negative entries in the Fisher information.

Mirrors the coefficient block of template_runcards/report.yaml::

    OtG   = y**2 + 0.5*OpWB**2   (constrained)
    OpBox = 100*y                (constrained)
    free: OpWB, OpD, y

TOP sees only OtG, with data above the SM (it prefers OtG > 0). HIGGS sees
OpBox, OpWB and OpD, with data on the SM. The script compares the current
Fisher matrices (half the Hessian of each dataset's chi2) with the expected
Fisher information J^T C^-1 J.

Run from the repository root, with the smefit environment active::

    python dev_notes/issue_48/repro_issue48.py
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from smefit.chi2 import build_datasets_chi2  # noqa: E402
from smefit.core import (  # noqa: E402
    Coefficient,
    CoefficientGroup,
    DataGroup,
    Dataset,
    Theory,
    TheoryGroup,
)
from smefit.fisher import fisher_information_matrices  # noqa: E402
from smefit.model import EFTModel  # noqa: E402

PRIOR = {"dist": "uniform", "low": -5.0, "high": 5.0}


def dataset(name, cv):
    n = len(cv)
    return Dataset(
        name=name,
        num_data=n,
        central_values=jnp.array(cv, dtype=float),
        stat_err=jnp.ones(n),
        syst_err=jnp.zeros((1, n)),
        sys_names=["UNCORR"],
        sys_types=["ADD"],
        luminosity=jnp.ones(n),
    )


def theory(name, sm, eft):
    n = len(sm)
    return Theory(
        name=name,
        order="LO",
        sm_pred=jnp.array(sm, dtype=float),
        eft_pred=eft,
        sm_covmat=jnp.eye(n),
        scales=jnp.full(n, 100.0),
        operators=list(eft),
    )


coefficients = CoefficientGroup(
    [
        Coefficient(name="OpWB", free=True, prior=PRIOR),
        Coefficient(name="OpD", free=True, prior=PRIOR),
        Coefficient(name="y", free=True, prior=PRIOR),
        Coefficient(
            name="OtG", free=False, vars=["y", "OpWB"], expr="y**2 + 0.5*OpWB**2"
        ),
        Coefficient(name="OpBox", free=False, vars=["y"], expr="100*y"),
    ]
)
L_OTG = [1.0, 2.0]  # linear OtG correction of the TOP bins
theories = TheoryGroup(
    [
        theory("TOP", [10.0, 20.0], {"OtG": L_OTG}),
        theory(
            "HIGGS",
            [5.0, 6.0, 7.0],
            {
                "OpBox": [0.01, 0.02, 0.0],
                "OpWB": [1.0, -0.5, 0.3],
                "OpD": [0.2, 1.0, -0.7],
            },
        ),
    ]
)
data = DataGroup([dataset("TOP", [10.8, 21.5]), dataset("HIGGS", [5.0, 6.0, 7.0])])
model = EFTModel(theories, coefficients, use_quad=False)
covmat = jnp.eye(data.num_data)
per_dataset = build_datasets_chi2(model, data, covmat)

# DataGroup orders the datasets itself: slice by its own order
slices, start = {}, 0
for name, ndata in zip(data.names, data.ndata_list):
    slices[name] = slice(start, start + ndata)
    start += ndata


def expected_fisher(point, rows):
    jac = jax.jacfwd(model.forward_map)(point)[rows]
    inv_c = jnp.linalg.inv(covmat[rows, rows])
    return np.array(jac.T @ inv_c @ jac)


print("free coefficients:", coefficients.free_names)
for label, point in [
    ("SM point (y = 0)", jnp.zeros(3)),
    ("near the best fit (y = 1e-3)", jnp.array([0.0, 0.0, 1e-3])),
]:
    print(f"\n=== {label} ===")
    observed = fisher_information_matrices(per_dataset, point)
    for name in ("TOP", "HIGGS"):
        f_obs = observed[name].values
        f_exp = expected_fisher(point, slices[name])
        print(
            f"{name:5s} current ½·Hessian diag = {np.round(np.diag(f_obs), 4)}"
            f"  eigenvalues = {np.round(np.linalg.eigvalsh(f_obs), 4)}"
        )
        print(
            f"{name:5s} expected JᵀC⁻¹J  diag = {np.round(np.diag(f_exp), 4)}"
            f"  eigenvalues = {np.round(np.linalg.eigvalsh(f_exp), 4)}"
        )
    # the difference on y is the residual term -2 r^T C^-1 l_OtG
    top = slices["TOP"]
    r = data.cv[top] - model.forward_map(point)[top]
    print(f"TOP residual term -2·rᵀC⁻¹·l_OtG = {float(-2 * r @ jnp.array(L_OTG)):.4f}")
