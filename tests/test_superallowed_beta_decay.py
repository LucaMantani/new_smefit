"""Superallowed beta decays: the LEFT shift the chi2 adds to the SM is V_ud-free."""

import importlib.util
import pathlib

import numpy as np
import pytest

from smefit.core import Coefficient, CoefficientGroup

MODULE = (
    pathlib.Path(__file__).parents[1]
    / "external_chi2/low_energy/superallowed_beta_decay.py"
)

# d(shift)/dc in 1e-6 GeV^-2 per TeV^-2, the shift being the term next to
# -2 sqrt(2) G_F. Tree level: 2 (c_ql^(3) - c_phiq^(3) - c_ll^(1221) + c_phil2^(3)).
# The extra 1% is QED running from mZ to 2 GeV. With rgevolve's V_ud left in
# (counted twice) it is +-1.9687, so the tolerance must stay well below 2.6%.
SHIFT_PER_COEFF = {
    "Oql13": 2.0202,
    "O3pl2": 2.0202,
    "O3pq": -2.0202,
    "Oll1221": -2.0202,
}


@pytest.mark.slow
def test_left_shift_has_vud_factored_out():
    spec = importlib.util.spec_from_file_location("superallowed_beta_decay", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    coefficients = CoefficientGroup(
        [
            Coefficient(
                name=n, free=True, prior={"dist": "uniform", "low": -1.0, "high": 1.0}
            )
            for n in SHIFT_PER_COEFF
        ]
    )
    chi2 = module.SA_beta_decays(coefficients, rge_dict={"init_scale": 91.1876})
    vud_rgevolve = getattr(module, "_VUD_RGEVOLVE", 1.0)

    for name, expected in SHIFT_PER_COEFF.items():
        shift = float(chi2._dL[coefficients.names.index(name)]) / vud_rgevolve / 1e-6
        assert shift == pytest.approx(expected, rel=1e-3), name
