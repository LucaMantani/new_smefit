"""
Superallowed beta decays: the LEFT shift the chi2 adds to the SM is V_ud-free.

Not collected by the main suite or CI (pytest only looks under tests/).
Run it explicitly: pytest external_chi2/low_energy
"""

import importlib.util
import pathlib

import jax
import numpy as np
import pytest

from smefit.core import Coefficient, CoefficientGroup

pytest.importorskip("rgevolve")  # optional: pip install rgevolve

# Ft ~ 5e27 in the chi2 units: its square overflows float32.
jax.config.update("jax_enable_x64", True)

MODULE = pathlib.Path(__file__).parent / "superallowed_beta_decay.py"

# Expected d(shift)/dc for each coefficient, where the shift is the NP term
# added to -2 sqrt(2) G_F in the beta-decay amplitude, with rgevolve's V_ud
# divided out. Units: shift in GeV^-2, c in TeV^-2, so values are x 1e-6.
# Tree-level matching gives +-2; running from mZ to 2 GeV adds ~1%.
SHIFT_PER_COEFF = {
    "Oql13": 2.0202,
    "O3pl2": 2.0202,
    "O3pq": -2.0202,
    "Oll1221": -2.0202,
}


@pytest.mark.slow
def test_jacobian_matches_tree_level_matching():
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


def test_chi2_smeft_shift_is_degenerate_with_vud():
    """
    Check that a V_ud-free shift eps * 2 sqrt(2) G_F acts as V_ud -> V_ud * (1 - eps).
    With V_ud counted twice, the two chi2 differ by about 5%.
    """
    spec = importlib.util.spec_from_file_location("superallowed_beta_decay", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    vud = module._BD_PARAM_DEFAULTS["Vud"]
    drv = module._BD_PARAM_DEFAULTS["DRV"]
    eps = 1e-3
    L = module._VUD_RGEVOLVE * eps * 2.0 * np.sqrt(2.0) * module._GF

    with_shift = module._chi2_smeft(drv, 0.0, 0.0, 0.0, vud, L)
    rescaled_vud = module._chi2_smeft(drv, 0.0, 0.0, 0.0, vud * (1.0 - eps), 0.0)

    assert float(with_shift) == pytest.approx(float(rescaled_vud), rel=1e-6)
