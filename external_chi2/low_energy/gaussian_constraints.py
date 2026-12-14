"""Gaussian prior constraints on beta-decay nuisance parameters and Vud for hessian fits.

Example runcard entries::

    external_chi2:
      SA_beta_decays:
        path: smefit_database/external_chi2/low_energy/superallowed_beta_decay.py
      GaussConstraintDRV:
        path: smefit_database/external_chi2/low_energy/gaussian_constraints.py
        central: 0.02471
        sigma: 0.00025

Default central values and sigmas (overridable in the runcard):
  DRV  : central = 0.02471,  sigma = 0.00025   (Hardy & Towner, arXiv:2010.13797)
  eta1 : central = 0.0,      sigma = 1.0        (loose — data-driven)
  eta2 : central = 0.0,      sigma = 1.0        (loose — data-driven)
  eta3 : central = 0.0,      sigma = 1.0        (loose — data-driven)
  Vud  : central = 0.97376,  sigma = 0.00032    (PDG 2026, kaon+pion decays)
"""

import jax.numpy as jnp


class _GaussConstraintBase:
    """Base class — subclasses just set _param_name and the defaults."""

    _param_name = None  # override in each subclass

    def __init__(self, coefficients, rge_dict=None, central=None, sigma=None, **_):
        """
        coefficients: The Wilson coefficients to be used in the analysis.
        rge_dict: A dictionary containing the RGE information (unused).
        central: Central value of the Gaussian. Defaults to the class value.
        sigma: Width of the Gaussian. Defaults to the class value.
        """
        self.coefficients = coefficients
        names = [str(n) for n in coefficients.names]
        self._idx = names.index(self._param_name) if self._param_name in names else None
        self._central = float(central if central is not None else self._default_central)
        self._sigma = float(sigma if sigma is not None else self._default_sigma)
        self.num_data = 1

    def compute_chi2(self, coefficient_values):
        # free parameters; resolve() gives the full vector
        if self._idx is None:
            return 0.0
        val = self.coefficients.resolve(coefficient_values)[self._idx]
        return ((val - self._central) / self._sigma) ** 2


class GaussConstraintDRV(_GaussConstraintBase):
    """Gaussian prior on DRV (universal radiative correction Delta_R^V).

    Default: central = 0.02467, sigma = 0.00022  (Hardy & Towner 2020)
    """

    _param_name = "DRV"
    _default_central = 0.02471
    _default_sigma = 0.00025


class GaussConstraintEta1(_GaussConstraintBase):
    """Gaussian prior on eta1 (isospin-breaking nuclear correction).

    Default: central = 0.0, sigma = 1.0  (data-driven; tighten as needed)
    """

    _param_name = "eta1"
    _default_central = 0.0
    _default_sigma = 1.0


class GaussConstraintEta2(_GaussConstraintBase):
    """Gaussian prior on eta2 (isospin-breaking nuclear correction).

    Default: central = 0.0, sigma = 1.0  (data-driven; tighten as needed)
    """

    _param_name = "eta2"
    _default_central = 0.0
    _default_sigma = 1.0


class GaussConstraintEta3(_GaussConstraintBase):
    """Gaussian prior on eta3 (Q-value-dependent nuclear correction).

    Default: central = 0.0, sigma = 1.0  (data-driven; tighten as needed)
    """

    _param_name = "eta3"
    _default_central = 0.0
    _default_sigma = 1.0


class GaussConstraintVud(_GaussConstraintBase):
    """Gaussian prior on Vud from kaon/pion decays (external to beta decays).

    Default: central = 0.97376, sigma = 0.00032  (PDG 2026)
    """

    _param_name = "Vud"
    _default_central = 0.97367
    _default_sigma = 0.00032
