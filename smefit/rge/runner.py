"""The :class:`RGE` runner: pure computation of RGE matrices via ``wilson``.

Relies on the monkey patches applied by :mod:`smefit.rge._patches` (imported
before this module by :mod:`smefit.rge`), but otherwise does no file I/O.
"""

import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
import wilson

from smefit.constants import gs, mz
from smefit.wcxf import SMEFIT_TO_WARSAW, breaking_message, warsaw_map

# Numerical threshold for filtering small Wilson coefficient values
_SMALL_VALUE_THRESHOLD = 1e-14

# Allowed values for the corresponding `rge:` runcard keys. Kept here, next to
# the RGE runner that gives them meaning, and imported by smefitConfig.parse_rge
# so a typo is caught at config time.
ALLOWED_YUKAWA = frozenset({"top", "none", "full"})
ALLOWED_SMEFT_ACCURACY = frozenset({"integrate", "leadinglog"})

# The observable-basis operator names an RGE matrix can have rows for. Fixed by
# the WCxf translation table.
ALL_OPS = tuple(sorted(SMEFIT_TO_WARSAW))

_logger = logging.getLogger(__name__)

###########################
# Input parameter options #
###########################

# copying so we could use the default parameters later
default_params = wilson.run.smeft.smpar.p.copy()

top_yukawa = {
    "Vus": 0.0,
    "Vub": 0.0,
    "Vcb": 0.0,
    "gamma": 0.0,
    "m_b": 0.0,
    "m_s": 0.0,
    "m_c": 0.0,
    "m_u": 0.0,
    "m_d": 0.0,
    "m_e": 0.0,
    "m_mu": 0.0,
    "m_tau": 0.0,
}

no_yukawa = {**top_yukawa, "m_t": 0.0}

QCD_only = {
    "alpha_e": 0.0,
    "m_W": 1e-20,
    "m_h": 1e-20,
}


def evolve_gs(scale: float) -> float:
    """Evolve the strong coupling from ``mz`` to *scale*.

    Parameters
    ----------
    scale : float
        Target scale in GeV.

    Returns
    -------
    float
        ``gs`` at *scale*, from 1-loop running with ``nf=6``.
    """
    beta0 = 11 - 2 / 3 * 6
    return gs / np.sqrt(1 + 2 * beta0 * gs**2 / (4 * np.pi) ** 2 * np.log(scale / mz))


@contextmanager
def _wilson_params(yukawa: str, adm_QCD: bool) -> Iterator[None]:
    """Temporarily set wilson SM parameters, restoring originals on exit.

    Parameters
    ----------
    yukawa : str
        One of :data:`ALLOWED_YUKAWA`.
    adm_QCD : bool
        If True, zero the electroweak couplings so only the QCD anomalous
        dimension contributes.
    """
    saved = wilson.run.smeft.smpar.p.copy()
    try:
        if yukawa == "top":
            wilson.run.smeft.smpar.p.update(**top_yukawa)
        elif yukawa == "none":
            wilson.run.smeft.smpar.p.update(**no_yukawa)
        elif yukawa == "full":
            wilson.run.smeft.smpar.p.update(**default_params)

        if adm_QCD:
            wilson.run.smeft.smpar.p.update(**QCD_only)

        yield
    finally:
        wilson.run.smeft.smpar.p.clear()
        wilson.run.smeft.smpar.p.update(saved)


class RGE:
    """
    Class to compute the RGE matrix for the SMEFT Wilson coefficients.
    The RGE matrix is computed at the initial scale `init_scale` and
    evolved to the scale of interest.

    Parameters
    ----------
    wc_names: Sequence[str]
        list of Wilson coefficient names to be included in the RGE matrix
    init_scale: float
        initial scale of the Wilson coefficients
    accuracy: str
        accuracy of the RGE integration. Options: "leadinglog" or "integrate".
        Default is 'integrate'. Inherited behaviour from wilson package.
    adm_QCD: bool
        if True, only the QCD anomalous dimension is used. Default is False.
    yukawa: str
        Yukawa parameterization to be used. Options: "top", "none" or "full".
        Default is "top".
    """

    def __init__(
        self,
        wc_names: Sequence[str],
        init_scale: float,
        accuracy: str = "integrate",
        adm_QCD: bool = False,
        yukawa: str = "top",
    ) -> None:
        # order the Wilson coefficients alphabetically
        self.wc_names = sorted(wc_names)
        self.init_scale = init_scale
        self.accuracy = accuracy
        self.adm_QCD = adm_QCD
        self.yukawa = yukawa
        # (kind, origin) pairs already warned about by map_to_smefit, so a
        # dynamic-scale run warns once per operator, not once per scale
        self._reported: set[tuple[str, str]] = set()

        if yukawa not in ALLOWED_YUKAWA:
            raise ValueError(f"Yukawa parameter not supported: {yukawa}")

        _logger.info(f"Using Yukawa parameterization: {yukawa}.")
        _logger.info(
            f"Using anomalous dimension order: {'QCD' if adm_QCD else 'full'}."
        )
        _logger.info(
            f"Initializing RGE runner with initial scale {init_scale} GeV and accuracy {accuracy}."
        )

    @classmethod
    def from_rge_dict(
        cls, rge_dict: Mapping[str, Any], wc_names: Sequence[str]
    ) -> "RGE":
        """Build a runner from a raw or parsed ``rge:`` dict.

        Parameters
        ----------
        rge_dict : Mapping[str, Any]
            The runcard ``rge:`` block. Only the four keys of :attr:`settings`
            are read, each with the same default the runcard documents.
        wc_names : Sequence[str]
            Wilson coefficient names to include in the RGE matrix.

        Returns
        -------
        RGE
            Runner configured from *rge_dict*.
        """
        return cls(
            wc_names,
            init_scale=float(rge_dict.get("init_scale", 1e3)),
            accuracy=str(rge_dict.get("smeft_accuracy", "integrate")),
            adm_QCD=bool(rge_dict.get("adm_QCD", False)),
            yukawa=str(rge_dict.get("yukawa", "top")),
        )

    @property
    def settings(self) -> dict[str, Any]:
        """The physics settings that determine the RGE matrices this runner produces.

        These four values, and only these four, decide whether a stored
        ``rge_matrix.pkl`` may be reused: ``RGEMatrix.read_cache``
        compares this dict against the ``rge_settings`` entry of the pickle with
        strict equality. Adding a key here — or renaming one — invalidates every
        RGE matrix ever written, so don't.

        ``obs_scale`` and ``scale_variation`` are deliberately absent: they
        select *which* scales are requested, not how the running is done, and a
        cached matrix keyed by scale is reusable across runcards that ask for
        different scales.

        Returns
        -------
        dict[str, Any]
            ``{'init_scale': float, 'smeft_accuracy': str, 'adm_QCD': bool,
            'yukawa': str}``.
        """
        return {
            "init_scale": self.init_scale,
            "smeft_accuracy": self.accuracy,
            "adm_QCD": self.adm_QCD,
            "yukawa": self.yukawa,
        }

    def RGEmatrix_dict(self, scale: float) -> dict[str, dict[str, float]]:
        """
        Compute the RGE solution at the scale `scale` and return it as a dictionary.

        Parameters
        ----------
        scale : float
            Observable scale in GeV to evolve down (or up) to.

        Returns
        -------
        dict[str, dict[str, float]]
            One entry per name in :attr:`wc_names`, mapping the observable-basis
            operators it feeds into to their coefficients. External couplings
            map to an empty dict.
        """
        rge_matrix_dict: dict[str, dict[str, float]] = {}
        with _wilson_params(self.yukawa, self.adm_QCD):
            for wc_name, wc_vals in self.RGEbasis.items():
                # External couplings map to the null vector: evolving them is a no-op,
                # so skip the (expensive) wilson call and return no entries.
                if not wc_vals:
                    rge_matrix_dict[wc_name] = {}
                    continue

                _logger.info(f"Computing RGE for {wc_name} at {scale} GeV.")
                wc_init = wilson.Wilson(
                    wc_vals, scale=self.init_scale, eft="SMEFT", basis="Warsaw"
                )
                wc_init.set_option("smeft_accuracy", self.accuracy)

                wc_final = wc_init.match_run(scale=scale, eft="SMEFT", basis="Warsaw")

                # Remove small values
                wc_final_vals = {
                    key: value
                    for key, value in wc_final.dict.items()
                    if abs(value) > _SMALL_VALUE_THRESHOLD
                }

                rge_matrix_dict[wc_name] = self.map_to_smefit(
                    wc_final_vals, scale, origin=f"Running {wc_name}"
                )

        return rge_matrix_dict

    def RGEmatrix(self, scale: float) -> pd.DataFrame:
        """
        Compute the RGE solution at the scale `scale` and return it as a pandas DataFrame.

        Parameters
        ----------
        scale : float
            Observable scale in GeV.

        Returns
        -------
        pandas.DataFrame
            Rows indexed by observable-basis operator, columns
            :attr:`wc_names`. All-zero rows are dropped, so the index is a
            subset of :attr:`all_ops` and varies with the requested
            coefficients.
        """
        # compute the RGE matrix dict at the scale `scale`
        rge_matrix_dict = self.RGEmatrix_dict(scale)

        # create the RGE matrix as pandas dataframe
        rge_matrix = pd.DataFrame(
            columns=self.wc_names, index=self.all_ops, dtype=float
        )

        for wc_name, wc_dict in rge_matrix_dict.items():
            for op in self.all_ops:
                rge_matrix.loc[op, wc_name] = wc_dict.get(op, 0.0)
        # if there are rows with all zeros, remove them
        rge_matrix = rge_matrix.loc[(rge_matrix != 0).any(axis=1)]

        return rge_matrix

    @cached_property
    def RGEbasis(self) -> dict[str, dict[str, float]]:
        """
        Returns the RGE basis translated from smefit to Warsaw.

        Returns
        -------
        dict[str, dict[str, float]]
            One entry per name in :attr:`wc_names`, mapping Warsaw-basis names
            to their values in GeV^-2. A coefficient absent from the WCxf
            translation table is assumed to be an external coupling and maps to
            an empty dict.
        """
        # computes the translation from the smefit basis to the Warsaw basis
        # as expected by the Wilson package
        basis_map = warsaw_map(evolve_gs(self.init_scale))
        wc_basis: dict[str, dict[str, float]] = {}
        for wc_name in self.wc_names:
            if wc_name not in SMEFIT_TO_WARSAW:
                _logger.warning(
                    f"Wilson coefficient {wc_name} is not in the WCxf translation "
                    "table: treating it as an external coupling, mapped to the null vector."
                )
                wc_basis[wc_name] = {}
                continue

            # 1e-6 is because the Warsaw basis is in GeV^-2
            wc_basis[wc_name] = {
                wc: val * 1e-6 for wc, val in basis_map.to_warsaw(wc_name).items()
            }

        return wc_basis

    def map_to_smefit(
        self,
        wc_final_vals: Mapping[str, complex],
        scale: float,
        origin: str = "RGE running",
    ) -> dict[str, float]:
        """
        Map the Wilson coefficients from the Warsaw basis to the SMEFiT basis.

        Parameters
        ----------
        wc_final_vals : Mapping[str, complex]
            Evolved Warsaw-basis coefficients in GeV^-2, as ``wilson`` returns
            them. Only the real part is used: a non-negligible imaginary part on
            a coefficient the SMEFiT basis reads is warned about, one on any
            other coefficient is dropped with it.
        scale : float
            Scale in GeV the values were evolved to; needed for the ``g_s``-dependent
            coefficient of ``OtG``.
        origin : str
            What was evolved, named, with *scale*, in the warnings logged when
            the evolved point breaks the flavour symmetry of the SMEFiT basis or
            is complex where it reads it. Each warning is logged once per
            *origin*; later scales hitting it again are logged at DEBUG level.

        Returns
        -------
        dict[str, float]
            The non-zero SMEFiT-basis coefficients in TeV^-2, as derived by
            :meth:`smefit.wcxf.WarsawMap.to_smefit`.
        """
        wmap = warsaw_map(evolve_gs(scale))
        point = {wc: val.real for wc, val in wc_final_vals.items()}
        where = f"{origin} to {scale:g} GeV"
        # callers cut values below _SMALL_VALUE_THRESHOLD first: a symmetric pair
        # straddling the cut keeps one component, a residual of about the cut
        atol = 2 * _SMALL_VALUE_THRESHOLD

        if broken := wmap.flavour_breaking(point, atol=atol):
            self._report_once(
                ("breaking", origin), breaking_message(where, broken), "breaking it"
            )

        # With yukawa: full, the CKM phase makes some coefficients complex. Only
        # warn when this hits a coefficient the SMEFiT basis actually uses.
        read = [wc for wc in wmap.warsaw if wc in wc_final_vals]
        size = max((abs(point[wc]) for wc in read), default=0.0)
        if imaginary := {
            wc: wc_final_vals[wc].imag
            for wc in read
            if abs(wc_final_vals[wc].imag) > atol + 1e-3 * size
        }:
            named = ", ".join(f"{wc} ({val:.3g})" for wc, val in imaginary.items())
            self._report_once(
                ("imaginary", origin),
                f"{where} gives imaginary parts to Warsaw coefficients the SMEFiT "
                f"basis reads, in GeV^-2: {named}; only the real parts are mapped back.",
                "giving them",
            )

        smefit_vals = wmap.to_smefit(point, warn=False)
        # 1e6 is to transform from GeV^-2 to TeV^-2
        return {op: 1e6 * val for op, val in smefit_vals.items()}

    def _report_once(self, key: tuple[str, str], message: str, again: str) -> None:
        """Warn *message* the first time *key* is seen, then log it at DEBUG level.

        A dynamic-scale run maps the same running operator at many scales, so
        each issue is warned about once per ``(kind, origin)`` *key*; *again*
        completes "Further scales ... are logged at DEBUG level.".
        """
        if key in self._reported:
            _logger.debug(message)
        else:
            self._reported.add(key)
            _logger.warning(
                f"{message} Further scales {again} are logged at DEBUG level."
            )

    @property
    def all_ops(self) -> tuple[str, ...]:
        """The observable-basis operator names a matrix can have rows for."""
        return ALL_OPS

    def RGEevolve(self, wcs: Mapping[str, float], scale: float) -> dict[str, float]:
        """
        Evolve the Wilson coefficients from the initial scale to the scale of interest.

        Parameters
        ----------
        wcs : Mapping[str, float]
            Values at :attr:`init_scale`, keyed by SMEFiT name. Must cover
            every name in :attr:`RGEbasis`.
        scale : float
            Target scale in GeV.

        Returns
        -------
        dict[str, float]
            Evolved SMEFiT-basis coefficients at *scale*, in TeV^-2.
        """
        wc_wilson = {}
        for op, values in self.RGEbasis.items():
            for key in values:
                if key not in wc_wilson:
                    wc_wilson[key] = values[key] * wcs[op]
                else:
                    wc_wilson[key] += values[key] * wcs[op]

        with _wilson_params(self.yukawa, self.adm_QCD):
            wc_init = wilson.Wilson(
                wc_wilson, scale=self.init_scale, eft="SMEFT", basis="Warsaw"
            )
            wc_init.set_option("smeft_accuracy", self.accuracy)
            wc_final = wc_init.match_run(scale=scale, eft="SMEFT", basis="Warsaw").dict

        # remove small values
        wc_final = {
            key: value
            for key, value in wc_final.items()
            if abs(value) > _SMALL_VALUE_THRESHOLD
        }

        return self.map_to_smefit(wc_final, scale)

    def clone_runner(self, coeff_list: Sequence[str]) -> "RGE":
        """
        Clone the RGE runner with a different coefficient list.

        Parameters
        ----------
        coeff_list: Sequence[str]
            list of Wilson coefficient names to be included in the RGE matrix

        Returns
        -------
        RGE
            cloned RGE runner
        """
        return RGE(
            coeff_list,
            self.init_scale,
            self.accuracy,
            self.adm_QCD,
            self.yukawa,
        )
