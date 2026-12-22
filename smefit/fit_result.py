"""
smefit.fit_result.py

Fit containers shared across fitting routines.

Three classes live here:

- :class:`FitResult`, the bare numerical outcome of a fit — free parameters,
  best-fit point, likelihood, samples — and its ``fit_results.json`` schema.
  This is what the fitting routines return and write.
- :class:`FitResultGroup`, the outcome of fitting each coefficient on its own:
  one :class:`FitResult` per coefficient, each a genuine single-parameter fit
  with its own likelihood and evidence. It writes them aggregated into a
  single summary ``fit_results.json``.
- :class:`Fit`, a fit that already exists on disk: the result it produced —
  a :class:`FitResult`, or a :class:`FitResultGroup` when it was run one
  coefficient at a time — held as an attribute, plus the metadata describing
  how it was run. It is built only by loading, never by a fitting routine, and
  it is what downstream consumers (plotting, reports) work with.

Anything new describing how a fit was run belongs on :class:`Fit`, which is
meant to grow, and as a property derived from the runcard it holds rather than
as a field of its own — see its docstring. The result classes stay the minimal
numerical record and own the ``fit_results.json`` schemas on their own.
"""

import copy
import dataclasses
import json
import logging
import pathlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property, partial
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Tuple,
    TypeAlias,
    Union,
)

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import scipy.optimize
import yaml
from reportengine.configparser import ExplicitNode
from rich import box
from rich.console import Console
from rich.table import Table

from smefit.credible_intervals import (
    _INTERVAL_TYPES,
    Bounds,
    credible_pull,
    pull_is_defined,
)
from smefit.input_manifest import InputManifest
from smefit.pca import PCA
from smefit.plot_utils import select_params
from smefit.priors import build_dist
from smefit.whitening import WhitenTransform

if TYPE_CHECKING:
    from smefit.rge import RGECache

log = logging.getLogger(__name__)


def _load_json(path: str | pathlib.Path) -> Dict[str, Any]:
    """Decode a JSON file, naming it when it will not parse.

    A decoder locates a fault *within* a file but never names the file itself,
    and a fit is read from two of them — so "line 1 column 2" on its own says
    nothing about which one to go and look at. Every reader here goes through
    this, so that reading a fit fails the same way wherever it is read from.

    A missing file raises :class:`FileNotFoundError` untouched: that is not a
    malformed fit, it is an absent one.
    """
    path = pathlib.Path(path)
    try:
        with path.open() as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"'{path}' is not valid JSON: {e}") from e


def _load_yaml(path: str | pathlib.Path) -> Dict[str, Any]:
    """Decode a YAML file, naming it when it will not parse.

    The counterpart of :func:`_load_json`, and it fails the same way. An empty
    file reads as an empty mapping: a runcard that sets nothing is still a
    runcard, and every :class:`Fit` property falls back to its default.
    """
    path = pathlib.Path(path)
    try:
        with path.open() as f:
            return yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"'{path}' is not valid YAML: {e}") from e


# Fit actions are named "run_<fit type>_fit", or "run_individual_<fit
# type>_fits" when the fit is run one coefficient at a time.
_FIT_ACTION_RE = re.compile(
    r"^run_(?P<individual>individual_)?(?P<fit_type>.+?)_fits?$"
)


def _parse_fit_action(action: str) -> Optional[Dict]:
    """What a fit action's name says about the fit, ``None`` for anything else.

    Fit actions are named to a convention that spells out both which sampler
    they run and whether they drive it one coefficient at a time, so the name
    of the action a runcard ran is what says how a fit was produced::

        run_analytic_fit              ->  {"fit_type": "analytic", "is_individual_fit": False}
        run_individual_blackjax_fits  ->  {"fit_type": "blackjax", "is_individual_fit": True}
        report                        ->  None

    The keys name the :class:`Fit` properties they answer, so that what is
    being read stays legible at every hop between here and them, with ``is_``
    marking the one that is a flag.

    A name that matches the convention is looked up in
    :mod:`smefit.fit_actions` as well, so that an action which merely reads
    like a fit is not taken for one.
    """
    from smefit import fit_actions  # imported here: fit_actions imports this module

    match = _FIT_ACTION_RE.match(action)
    if match is None or not callable(getattr(fit_actions, action, None)):
        return None
    return {
        "fit_type": match["fit_type"],
        "is_individual_fit": match["individual"] is not None,
    }


def _runcard_actions(config: Mapping) -> List[str]:
    """The names of the actions a runcard's ``actions_`` list runs.

    Entries come in three shapes, and this reduces them to bare names::

        actions_:
          - run_analytic_fit      # a plain action    ->  "run_analytic_fit"
          - report(main=True)     # with arguments    ->  "report"
          - scan:                 # a namespace, i.e. a mapping of actions
              - plot_chi2         #                   ->  skipped

    Arguments are dropped: they configure an action, they do not change which
    one ran. A namespace entry is a mapping rather than an action itself, so it
    is stepped over and not descended into — an action nested under one is not
    reported here.
    """
    actions = config.get("actions_") or []
    names = []
    for action in actions:
        # nested-namespace entries are mappings, not actions themselves
        if not isinstance(action, str):
            continue
        names.append(action.split("(", 1)[0].strip())
    return names


def _runcard_fit_action(config: Mapping) -> Optional[Dict]:
    """What the fit action a runcard ran says about the fit.

    The first fit action of the list is the one that produced the fit: a
    runcard runs a single fit, whatever else it lists alongside it, which
    ``smefitConfig.parse_actions_`` enforces before anything runs. Everything
    known about how a fit was produced is read from that one name, through
    :func:`_parse_fit_action`.

    None when the runcard runs no fit action at all — a report-only runcard,
    say. Saying so is left to the caller, so that it is said once, when the fit
    is loaded, rather than at every lookup: see :meth:`Fit.from_folder`.
    """
    for action in _runcard_actions(config):
        parsed = _parse_fit_action(action)
        if parsed is not None:
            return parsed
    return None


def _format_prior(spec: Optional[Mapping]) -> str:
    if spec is None:
        return "-"
    if spec.get("dist") == "exact_posterior":
        return "ExactPosterior"
    return str(build_dist(spec))


def _prior_bounds(
    fit_results: Union["FitResult", "FitResultGroup"],
) -> Dict[str, Bounds]:
    """The hard bound each sign-definite coefficient's prior puts at 0.

    Only a prior edge at 0 — ``low: 0`` or ``high: 0`` — is a bound the
    intervals must respect: ``(0, None)`` or ``(None, 0)``. Any other prior
    range only sets the volume sampled. A whitened fit's specs are those of
    the whitened coordinates, not of the physical samples, so such a fit
    contributes no bounds.

    Neither does a Bayesian update: :class:`smefit.priors.ExactPosteriorPrior`
    stores ``{"dist": "exact_posterior", ...}`` as every coefficient's spec,
    not the base prior's, so a coefficient kept sign-definite through an
    update loses its bound at 0 here, and its HDI is estimated as if its
    support were open.
    """
    results = (
        fit_results.results
        if isinstance(fit_results, FitResultGroup)
        else [fit_results]
    )
    bounds: Dict[str, Bounds] = {}
    for result in results:
        if result.whitening_active or not result.prior_specs:
            continue
        for name, spec in result.prior_specs.items():
            if spec.get("low") == 0:
                bounds[name] = (0.0, None)
            elif spec.get("high") == 0:
                bounds[name] = (None, 0.0)
    return bounds


@dataclass
class FitResult:
    """Container for the numerical result of a fit.

    Attributes
    ----------
    free_parameters : list[str]
        Names of free (fitted) parameters, in CoefficientGroup order.
    best_fit_point : dict[str, float]
        Best-fit value for every coefficient (free and derived).
    max_loglikelihood : float
        Maximum log-likelihood value: ``-chi2_best / 2``.
    num_data : int
        Total number of data points used in the fit.
    logz : float or None
        Log evidence (only filled by nested-sampling routines).
    samples : dict[str, jnp.ndarray] or None
        Posterior samples for every coefficient,
        shape ``(n_samples,)`` per entry.
    whitening_transformation : WhitenTransform or None
        Affine unwhitening transform (matrix, shift). Saved when whitening is
        active.
    """

    free_parameters: List[str]
    best_fit_point: Dict[str, float]
    max_loglikelihood: float
    num_data: int
    logz: Optional[float] = None
    samples: Optional[Dict[str, jnp.ndarray]] = None
    prior_specs: Optional[Mapping[str, Mapping[str, Any]]] = None
    whitening_transformation: Optional[WhitenTransform] = None
    whitening_active: bool = False

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------

    @property
    def n_free(self) -> int:
        return len(self.free_parameters)

    @property
    def ndof(self) -> int:
        return self.num_data - self.n_free

    @property
    def chi2_val(self) -> float:
        return float(-2.0 * self.max_loglikelihood)

    @property
    def chi2_ndof(self) -> float:
        return self.chi2_val / self.ndof if self.ndof > 0 else float("nan")

    @property
    def std(self) -> Dict[str, float]:
        """Standard deviation of posterior samples per coefficient."""
        if self.samples is None:
            return {}
        return {name: float(jnp.std(vals)) for name, vals in self.samples.items()}

    def posterior_array(self, names: Optional[List[str]] = None) -> jnp.ndarray:
        """The posterior samples of *names* as one array, a column each.

        Parameters
        ----------
        names : list[str], optional
            Coefficients to gather; defaults to :attr:`free_parameters`. Order
            them as the consumer expects, e.g. a runcard's
            ``coefficients.free_names`` for its ``forward_map``.

        Returns
        -------
        jnp.ndarray, shape (n_samples, len(names))
            One row per posterior sample, so a row is a point in coefficient
            space.

        Raises
        ------
        ValueError
            If the fit stored no posterior samples, or none for any of *names*.
        """
        if self.samples is None:
            raise ValueError("This fit stored no posterior samples.")
        names = self.free_parameters if names is None else names
        missing = [name for name in names if name not in self.samples]
        if missing:
            raise ValueError(f"This fit has no posterior samples for {missing}.")
        return jnp.stack([jnp.asarray(self.samples[name]) for name in names], axis=1)

    @property
    def correlations(self) -> pd.DataFrame:
        """Pearson correlations of the posterior samples, as a square frame.

        Free parameters only, in :attr:`free_parameters` order: a derived
        coefficient is a function of them, so its correlations carry nothing the
        free ones do not already.

        A parameter whose samples never moved has no correlation with anything,
        and gets a row and a column of ``nan`` rather than an error — a fit that
        left one parameter unexplored is still worth looking at.
        """
        posterior = self.posterior_array().T
        return pd.DataFrame(
            # A single free parameter correlates only with itself, and corrcoef
            # returns that as a scalar rather than as the 1x1 matrix it is.
            jnp.atleast_2d(jnp.corrcoef(posterior)),
            index=self.free_parameters,
            columns=self.free_parameters,
        )

    @property
    def bic(self) -> float:
        """Bayesian Information Criterion."""
        return float(self.n_free * jnp.log(self.num_data) - 2 * self.max_loglikelihood)

    @property
    def aic(self) -> float:
        """Akaike Information Criterion."""
        return float(2 * self.n_free - 2 * self.max_loglikelihood)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def print_summary(self) -> None:
        """Print a coloured summary table using ``rich``."""
        console = Console()
        unc = self.std

        # --- header panel ---
        console.rule("[bold cyan]Fit Result[/bold cyan]")
        console.print(f"  [bold]n_data[/bold]   = {self.num_data}")
        console.print(f"  [bold]n_free[/bold]   = {self.n_free}")
        console.print(f"  [bold]ndof[/bold]     = {self.ndof}")
        console.print(f"  [bold]chi2[/bold]     = [yellow]{self.chi2_val:.4f}[/yellow]")
        console.print(
            f"  [bold]chi2/dof[/bold] = [{'green' if self.chi2_ndof < 2 else 'red'}]"
            f"{self.chi2_ndof:.4f}[/]"
        )
        if self.logz is not None:
            console.print(f"  [bold]log Z[/bold]    = [cyan]{self.logz:.4f}[/cyan]")

        # --- coefficient table ---
        table = Table(
            box=box.SIMPLE_HEAVY, show_header=True, header_style="bold magenta"
        )
        table.add_column("Coefficient", style="cyan", no_wrap=True)
        table.add_column("Best fit", justify="right")
        table.add_column("Std", justify="right")
        table.add_column("Type", justify="center", style="dim")
        show_prior = bool(self.prior_specs)
        if show_prior:
            prior_col = "Prior (whitened)" if self.whitening_active else "Prior"
            table.add_column(prior_col, justify="left", style="dim")

        for name, val in self.best_fit_point.items():
            u = unc.get(name, float("nan"))
            kind = "free" if name in self.free_parameters else "derived"
            row = [name, f"{val:.6f}", f"{u:.6f}", kind]
            if show_prior and self.prior_specs is not None:
                row.append(_format_prior(self.prior_specs.get(name)))
            table.add_row(*row)

        console.print(table)
        console.rule(style="dim")

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def write(self, output_path: str | pathlib.Path) -> None:
        """Serialise this result to JSON and write it to *output_path*."""
        output_path = pathlib.Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        unc = self.std
        payload = {
            "free_parameters": self.free_parameters,
            "num_data": self.num_data,
            "n_free": self.n_free,
            "ndof": self.ndof,
            "max_loglikelihood": self.max_loglikelihood,
            "chi2": self.chi2_val,
            "chi2_ndof": self.chi2_ndof,
            "logz": self.logz,
            "best_fit_point": self.best_fit_point,
            "std": unc,
            "bic": self.bic,
            "aic": self.aic,
            "samples": (
                {name: vals.tolist() for name, vals in self.samples.items()}
                if self.samples is not None
                else None
            ),
            "prior_specs": self.prior_specs,
            "whitening_transformation": (
                self.whitening_transformation.to_dict()
                if self.whitening_transformation is not None
                else None
            ),
            "whitening_active": self.whitening_active,
        }

        out_file = output_path / "fit_results.json"
        with out_file.open("w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def from_json(cls, path: str | pathlib.Path) -> "FitResult":
        """Load a FitResult from a directory containing fit_results.json."""
        return cls.from_payload(_load_json(pathlib.Path(path) / "fit_results.json"))

    @classmethod
    def from_payload(cls, d: Mapping) -> "FitResult":
        """Rebuild a FitResult from a decoded ``fit_results.json`` payload.

        Split out of :meth:`from_json` so that a reader which has already
        inspected the payload — :meth:`Fit.from_folder` — can hand it straight
        over instead of decoding the file twice.
        """
        free_parameters = d["free_parameters"]
        samples = (
            {name: jnp.array(vals) for name, vals in d["samples"].items()}
            if d.get("samples")
            else None
        )
        whitening_transformation = (
            WhitenTransform.from_dict(d["whitening_transformation"])
            if d.get("whitening_transformation")
            else None
        )
        return cls(
            free_parameters=free_parameters,
            best_fit_point=d["best_fit_point"],
            max_loglikelihood=d["max_loglikelihood"],
            num_data=d["num_data"],
            logz=d.get("logz"),
            samples=samples,
            prior_specs=d.get("prior_specs"),
            whitening_transformation=whitening_transformation,
            whitening_active=d.get("whitening_active", False),
        )


class FitResultGroup:
    """A collection of FitResult objects from individual parameter fits.

    Attributes
    ----------
    results : list[FitResult]
        One per individual fit, each with a single free coefficient.
    free_parameters : list[str]
        The coefficients fitted, in the order they were fitted.
    best_fit_point : dict[str, float]
        The best fit of each coefficient, from its own individual fit. Not a
        point of the joint space: each value minimises a different chi2.
    samples : dict[str, jnp.ndarray] or None
        Posterior samples per coefficient, from its own individual fit.
        ``None`` when no individual fit kept any, as for :class:`FitResult`.
    """

    def __init__(self, results: Sequence[FitResult]) -> None:
        self.results = list(results)
        self.free_parameters: List[str] = [
            result.free_parameters[0] for result in results
        ]
        self.best_fit_point: Dict[str, float] = {
            name: result.best_fit_point[name]
            for name, result in zip(self.free_parameters, results)
        }
        samples = {}
        for name, result in zip(self.free_parameters, results):
            if result.samples is not None and name in result.samples:
                samples[name] = result.samples[name]
        self.samples: Optional[Dict[str, jnp.ndarray]] = samples or None

    def print_summary(self) -> None:
        """Print a combined summary table with one row per fit."""
        console = Console()
        console.rule("[bold cyan]Individual Parameter Fits[/bold cyan]")

        table = Table(
            box=box.SIMPLE_HEAVY, show_header=True, header_style="bold magenta"
        )
        show_prior = any(r.prior_specs for r in self.results)
        table.add_column("Coefficient", style="cyan", no_wrap=True)
        table.add_column("Best fit", justify="right")
        table.add_column("Std", justify="right")
        table.add_column("chi2", justify="right")
        table.add_column("chi2/dof", justify="right")
        if show_prior:
            table.add_column("Prior", justify="left", style="dim")

        for result in self.results:
            name = result.free_parameters[0]
            val = result.best_fit_point.get(name, float("nan"))
            std = result.std.get(name, float("nan"))
            row = [
                name,
                f"{val:.6f}",
                f"{std:.6f}",
                f"{result.chi2_val:.4f}",
                f"{result.chi2_ndof:.4f}",
            ]
            if show_prior:
                spec = result.prior_specs.get(name) if result.prior_specs else None
                row.append(_format_prior(spec))
            table.add_row(*row)

        console.print(table)
        console.rule(style="dim")

    def write(self, output_path: str | pathlib.Path) -> None:
        """Write a combined fit_results.json aggregating all individual fits."""
        output_path = pathlib.Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        free_parameters = [r.free_parameters[0] for r in self.results]
        num_data = self.results[0].num_data if self.results else 0

        merged_best_fit: Dict[str, float] = {}
        merged_std: Dict[str, float] = {}
        merged_samples: Dict[str, list] = {}
        chi2_per_coeff: Dict[str, float] = {}
        chi2_ndof_per_coeff: Dict[str, float] = {}
        ndof_per_coeff: Dict[str, int] = {}
        bic_per_coeff: Dict[str, float] = {}
        aic_per_coeff: Dict[str, float] = {}
        logz_per_coeff: Dict[str, Optional[float]] = {}
        prior_specs: Dict = {}

        for result in self.results:
            name = result.free_parameters[0]
            merged_best_fit[name] = result.best_fit_point[name]
            merged_std[name] = result.std.get(name, float("nan"))
            chi2_per_coeff[name] = result.chi2_val
            chi2_ndof_per_coeff[name] = result.chi2_ndof
            ndof_per_coeff[name] = result.ndof
            bic_per_coeff[name] = result.bic
            aic_per_coeff[name] = result.aic
            logz_per_coeff[name] = result.logz
            if result.samples is not None and name in result.samples:
                vals = result.samples[name]
                merged_samples[name] = (
                    vals.tolist() if hasattr(vals, "tolist") else list(vals)
                )
            if result.prior_specs:
                prior_specs.update(result.prior_specs)

        payload = {
            "free_parameters": free_parameters,
            "num_data": num_data,
            "n_free": len(free_parameters),
            "best_fit_point": merged_best_fit,
            "std": merged_std,
            "chi2": chi2_per_coeff,
            "chi2_ndof": chi2_ndof_per_coeff,
            "ndof": ndof_per_coeff,
            "bic": bic_per_coeff,
            "aic": aic_per_coeff,
            "logz": logz_per_coeff,
            "samples": merged_samples if merged_samples else None,
            "prior_specs": prior_specs if prior_specs else None,
            "whitening_active": (
                self.results[0].whitening_active if self.results else False
            ),
        }

        out_file = output_path / "fit_results.json"
        with out_file.open("w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def from_payload(cls, d: Mapping) -> "FitResultGroup":
        """Rebuild the group a summary payload was aggregated from.

        The counterpart of :meth:`write`, and the reader of the schema
        that method owns — so the two stay side by side, as
        :meth:`FitResult.write` and :meth:`FitResult.from_payload` do.

        :meth:`write` records per coefficient everything a
        :class:`FitResult` needs, so each coefficient's slice of the summary is
        itself a single-fit payload and is read back through
        :meth:`FitResult.from_payload` — the one place that knows that schema.
        """
        chi2 = d.get("chi2") or {}
        logz = d.get("logz") or {}
        samples = d.get("samples") or {}
        prior_specs = d.get("prior_specs") or {}

        results = []
        for name in d["free_parameters"]:
            spec = prior_specs.get(name)
            results.append(
                FitResult.from_payload(
                    {
                        "free_parameters": [name],
                        "best_fit_point": {name: d["best_fit_point"][name]},
                        # the likelihood of this coefficient's own fit
                        "max_loglikelihood": -0.5 * float(chi2[name]),
                        "num_data": d["num_data"],
                        "logz": logz.get(name),
                        "samples": {name: samples[name]} if name in samples else None,
                        "prior_specs": {name: spec} if spec is not None else None,
                        "whitening_active": d.get("whitening_active", False),
                    }
                )
            )
        return cls(results)


# How a fit's 2D posterior contours can be drawn, the values of the
# ``contours`` key of its ``fits`` entry: kernel density contours (the
# default) or Gaussian ellipses from the samples' covariance.
CONTOUR_STYLES = ("kde", "gaussian")


@dataclass
class Fit:
    """A fit that exists on disk: what it produced, and how it was run.

    A ``Fit`` is built only by loading — :meth:`from_folder` — never by a fitting
    routine, which returns the bare :class:`FitResult` it computed and knows
    nothing of the directory it will be written to. This is the class to extend
    when a fit needs to carry something new about itself; ``FitResult`` stays
    the numerical record.

    How the fit was configured is held as the whole runcard it was run with
    (:attr:`fit_runcard`), never copied out key by key into fields of its own.
    Everything derived from it — :attr:`use_quad`, :attr:`fit_type`, … — is a
    property computed on demand, so a consumer that needs something new about a
    fit gets a new property here and no signature anywhere changes. Reach for
    :meth:`setting` for a runcard key that has no property yet.

    None of this is serialised: a fit's numbers live in ``fit_results.json``,
    while how it was configured is read back from ``input/runcard.yaml`` in the
    fit directory, the authoritative record of that. Files the fit wrote
    alongside those two — its RGE matrices, :attr:`rge_cache` — are found
    through :attr:`path`.

    Whatever the fit was *computed from* (its ``eft_model``, ``chi2``, …) is
    not held here at all: it is rebuilt by reportengine from
    :meth:`rebuild_runcard`, so ``Fit`` never grows a second copy of the
    config logic.

    Attributes
    ----------
    fit_results : FitResult or FitResultGroup
        The numbers the fit produced — best-fit point, likelihood, samples. A
        :class:`FitResultGroup` when the fit was run one coefficient at a time
        (:attr:`individual_fit`): there is no joint likelihood to hold then,
        only the single-parameter result of every coefficient.
    fit_name : str
        Identity of the fit: the name of the directory it was loaded from,
        which is what users refer to it by.
    label : str or None
        Legend label, from the ``label`` key of the fit's ``fits`` entry. It is
        used verbatim, so it may be raw LaTeX; when unset, consumers fall back
        to ``fit_name``. How the fit is presented in a given plot, not a
        property of the fit itself, so it comes from the runcard that loads the
        fit rather than from the fit directory.
    contours : str
        How this fit's 2D posterior contours are drawn, one of
        :data:`CONTOUR_STYLES`: ``"kde"`` (the default) or ``"gaussian"``
        ellipses, from the ``contours`` key of its ``fits`` entry.
        Presentation, like :attr:`label`, so it comes from the runcard that
        loads the fit.
    fit_runcard : dict
        The runcard the fit was run with, read from ``input/runcard.yaml``.
        :meth:`from_folder` requires it: a fit whose configuration is unknown
        cannot be loaded. It defaults to empty only for a ``Fit`` built by
        hand, in which case every property below falls back to its default.
    path : pathlib.Path or None
        The fit directory it was loaded from. None only for a ``Fit`` built by
        hand, which then has no files of its own: :attr:`rge_cache` is None.
    """

    fit_results: Union[FitResult, FitResultGroup]
    fit_name: str
    label: Optional[str] = None
    contours: str = "kde"
    fit_runcard: Dict = field(default_factory=dict)
    path: Optional[pathlib.Path] = None
    # (confidence_level, interval_type, coefficient) -> the pieces of its region,
    # filled by confidence_bounds
    _bounds_cache: Dict[Tuple[float, str, str], List[Tuple[float, float]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __str__(self) -> str:
        """The fit's name — not cosmetic, it ends up in file names.

        reportengine names the output of a provider run once per fit after the
        namespace element it was run for, and it does so by calling ``str`` on
        it (``spec_to_nice_name``, ``reportengine/formattingtools.py``). Without
        this, the dataclass repr is used, is over the length reportengine
        tolerates, and every per-fit figure and table falls back to being named
        ``fits0``, ``fits1``, … instead of after the fit it belongs to.
        """
        return self.fit_name

    @property
    def plot_label(self) -> str:
        """How to name this fit inside a plot.

        The runcard's :attr:`label` where it gave one, and the fit's name
        otherwise, so a plot always says which fit it is drawn from. Distinct
        from :meth:`__str__`, which names *files* and so has to stay the plain
        fit name: a label is presentation and may be raw LaTeX.
        """
        return self.label or self.fit_name

    # ------------------------------------------------------------------
    # How the fit was configured — derived from the runcard
    # ------------------------------------------------------------------

    def setting(self, key: str, default: Any = None) -> Any:
        """The value of a runcard key, or *default* when it is not set.

        The escape hatch for a setting that has no property of its own (yet):
        it keeps consumers from reaching into :attr:`fit_runcard` directly, so
        that giving the key a property later changes nothing for them.
        """
        return self.fit_runcard.get(key, default)

    @property
    def fixed_coefficients(self) -> List[str]:
        """The coefficients the fit held at a constant ``value``.

        Their posterior samples are that constant repeated, unlike those of an
        ``expr``-constrained coefficient, which carry a distribution derived
        from the free ones.
        """
        coefficients = self.setting("coefficients") or {}
        return [
            name
            for name, spec in coefficients.items()
            if not spec.get("free", True) and spec.get("value") is not None
        ]

    @property
    def use_quad(self) -> bool:
        """Whether the fit included quadratic EFT corrections.

        Downstream consumers need it after the run: it is what says whether the
        posterior can be expected to be Gaussian.
        """
        return bool(self.setting("use_quad", False))

    @property
    def fit_type(self) -> Optional[str]:
        """Which routine produced the fit.

        ``analytic``, ``hessian``, ``ultranest`` or ``blackjax``, from the fit
        action the runcard ran. None when it runs no fit action at all.
        """
        return self._fit_action["fit_type"]

    @property
    def individual_fit(self) -> bool:
        """True for the summary of one-at-a-time individual fits.

        That is, when the runcard ran a ``run_individual_*_fits`` action — the
        only thing that says so. Every coefficient was then fitted with the
        others held at their baseline, so the samples are independent 1D
        posteriors rather than a joint one — see :class:`FitResultGroup`.
        """
        return self._fit_action["is_individual_fit"]

    @cached_property
    def rge_cache(self) -> Optional["RGECache"]:
        """The RGE matrices the fit wrote, or None when it has none.

        A fit run with an ``rge:`` block writes the matrices it computed to its
        directory, keyed by scale (see :class:`smefit.rge.RGECache`). Loaded on
        first use and kept: a report that only plots never pays for it.

        For code that needs the matrices themselves. Rebuilding the fit does
        not go through it: :meth:`rebuild_runcard` hands the file on instead.
        External likelihoods are not covered — they save their own matrices,
        if at all, wherever their entry says.

        Raises
        ------
        ValueError
            If the fit's ``rge_matrix.pkl`` is not a valid RGE matrix cache.
        """
        # imported here: smefit.rge monkey-patches wilson on import, which
        # loading a fit for a plot has no reason to pay for
        from smefit.rge import RGECache

        rge_file = self._rge_matrix_file
        return RGECache.load(rge_file) if rge_file is not None else None

    @property
    def _rge_matrix_file(self) -> Optional[pathlib.Path]:
        """The ``rge_matrix.pkl`` in the fit directory, None when there is none."""
        from smefit.rge import RGEMatrix

        if self.path is None:
            return None
        rge_file = self.path / RGEMatrix.FILENAME
        return rge_file if rge_file.exists() else None

    # ------------------------------------------------------------------
    # Rebuilding what the fit was computed from
    # ------------------------------------------------------------------

    def rebuild_runcard(self, allow_changed_inputs: bool = False) -> Dict:
        """The runcard to rebuild this fit's resources from, through the API.

        Anything the fit was computed from — its ``chi2``, ``eft_model``,
        ``theory``, prior — is rebuilt by reportengine from the runcard the fit
        ran with, never by ``Fit`` itself::

            from smefit.api import smefitAPI

            model = smefitAPI.eft_model(**fit.rebuild_runcard())

        That runcard, with the fit's own ``rge_matrix.pkl`` as its
        ``rge.rg_matrix`` when it has one: every scale is then found in it, so
        the full per-data-point RGE matrix comes back without any running.
        Whatever ``rg_matrix`` the fit's runcard named is overridden, as the
        fit's own matrices are the ones it ran with. External likelihoods are
        rebuilt as their entries say, being opaque to smefit.

        The one place a fit is rebuilt from, so that anything every rebuild
        must do happens here. A deep copy: :attr:`fit_runcard` is the record of
        how the fit was run and stays untouched, also by the parsers that write
        into the dicts they are given. Rebuilding needs the fit's database (data, theory,
        external likelihood modules) present locally, under the prefix paths
        its runcard names.

        Those inputs are checked against the fit's ``input/manifest.json``
        (:class:`smefit.input_manifest.InputManifest`). An input file whose
        content changed since the fit ran means the rebuilt likelihood is not
        the fit's, so it raises unless ``allow_changed_inputs`` is set, in
        which case it is only warned about. A missing input file and a
        different smefit are always only warned about. A fit with no manifest
        is not checked.

        Raises
        ------
        ValueError
            If an input file changed since the fit ran and
            ``allow_changed_inputs`` is False.
        """
        runcard = copy.deepcopy(self.fit_runcard)
        rge_file = self._rge_matrix_file
        if runcard.get("rge") and rge_file is not None:
            log.info("Reusing the RGE matrix of '%s' from %s.", self.fit_name, rge_file)
            runcard["rge"]["rg_matrix"] = str(rge_file)
        self._check_input_manifest(runcard, allow_changed_inputs)
        return runcard

    def _check_input_manifest(
        self, runcard: Mapping, allow_changed_inputs: bool
    ) -> None:
        """Check the input files *runcard* names against the fit's manifest."""
        recorded = InputManifest.load(self.path) if self.path is not None else None
        if recorded is None:
            log.info(
                "'%s' has no input manifest: a rebuild cannot be checked against "
                "the inputs it ran with.",
                self.fit_name,
            )
            return

        changed, notes = recorded.differences(InputManifest.from_runcard(runcard))
        lines = "\n  ".join(changed + notes)
        if changed and not allow_changed_inputs:
            raise ValueError(
                f"Rebuilding '{self.fit_name}' would not reproduce the inputs it "
                f"ran with:\n  {lines}\nRestore those files (the database commit "
                "the fit ran with is in its input/manifest.json), or rerun the fit "
                "on the current ones."
            )
        if lines:
            log.warning(
                "Rebuilding '%s' from inputs that differ from those it ran with:\n  %s",
                self.fit_name,
                lines,
            )

    def pulls(
        self, pull_type: str, params: Sequence[str] | str | None = None
    ) -> Dict[str, Optional[Tuple[float, bool]]]:
        """How many standard deviations each coefficient lies from zero.

        One quantity, several ways of measuring it: ``pull_type`` is a key of
        :data:`_PULL_TYPES`, and each type documents which fits it applies to:
        ``likelihood_ratio`` compares the likelihood at zero and at the best
        fit (:meth:`_likelihood_ratio_pulls`), ``eti`` and ``hdi`` locate zero
        in the marginal posterior (:meth:`_marginal_pulls`). A pull is signed,
        negative when the coefficient lies below zero.

        Parameters
        ----------
        pull_type : str
            A key of :data:`_PULL_TYPES`, e.g. ``"likelihood_ratio"``.
        params : list of str or str, optional
            These coefficients, in this order, as ``params_to_plot`` selects
            them. Every coefficient the pull type applies to by default.

        Returns
        -------
        dict of str to (float, bool) or None
            Per coefficient, the signed pull and whether it only bounds the
            true one: the true pull is at least as far from zero. None for a
            coefficient that has no pull of this type; it keeps its place in
            the order.

        Raises
        ------
        ValueError
            For an unknown ``pull_type``, or a fit the type cannot be computed
            for.
        """
        if pull_type not in _PULL_TYPES:
            raise ValueError(
                f"Unknown pull_type {pull_type!r}; expected one of "
                f"{sorted(_PULL_TYPES)}."
            )
        return _PULL_TYPES[pull_type].compute(self, params)

    def _likelihood_ratio_pulls(
        self, params: Sequence[str] | str | None
    ) -> Dict[str, Optional[Tuple[float, bool]]]:
        r"""The ``likelihood_ratio`` pull type:
        :math:`\mathrm{sign}(\hat c_i)\sqrt{\chi^2(0) - \chi^2_{\min}}`.

        Each comparison uses the one-parameter likelihood that fitted the
        coefficient, so it applies to a saved set of individual fits or a fit
        with one free coefficient. The pull is therefore that of a model in
        which only this coefficient is switched on, every other one held at
        its fixed value. For a joint fit with several free coefficients the
        stored best fit alone does not give a separate likelihood improvement
        per coefficient. The likelihood is rebuilt from the fit's input files;
        no posterior samples are needed.

        Reading :math:`\sqrt{\Delta\chi^2}` as Gaussian standard deviations
        is exact when :math:`\chi^2` is quadratic in the coefficient, as it is
        with linear EFT corrections (RGE running included, since it is linear
        too) and Gaussian external likelihoods. With ``use_quad`` it is not,
        and the conversion, the asymptotic one-degree-of-freedom one, is only
        approximate.

        :math:`\chi^2_{\min}` is the minimum of the rebuilt likelihood, not its
        value at the stored best fit: a sampler stores its best *sample*, which
        sits above the minimum by an amount of the order of the sampling noise.
        Near a minimum at zero that alone would put zero below the stored best
        fit. The minimum is searched from both the stored best fit and zero,
        within the coefficient's support when its prior stops at zero, so
        :math:`\chi^2_{\min} \le \chi^2(0)` and the pull is never imaginary. A
        warning says when the minimum lies more than
        ``_BEST_FIT_CHI2_TOLERANCE`` below the stored best fit, as it does when
        the stored point is not at the minimum the sampler should have found.

        :math:`\hat c_i` is where the minimum lies, so the sign follows the
        minimum the pull is measured from, not the stored point.

        The null sets the coefficient to zero, including when its starting
        value was nonzero. Fixed values and expression constraints apply
        throughout. The pull is never a bound only.
        """
        from smefit.api import smefitAPI

        result = self.fit_results
        if isinstance(result, FitResult) and result.n_free != 1:
            raise ValueError(
                f"Fit '{self.fit_name}' has {result.n_free} jointly fitted "
                "coefficients. Likelihood-ratio pulls require one-parameter fits."
            )
        if self.setting("bayesian_update") is not None:
            raise ValueError(
                f"Fit '{self.fit_name}' is a Bayesian update, so its pulls cannot be "
                "computed. A pull compares chi2 at zero and at the best fit of the "
                "same likelihood. The best fit of this update was set by the old and "
                "new data, but the reconstructed chi2 only contains the new data."
            )
        names = select_params(result.free_parameters, params, context=self.fit_name)
        if not names:
            raise ValueError(f"Fit '{self.fit_name}' has no free coefficients.")
        runcard = self.rebuild_runcard()
        configured_names = smefitAPI.coefficients(**runcard).free_names
        if set(result.free_parameters) != set(configured_names):
            raise ValueError(
                f"Fit '{self.fit_name}' stores free coefficients {result.free_parameters}, "
                f"but its likelihood uses {configured_names}. Likelihood-ratio pulls "
                "require coefficients in the fitted basis."
            )
        if isinstance(result, FitResultGroup):
            # One likelihood per free coefficient, in the configured order. They
            # share the data and covariance, so building those not asked for is
            # cheap.
            individual_chi2s = dict(
                zip(
                    configured_names, smefitAPI.individual_chi2s(**runcard), strict=True
                )
            )
            likelihoods = [individual_chi2s[name] for name in names]
        else:
            likelihoods = [smefitAPI.chi2(**runcard)]

        prior_bounds = _prior_bounds(result)
        pulls: Dict[str, Optional[Tuple[float, bool]]] = {}
        for name, chi2 in zip(names, likelihoods, strict=True):
            best_value = result.best_fit_point[name]
            if not np.isfinite(best_value):
                raise ValueError(
                    f"Fit '{self.fit_name}' has a non-finite best-fit value for "
                    f"'{name}'."
                )
            at_zero, at_best, (minimum, location) = _chi2_at_zero_best_and_minimum(
                chi2, best_value, prior_bounds.get(name)
            )
            if not (np.isfinite(at_zero) and np.isfinite(at_best)):
                raise ValueError(
                    f"Fit '{self.fit_name}' has a non-finite chi2 for '{name}' at "
                    "zero or at the best fit."
                )
            if at_best - minimum > _BEST_FIT_CHI2_TOLERANCE:
                log.warning(
                    "For '%s' in fit '%s', chi2 at the stored best fit (%g) lies "
                    "%g above the minimum of its likelihood (%g): the pull is "
                    "taken from the minimum.",
                    name,
                    self.fit_name,
                    at_best,
                    at_best - minimum,
                    minimum,
                )
            # + 0.0 turns the -0.0 of a minimum at zero into 0.0
            pull = float(np.sign(location) * np.sqrt(at_zero - minimum)) + 0.0
            pulls[name] = (pull, False)
        return pulls

    def _marginal_pulls(
        self, params: Sequence[str] | str | None, interval_type: str
    ) -> Dict[str, Optional[Tuple[float, bool]]]:
        """The ``eti`` and ``hdi`` pull types: how far zero lies in the
        marginal posterior of each coefficient.

        Each pull is read off the coefficient's 1D posterior, every other
        coefficient integrated out, by
        :func:`smefit.credible_intervals.credible_pull`: the Gaussian standard
        deviations at whose level the edge of the credible region of type
        ``interval_type`` reaches zero, negative when most of the posterior
        lies below zero. It needs only the stored samples, so it applies to
        any fit that kept them, a global fit or a Bayesian update included, and
        it agrees with the regions :meth:`confidence_bounds` gives. Nothing is
        rebuilt.

        A coefficient whose prior stops at zero has no ETI pull: zero is the
        lowest value its posterior can take, outside every equal-tailed
        interval whatever the posterior
        (:func:`smefit.credible_intervals.pull_is_defined`). Its HDI pull is
        zero when the posterior is largest at zero.

        A pull beyond what the samples resolve only bounds the true one.

        Parameters
        ----------
        params : list of str or str or None
            These coefficients, in this order, as ``params_to_plot`` selects
            them. Every coefficient with samples when None.
        interval_type : str
            ``"eti"`` or ``"hdi"``, as for :meth:`confidence_bounds`.
        """
        if not self.fit_results.samples:
            raise ValueError(
                f"The fit '{self.fit_name}' stored no posterior samples, so it "
                f"has no {interval_type} pulls."
            )
        names = select_params(self.bounded_parameters, params, context=self.fit_name)
        prior_bounds = _prior_bounds(self.fit_results)
        samples = self.fit_results.samples
        pulls: Dict[str, Optional[Tuple[float, bool]]] = {}
        for name in names:
            bounds = prior_bounds.get(name)
            if pull_is_defined(interval_type, bounds):
                values = np.asarray(samples[name], dtype=float)
                pulls[name] = credible_pull(values, interval_type, bounds)
            else:
                pulls[name] = None
        refused = [name for name, pull in pulls.items() if pull is None]
        if refused:
            log.warning(
                "No %s pull in fit '%s' for %s: the prior stops at zero, so "
                "zero is outside every %s interval whatever the posterior. "
                "Their hdi pulls are defined.",
                interval_type,
                self.fit_name,
                ", ".join(refused),
                interval_type,
            )
        return pulls

    @cached_property
    def _fit_action(self) -> Dict:
        """What the fit action the runcard ran says about this fit.

        Keyed by the property that answers it, so that a property is one
        lookup. Cached: :attr:`fit_type` and :attr:`individual_fit` are two
        halves of the same answer. A runcard that ran no fit action leaves both
        at their default; :meth:`from_folder` is what reports that.
        """
        return _runcard_fit_action(self.fit_runcard) or {
            "fit_type": None,
            "is_individual_fit": False,
        }

    # ------------------------------------------------------------------
    # What the fit constrained — derived from the posterior samples
    # ------------------------------------------------------------------

    @property
    def bounded_parameters(self) -> List[str]:
        """The free coefficients :meth:`confidence_bounds` can bound: those
        with posterior samples, in the fit's order."""
        samples = self.fit_results.samples or {}
        return [name for name in self.fit_results.free_parameters if name in samples]

    def confidence_bounds(
        self,
        confidence_level: float,
        interval_type: str = "eti",
        params: Optional[List[str]] = None,
    ) -> Dict[str, List[Tuple[float, float]]]:
        """The ``confidence_level`` percent bounds of every free coefficient.

        Parameters
        ----------
        confidence_level : float
            In percent: 95, not 0.95.
        interval_type : str, optional
            How the interval is chosen among those holding
            ``confidence_level`` percent of the posterior: ``"eti"``
            (equal-tailed), the default, or ``"hdi"`` (highest-density,
            see :func:`smefit.credible_intervals.highest_density_interval`).
        params : list of str, optional
            Bound only these coefficients, skipping the cost of the others —
            an HDI is a KDE per coefficient. Names the fit does not bound are
            ignored. Every coefficient by default.

        Returns
        -------
        dict of str to list of (float, float)
            Per free coefficient, in the fit's order, the pieces
            ``[(low, high), ...]`` of the credible region, in increasing order.
            Multimodal fits can have several intervals for a single
            coefficient. Coefficients with no samples are left out.

        Notes
        -----
        Cached per level, interval type and coefficient, so a report drawing
        the same bounds in a plot, a comparison plot and a table computes each
        once. The cache assumes the samples do not change after loading.
        """
        if not 1.0 <= confidence_level < 100.0:
            raise ValueError(
                f"confidence_level is a percentage between 1 and 100, got "
                f"{confidence_level}. Write 95, not 0.95."
            )
        if interval_type not in _INTERVAL_TYPES:
            raise ValueError(
                f"Unknown interval_type {interval_type!r}; expected one of "
                f"{sorted(_INTERVAL_TYPES)}."
            )
        interval = _INTERVAL_TYPES[interval_type]

        samples = self.fit_results.samples
        if not samples:
            raise ValueError(
                f"The fit '{self.fit_name}' stored no posterior samples, so it "
                "has no bounds to report."
            )

        names = self.bounded_parameters
        if params is not None:
            wanted = set(params)
            names = [name for name in names if name in wanted]
        level = float(confidence_level)  # 95 and 95.0 share an entry
        missing = [
            name
            for name in names
            if (level, interval_type, name) not in self._bounds_cache
        ]
        if missing:
            prior_bounds = _prior_bounds(self.fit_results)
            for name in missing:
                values = np.asarray(samples[name], dtype=float)
                self._bounds_cache[(level, interval_type, name)] = interval(
                    values, level, prior_bounds.get(name)
                )
        # a copy per call, so a caller editing the result cannot corrupt the cache
        return {
            name: list(self._bounds_cache[(level, interval_type, name)])
            for name in names
        }

    def in_pca_basis(self, pca: "PCA") -> "Fit":
        """This fit, with its posterior expressed in the principal components of *pca*.

        Only the free coefficients are rotated; the samples of the
        ``expr``-constrained ones are dropped, as they are not coordinates of
        the space *pca* spans. The prior specs are dropped as well: a prior on
        the coefficients bounds no single principal component, so none can cut
        a PC interval. Everything describing how the fit was run, and its
        likelihood numbers, are kept.

        Parameters
        ----------
        pca : smefit.pca.PCA
            Decomposition of a Fisher matrix over exactly this fit's free
            coefficients, in any order.
        """
        result = self.fit_results
        if isinstance(result, FitResultGroup):
            raise ValueError(
                f"Fit '{self.fit_name}' was run one coefficient at a time, so its "
                "coefficients were never sampled together and there is no joint "
                "posterior to rotate into the PCA basis."
            )
        if not result.samples:
            raise ValueError(
                f"The fit '{self.fit_name}' stored no posterior samples, so it has "
                "no posterior to rotate into the PCA basis."
            )
        if set(pca.coeff_names) != set(result.free_parameters):
            raise ValueError(
                f"The PCA is over {sorted(pca.coeff_names)}, but the free "
                f"coefficients of '{self.fit_name}' are "
                f"{sorted(result.free_parameters)}: the posterior can only be "
                "rotated by a PCA of the same coefficients."
            )

        # The PCA matches coefficients by name, so their order here is free.
        posterior = pca.rotate_points(
            pd.DataFrame(
                {name: np.asarray(result.samples[name]) for name in pca.coeff_names}
            )
        )
        best = pca.rotate_points(pd.DataFrame([result.best_fit_point])).iloc[0]

        pca_result = FitResult(
            free_parameters=pca.component_names,
            best_fit_point={name: float(value) for name, value in best.items()},
            max_loglikelihood=result.max_loglikelihood,
            num_data=result.num_data,
            logz=result.logz,
            samples={
                name: jnp.asarray(column.to_numpy())
                for name, column in posterior.items()
            },
        )
        return dataclasses.replace(self, fit_results=pca_result)

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    @classmethod
    def from_folder(
        cls,
        path: str | pathlib.Path,
        label: Optional[str] = None,
        contours: str = "kde",
    ) -> "Fit":
        """Load a Fit from a fit directory.

        The posterior samples are read from ``fit_results.json``
        and how the fit was run from ``input/runcard.yaml``.

        ``label`` and ``contours`` are how the caller chooses to present the
        fit; the directory knows nothing about them, so they are the metadata
        passed in rather than read back.

        Raises
        ------
        FileNotFoundError
            If either file is missing.
        ValueError
            If either file is present but cannot be read as a fit: unparsable
            JSON or YAML, or a runcard and a payload that disagree about
            whether the fit was run one coefficient at a time.
        """
        path = pathlib.Path(path)

        # Loading the fit info
        fit_results_payload = _load_json(path / "fit_results.json")
        fit_runcard = _load_yaml(path / "input" / "runcard.yaml")

        # Whether the coefficients are fitted individually or jointly.
        # The info is inferred from the runcard action.
        fit_action = _runcard_fit_action(fit_runcard)
        if fit_action is None:
            log.warning(
                "The runcard of '%s' runs no known fit action: its fit type is "
                "left unset, and it is read as a joint fit.",
                path.name,
            )
        ran_individually = fit_action is not None and fit_action["is_individual_fit"]

        # The action decides how the payload is read; this only turns a
        # directory whose two files disagree into a clear error rather than a
        # confusing one from the reader that is picked.
        payload_is_summary = isinstance(fit_results_payload.get("chi2"), dict)
        if payload_is_summary != ran_individually:
            wrote, holds = (
                ("an individual fit", "a single joint chi2")
                if ran_individually
                else ("a joint fit", "a chi2 per coefficient")
            )
            raise ValueError(
                f"'{path}' is inconsistent: its runcard ran {wrote}, but its "
                f"fit_results.json holds {holds}."
            )

        # Each class reads the schema it writes; the action picks which.
        reader = FitResultGroup if ran_individually else FitResult

        return cls(
            fit_results=reader.from_payload(fit_results_payload),
            # The directory name is the identity users refer to in runcards.
            fit_name=path.name,
            label=label,
            contours=contours,
            fit_runcard=fit_runcard,
            path=path,
        )


# Annotation for a provider parameter filled by ``fit``: under ``pcabasis``,
# ``produce_pcabasis`` replaces ``fit`` with an ``ExplicitNode`` whose worker
# rotates the fit once ``pca`` runs. Reportengine's ``check_types`` runs
# ``isinstance(val, annotation)`` while building the graph, before that node
# runs; once it runs, the provider receives a ``Fit``.
if TYPE_CHECKING:
    FitNode: TypeAlias = Fit
else:
    FitNode = Fit | ExplicitNode


# ---------------------------------------------------------------------------
# Pulls: how many standard deviations zero lies from the best fit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PullType:
    """One way of measuring a pull, an entry of :data:`_PULL_TYPES`.

    Attributes
    ----------
    label : str
        How a plot names it, inside ``Pull ($\\sigma$, <label>)``; plain text,
        safe under usetex.
    compute : callable
        ``(fit, params) -> {name: (pull, is_lower_bound) | None}``, the
        contract of :meth:`Fit.pulls`.
    needs_samples : bool
        Whether it reads the stored posterior samples, so that a fit stored
        without them has no pull of this type (see :func:`pull_settings`).
    """

    label: str
    compute: Callable[
        [Fit, Union[Sequence[str], str, None]],
        Dict[str, Optional[Tuple[float, bool]]],
    ]
    needs_samples: bool = False


# The pull types Fit.pulls and the pull_types runcard key accept.
_PULL_TYPES: Dict[str, PullType] = {
    "likelihood_ratio": PullType("likelihood ratio", Fit._likelihood_ratio_pulls),
    "eti": PullType(
        "ETI", partial(Fit._marginal_pulls, interval_type="eti"), needs_samples=True
    ),
    "hdi": PullType(
        "HDI", partial(Fit._marginal_pulls, interval_type="hdi"), needs_samples=True
    ),
}
# What a report plots when the runcard does not say.
_DEFAULT_PULL_TYPES: List[str] = ["eti"]
# What a report plots in place of a type that needs samples, for a fit stored
# without them: the one type that rebuilds the likelihood instead.
_SAMPLELESS_PULL_TYPE = "likelihood_ratio"


def pull_settings(pull_types: Union[str, Sequence[str], None], fit: Fit) -> List[str]:
    """The pull types a report routine plots for ``fit``.

    ``pull_types`` is what the routine was given: a single name is a
    one-element list, and None is :data:`_DEFAULT_PULL_TYPES`.

    A type that reads the posterior (``eti``, ``hdi``) has no pulls for a fit
    stored without samples. Rather than stop the report, it is replaced by
    :data:`_SAMPLELESS_PULL_TYPE`, ``likelihood_ratio``, with a warning, and
    plotted once if that type was asked for too. So a report on a set of
    individual fits saved without samples needs no ``pull_types`` key.
    """
    if pull_types is None:
        requested = list(_DEFAULT_PULL_TYPES)
    elif isinstance(pull_types, str):
        requested = [pull_types]
    elif not pull_types:
        raise ValueError("pull_types is empty: give at least one type.")
    else:
        requested = list(pull_types)
    if fit.fit_results.samples:
        return requested

    # An unknown name is left for Fit.pulls to refuse.
    unavailable = [
        name
        for name in requested
        if name in _PULL_TYPES and _PULL_TYPES[name].needs_samples
    ]
    if not unavailable:
        return requested
    plotted: List[str] = []
    for name in requested:
        name = _SAMPLELESS_PULL_TYPE if name in unavailable else name
        if name not in plotted:
            plotted.append(name)
    instead = (
        f"plotting only its {_SAMPLELESS_PULL_TYPE} pulls"
        if _SAMPLELESS_PULL_TYPE in requested
        else f"plotting its {_SAMPLELESS_PULL_TYPE} pulls instead"
    )
    log.warning(
        "Fit '%s' stored no posterior samples, so it has no %s pulls: %s.",
        fit.fit_name,
        " or ".join(unavailable),
        instead,
    )
    return plotted


# How far above the minimum of its likelihood, in units of chi2, a stored best
# fit may lie before Fit._likelihood_ratio_pulls says so. One unit is one
# standard deviation for one coefficient: well beyond a sampler's noise.
_BEST_FIT_CHI2_TOLERANCE = 1.0


def _chi2_at_zero_best_and_minimum(
    chi2: Callable, best_value: float, bounds: Bounds
) -> Tuple[float, float, Tuple[float, float]]:
    """A one-coefficient ``chi2`` at zero, at ``best_value``, and its minimum,
    as ``(value, location)``.

    The minimum is searched with L-BFGS-B from both points, within ``bounds``
    (the coefficient's support, ``(low, high)`` with None for an open side, or
    None). It is the lowest value found, the two starting points included, so
    it is never above either of them. Two starts, because a likelihood with
    quadratic corrections can have two minima, and the stored best fit need
    not sit in the deeper one.
    """
    value_and_grad = jax.jit(jax.value_and_grad(lambda c: chi2(jnp.reshape(c, (1,)))))

    def objective(x: np.ndarray) -> Tuple[float, np.ndarray]:
        value, grad = value_and_grad(jnp.asarray(x[0]))
        return float(value), np.atleast_1d(np.asarray(grad, dtype=float))

    # (chi2, location) of every point evaluated: each start, and the minimum
    # found from it
    candidates = []
    for start in (0.0, best_value):
        candidates.append((objective(np.array([start]))[0], start))
        found = scipy.optimize.minimize(
            objective,
            np.array([start]),
            jac=True,
            method="L-BFGS-B",
            bounds=[bounds or (None, None)],
        )
        candidates.append((float(found.fun), float(found.x[0])))
    at_zero, at_best = candidates[0][0], candidates[2][0]
    minimum = min(
        (c for c in candidates if np.isfinite(c[0])),
        key=lambda c: c[0],
        default=(float("nan"), float("nan")),
    )
    return at_zero, at_best, minimum


def _fit_in_pca_basis(unrotated_fit: Fit, pca: PCA) -> Fit:
    """The ``fit`` of the ``pcabasis`` namespace: ``unrotated_fit`` rotated by
    ``pca``.

    The worker ``smefitConfig.produce_pcabasis`` hands to reportengine, which
    resolves its parameters as resources: hence the fit read under another
    name, and plain runtime-checkable annotations.

    Parameters
    ----------
    unrotated_fit : Fit
        The fit as loaded, in the basis of its coefficients.
    pca : smefit.pca.PCA
        A PCA over exactly its free coefficients.
    """
    return unrotated_fit.in_pca_basis(pca)
