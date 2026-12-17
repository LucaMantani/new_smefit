"""
smefit.config.py

Config module of smefit
"""

import logging
import os
import pathlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

import jax.numpy as jnp
import numpy as np
import optax
from reportengine.configparser import (
    ConfigError,
    ExplicitNode,
    element_of,
    explicit_node,
)
from reportengine.namespaces import NSList
from reportengine.report import Config

from smefit.bayesian_update import build_exact_posterior_prior
from smefit.blackjax_samplers import (
    BJ_ALGORITHM_SETTINGS,
    BJ_ALGORITHMS,
    BJ_SHARED_SETTINGS,
)
from smefit.chi2 import Chi2, build_chi2, build_datasets_chi2
from smefit.coefficient_classes import (
    CoefficientClass,
    make_coefficient_class,
    moved_coefficients,
)
from smefit.core import Coefficient, CoefficientGroup, DataGroup, TheoryGroup
from smefit.credible_intervals import _INTERVAL_TYPES
from smefit.external_chi2 import load_external_chi2
from smefit.fisher import _fisher_in_pca_basis
from smefit.fit_result import (
    CONTOUR_STYLES,
    Fit,
    _fit_in_pca_basis,
    _parse_fit_action,
)
from smefit.latex_labels import make_latex_label
from smefit.loader import load_dataset, load_scales, load_theory
from smefit.model import EFTModel
from smefit.paths import resolve_fit_dir, resolve_path
from smefit.priors import JointPrior, Prior
from smefit.projections import Projection
from smefit.rge import (
    ALLOWED_SMEFT_ACCURACY,
    ALLOWED_YUKAWA,
    RGEMatrix,
    build_rge_matrix,
)
from smefit.whitening import (
    _whitening_baseline_shift,
    _whitening_gradient_descent_shift,
)

log = logging.getLogger(__name__)

_T = TypeVar("_T")

# The runcard keys saying what a fit was fitted on, as opposed to how it was
# fitted (optimizer, sampler, whitening) or reported: what produce_fitcontext
# takes over from a fit.
_FIT_SETUP_KEYS = (
    "data_path",
    "theory_path",
    "datasets",
    "max_scale",
    "coefficients",
    "external_chi2",
    "rge",
    "use_quad",
    "use_t0",
    "use_theory_covmat",
    "bayesian_update",
)


class smefitConfig(Config):
    """smefit Config class."""

    def parse_actions_(self, actions: list) -> list:
        """Parse `actions_`, rejecting a runcard that runs more than one fit.

        Every fit action writes `<output_path>/fit_results.json`, so a second
        one would silently overwrite the first; and a fit loaded back from the
        folder reads how it was produced off its runcard's fit action, which
        must therefore be the one that wrote the file. Fit actions are
        recognised by `_parse_fit_action`, whatever namespace they run under.
        """
        targets = super().parse_actions_(actions)
        # FuzzyTarget, or a plain tuple for old-style actions: the name leads both
        fit_actions = [t[0] for t in targets if _parse_fit_action(t[0]) is not None]
        if len(fit_actions) > 1:
            raise ConfigError(
                f"actions_ runs {len(fit_actions)} fits ({', '.join(fit_actions)}), "
                "but a runcard runs a single fit: each writes "
                "<output_path>/fit_results.json, so they would overwrite each "
                "other. Split them into one runcard per fit, and compare the "
                "fits in a report runcard that lists them under 'fits:'."
            )
        return targets

    def parse_data_path(self, data_path: str | pathlib.Path) -> pathlib.Path:
        """Parse `data_path`, the commondata directory holding `<dataset>.yaml`.

        Accepts an absolute path, or the shareable prefix form
        (`smefit_database/commondata`) resolved through the machine-specific
        `<new_smefit>/.config/paths.yaml` written by `smefit_setup_local`.
        Raises if the resolved directory does not exist.
        """
        resolved = pathlib.Path(resolve_path(str(data_path)))
        if not resolved.exists():
            log.error(f"data_path {resolved} does not exist.")
            raise ValueError(f"data_path {resolved} does not exist.")
        log.info(f"Using data path: {resolved}")
        return resolved

    def parse_theory_path(self, theory_path: str | pathlib.Path) -> pathlib.Path:
        """Parse `theory_path`, the directory holding `<dataset>.json` predictions.

        Same resolution rules as `data_path`: absolute, or the shareable
        prefix form (`smefit_database/theory`) resolved through
        `<new_smefit>/.config/paths.yaml`. Every dataset listed in the runcard
        needs a matching JSON here, with the requested `order` as a key.
        """
        resolved = pathlib.Path(resolve_path(str(theory_path)))
        if not resolved.exists():
            log.error(f"theory_path {resolved} does not exist.")
            raise ValueError(f"theory_path {resolved} does not exist.")
        log.info(f"Using theory path: {resolved}")
        return resolved

    def _cached(
        self,
        resource: str,
        key: Any,
        build: Callable[[], _T],
        by_identity: Sequence[Any] = (),
    ) -> _T:
        """``build()``, computed once per ``resource`` and ``key``.

        The heavy inputs of a likelihood (data, theory, covariance, RGE matrix)
        are built once however many namespaces ask for them. The key is what
        they are built from, so that each fit of ``fits::fitcontext`` still gets
        its own: one value per resource would hand the first fit's to all.

        Inputs too heavy to key on by value (a ``DataGroup``, a ``TheoryGroup``)
        go in ``by_identity`` instead: they are keyed on their ``id`` and kept
        alive by the entry, since an ``id`` is only unique while its object
        lives and a freed one may be handed to a new object.
        """
        cache = self.__dict__.setdefault("_resource_cache", {})
        full_key = (resource, key, tuple(id(obj) for obj in by_identity))
        if full_key not in cache:
            cache[full_key] = (build(), tuple(by_identity))
        return cache[full_key][0]

    def parse_max_scale(self, max_scale: int | float | None) -> int | float | None:
        """The cut (GeV) on the scale of the data points; see
        :meth:`produce_scale_masks`.

        Also parses the key on a ``datasets`` entry, where ``null`` exempts the
        dataset: reportengine resolves every key of an entry against the config.
        """
        if max_scale is not None and max_scale <= 0:
            raise ConfigError(f"max_scale must be positive, got {max_scale!r}.")
        return max_scale

    def produce_scale_masks(
        self,
        datasets: Sequence[Mapping[str, Any]],
        theory_path: pathlib.Path | None = None,
        max_scale: int | float | None = None,
    ) -> dict[str, np.ndarray]:
        """Per dataset under a cut, the mask of the points whose theory-file
        ``scales`` entry is at or below it.

        A dataset's cut is its entry's ``max_scale`` if present (``null``: no
        cut), else the global one. Uncut datasets are left out, so with no cut
        no theory file is read and ``theory_path`` may be absent. ``data`` and
        ``theory`` both take it, so the two lose the same points. A cut emptying
        a dataset raises rather than drop it.
        """
        cuts: dict[str, int | float] = {}
        for ds in datasets:
            cut = ds["max_scale"] if "max_scale" in ds else max_scale
            if cut is not None:
                cuts[ds["name"]] = cut
        if cuts and theory_path is None:
            raise ConfigError(
                "max_scale cuts on the scales of the theory files, so it "
                "requires theory_path."
            )
        # cached even when empty: data and theory are cached on its identity
        return self._cached(
            "scale_masks",
            (str(theory_path), tuple(sorted(cuts.items()))),
            lambda: self._build_scale_masks(theory_path, cuts),
        )

    @staticmethod
    def _build_scale_masks(
        theory_path: pathlib.Path | None, cuts: Mapping[str, int | float]
    ) -> dict[str, np.ndarray]:
        """The worker of :meth:`produce_scale_masks`."""
        masks: dict[str, np.ndarray] = {}
        emptied = []
        for name, cut in cuts.items():
            assert theory_path is not None
            scales = load_scales(theory_path, name)
            keep = scales <= cut
            if not keep.any():
                emptied.append(f"{name} (scales {scales.min():g}-{scales.max():g})")
            log.info(
                "max_scale %g GeV keeps %d of %d points of %s.",
                cut,
                keep.sum(),
                keep.size,
                name,
            )
            masks[name] = keep
        if emptied:
            raise ConfigError(
                "max_scale removes every data point of: "
                + ", ".join(emptied)
                + ". Drop these datasets from the runcard, or exempt them "
                "with max_scale: null on their entry."
            )
        return masks

    def produce_data(
        self,
        datasets: Sequence[Mapping[str, Any]],
        data_path: pathlib.Path,
        scale_masks: Mapping[str, np.ndarray],
    ) -> DataGroup:
        """Produce data group object, cut to ``scale_masks``."""
        return self._cached(
            "data",
            (str(data_path), repr(datasets)),
            lambda: DataGroup(
                [
                    load_dataset(data_path, ds, keep=scale_masks.get(ds["name"]))
                    for ds in datasets
                ]
            ),
            by_identity=(scale_masks,),
        )

    def produce_data_groups(
        self,
        datasets: Sequence[Mapping[str, Any]] | None = None,
        external_chi2: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, list[str]] | None:
        """Build data_groups from inline group: keys on datasets and external chi2s.

        Both keys are optional, as a runcard may have only one of them.
        """
        groups: dict[str, list[str]] = {}
        for ds in datasets or []:
            group = ds.get("group")
            if group is not None:
                groups.setdefault(group, []).append(ds["name"])
        for name, entry in (external_chi2 or {}).items():
            group = entry.get("group")
            if group is not None:
                groups.setdefault(group, []).append(name)
        return groups if groups else None

    def parse_latex_labels(self, latex_labels: object) -> dict[str, str]:
        r"""Parse the optional map from a displayed name to its LaTeX label.

        .. code-block:: yaml

            latex_labels:
              OtG: '$c_{tG}^{\rm new}$'
              LHC-top: '$\mathrm{LHC}\ t\bar{t}$'

        Single-quote the labels: YAML then keeps backslashes as written.

        An entry overrides the built-in label
        (:data:`smefit.latex_labels.default_latex_labels`); a name with neither
        is typeset as it is written. Reports read the result through
        :meth:`produce_latex_label`.
        """
        if not isinstance(latex_labels, Mapping):
            raise ConfigError(
                "latex_labels must be a mapping of name to LaTeX label, "
                f"got {type(latex_labels).__name__}"
            )
        for name, label in latex_labels.items():
            if not isinstance(label, str):
                raise ConfigError(
                    f"LaTeX label for '{name}' must be a string, "
                    f"got {type(label).__name__}"
                )
        return dict(latex_labels)

    def produce_latex_label(
        self, latex_labels: Mapping[str, str] | None = None
    ) -> Callable[[str], str]:
        """The function report tables and figures use to write a name in LaTeX.

        Takes only an optional key, so it resolves for any runcard. The key is
        the one place "absent" is valid: consumers require this resource and
        carry no default of their own.
        """
        return make_latex_label(latex_labels)

    def parse_coefficient_classes(
        self, coefficient_classes: object
    ) -> dict[str, list[str]]:
        """Parse the optional exceptions to the built-in coefficient classes.

        .. code-block:: yaml

            coefficient_classes:
              4H: [O81qq]            # moved out of 2L2H, its built-in class
              Top: [OtG, OtW, OtZ]   # a class of the report's own

        Per class, the coefficients moved into it, on top of the built-in
        classes (:data:`smefit.coefficient_classes.default_coefficient_classes`):
        a class name means the built-in class of that name, and a new name a
        new class, drawn after the built-in ones. A coefficient moved into two
        classes is refused; a class named twice already is, by the runcard
        loader. Reports read the result through
        :meth:`produce_coefficient_class`.
        """
        if not isinstance(coefficient_classes, Mapping):
            raise ConfigError(
                "coefficient_classes must be a mapping of class to its list of "
                f"coefficients, got {type(coefficient_classes).__name__}"
            )
        classes: dict[str, list[str]] = {}
        for cls, names in coefficient_classes.items():
            if isinstance(names, str):
                names = [names]
            if not isinstance(names, Sequence) or not all(
                isinstance(name, str) for name in names
            ):
                raise ConfigError(
                    f"Class '{cls}' must list its coefficients, "
                    f"got {type(names).__name__}"
                )
            classes[str(cls)] = list(names)
        try:
            moved_coefficients(classes)
        except ValueError as err:
            raise ConfigError(f"coefficient_classes: {err}") from err
        return classes

    def produce_coefficient_class(
        self, coefficient_classes: Mapping[str, Sequence[str]] | None = None
    ) -> CoefficientClass:
        """The classification report figures use to group coefficients: the
        built-in classes, with the runcard's exceptions.

        Takes only an optional key, so it resolves for any runcard. The key is
        the one place "absent" is valid: consumers require this resource and
        carry no default of their own.
        """
        return make_coefficient_class(coefficient_classes)

    def parse_rge(self, rge: Mapping) -> dict[str, Any]:
        """Parse and validate RGE settings.

        `rg_matrix` reuses a precomputed RGE matrix, and is resolved here to
        the pickle it names through `smefit.rge.RGEMatrix.locate`. It is a fit
        name (`rg_matrix: my_fit`, looked up like a `fits:` entry and downloaded
        from the server if missing), a directory holding an `rge_matrix.pkl`,
        or the pickle file itself. A local directory with a bare name must be
        written `./name`, or it is read as a fit name.
        """
        known_keys = {
            "init_scale",
            "obs_scale",
            "smeft_accuracy",
            "yukawa",
            "adm_QCD",
            "rg_matrix",
            "scale_variation",
        }
        for k in set(rge.keys()) - known_keys:
            log.warning("Unknown key '%s' in rge settings.", k)
        if "init_scale" not in rge:
            raise ConfigError("rge block requires 'init_scale'", "init_scale")
        obs_scale = rge.get("obs_scale", "dynamic")
        if not isinstance(obs_scale, (int, float)) and obs_scale != "dynamic":
            raise ConfigError("obs_scale must be a float/int or 'dynamic'", obs_scale)
        smeft_accuracy = rge.get("smeft_accuracy", "integrate")
        if smeft_accuracy not in ALLOWED_SMEFT_ACCURACY:
            raise ConfigError(
                "Invalid 'smeft_accuracy' in rge settings",
                smeft_accuracy,
                sorted(ALLOWED_SMEFT_ACCURACY),
                display_alternatives="all",
            )
        yukawa = rge.get("yukawa", "top")
        if yukawa not in ALLOWED_YUKAWA:
            raise ConfigError(
                "Invalid 'yukawa' in rge settings",
                yukawa,
                sorted(ALLOWED_YUKAWA),
                display_alternatives="all",
            )
        parsed = dict(rge)
        if parsed.get("rg_matrix"):
            # One resolver for every form `rg_matrix` takes (fit name,
            # directory, file), so a wrong one fails here and external chi2
            # modules receive a concrete file path in their rge_dict.
            try:
                parsed["rg_matrix"] = str(RGEMatrix.locate(parsed["rg_matrix"]))
            except FileNotFoundError as e:
                raise ConfigError(str(e)) from e
        return parsed

    def produce_init_scale(self, rge: Mapping[str, Any]) -> float:
        """Produce the initial scale (in GeV) at which Wilson coefficients are defined."""
        return float(rge["init_scale"])

    def produce_rge_matrix(
        self,
        coefficients: CoefficientGroup,
        theory: TheoryGroup,
        rge: Mapping[str, Any] | None = None,
        output_path: pathlib.Path | None = None,
    ) -> RGEMatrix | None:
        """Produce the stacked RGE matrix for all data points.

        Returns ``None`` when the runcard has no ``rge:`` block.

        ``output_path`` is only used to cache the matrix to disk, so it is
        optional: under the `smefit` API there is no output folder (it is a
        reportengine environment attribute, supplied by the CLI's ``-o`` flag)
        and the matrix is simply not cached.

        The write is outside :meth:`_cached`, so that every request with an
        output folder writes, not just the one that happened to build it.
        """
        if rge is None:
            return None

        coeff_list = sorted(coefficients.names)
        rge_matrix = self._cached(
            "rge_matrix",
            (repr(rge), tuple(coeff_list)),
            lambda: self._build_rge_matrix(rge, coeff_list, theory),
            by_identity=(theory,),
        )
        # Write RGE matrix to disk for future reuse
        if output_path is not None:
            rge_matrix.write(output_path)
        return rge_matrix

    @staticmethod
    def _build_rge_matrix(
        rge: Mapping[str, Any], coeff_list: list[str], theory: TheoryGroup
    ) -> RGEMatrix:
        """The worker of :meth:`produce_rge_matrix`."""
        rge_matrix = build_rge_matrix(
            rge_dict=rge,
            coeff_list=coeff_list,
            theory_group=theory,
        )
        log.info(
            "RGE matrix computed: shape %s, obs operators: %s",
            rge_matrix.stacked_mats.shape,
            rge_matrix.obs_operators,
        )
        return rge_matrix

    def produce_theory(
        self,
        datasets: Sequence[Mapping[str, Any]],
        theory_path: pathlib.Path,
        scale_masks: Mapping[str, np.ndarray],
    ) -> TheoryGroup:
        """Produce theory group object, cut to ``scale_masks``."""
        return self._cached(
            "theory",
            (str(theory_path), repr(datasets)),
            lambda: TheoryGroup(
                [
                    load_theory(theory_path, ds, keep=scale_masks.get(ds["name"]))
                    for ds in datasets
                ]
            ),
            by_identity=(scale_masks,),
        )

    def produce_fit_covmat(
        self,
        data: DataGroup,
        theory: TheoryGroup,
        use_t0: bool = False,
        use_theory_covmat: bool = False,
    ) -> jnp.ndarray:
        """Produce the covariance matrix to be used in the fit."""
        return self._cached(
            "fit_covmat",
            (use_t0, use_theory_covmat),
            lambda: self._build_fit_covmat(data, theory, use_t0, use_theory_covmat),
            by_identity=(data, theory),
        )

    @staticmethod
    def _build_fit_covmat(
        data: DataGroup,
        theory: TheoryGroup,
        use_t0: bool,
        use_theory_covmat: bool,
    ) -> jnp.ndarray:
        """The worker of :meth:`produce_fit_covmat`."""
        data.check_matches(theory)
        if use_t0:
            log.info("Using t0 covariance matrix.")
            # build t0 covmat using theory predictions
            theory_predictions = theory.sm_pred
            covmat = data.t0_covmat(theory_predictions)
        else:
            log.info("Using experimental covariance matrix.")
            covmat = data.exp_covmat

        if use_theory_covmat:
            log.info("Adding theory covariance matrix to data covariance matrix.")
            covmat += theory.sm_covmat

        # NumPy: block shapes vary, so jnp would recompile per dataset
        covmat_np = np.asarray(covmat)
        offset = 0
        singular_datasets = []
        for name, n in zip(data.names, data.ndata_list):
            block = covmat_np[offset : offset + n, offset : offset + n]
            sign, _ = np.linalg.slogdet(block)
            if sign == 0:
                singular_datasets.append(name)
            offset += n

        if singular_datasets:
            raise ValueError(
                "The covariance matrix block is singular for the following "
                f"dataset(s): {', '.join(singular_datasets)}."
            )

        return covmat

    def parse_coefficients(self, coefficients: Mapping) -> CoefficientGroup:
        """Parse the `coefficients:` mapping into a CoefficientGroup.

        Each entry is `Name: {…}`, whose sub-keys are passed verbatim to
        `smefit.core.Coefficient` — so the dataclass fields are the allowed
        sub-keys, and `Coefficient.__post_init__` enforces which combination
        is legal for each kind:

        free (fitted)
            `free: True` (the default); `value`, `expr` and `vars` are
            forbidden. `prior` is optional here — `Coefficient` itself does
            not require it; it is only needed later by `produce_prior`/
            `produce_individual_prior` for sampler actions.
        fixed constant
            `free: False` plus `value`; `prior`, `expr`, `vars` forbidden.
        expression-constrained
            `free: False` plus `expr` and a non-empty `vars` naming other
            coefficients in this same mapping; `prior` and `value` forbidden.

        `baseline_value` (default 0.0) applies to free coefficients only: it
        is the gradient-descent starting point, and the vector returned
        directly under `gradient_descent_settings.sm_solution: True`.
        """
        coeffs = []
        for coeff_name, coeff_info in coefficients.items():
            coeffs.append(Coefficient(name=coeff_name, **coeff_info))
        group = CoefficientGroup(coeffs)
        return group

    def parse_whitening(self, whitening: Mapping) -> dict[str, Any]:
        """Parse and validate the optional whitening block."""
        known_keys = {"sigma_prior", "eps", "shift"}
        for k in set(whitening.keys()) - known_keys:
            log.warning("Unknown key '%s' in whitening settings.", k)
        shift = whitening.get("shift", "baseline")
        allowed_shifts = {"baseline", "gradient_descent"}
        if shift not in allowed_shifts:
            raise ConfigError(
                f"whitening.shift must be one of {sorted(allowed_shifts)}, "
                f"got '{shift}'"
            )
        return {
            "sigma_prior": float(whitening.get("sigma_prior", 5.0)),
            "eps": float(whitening.get("eps", 1e-8)),
            "shift": shift,
        }

    @explicit_node
    def produce_whitening_transformation(
        self, whitening: Mapping[str, Any] | None = None
    ) -> Callable[..., Any]:
        """Dispatch to the correct whitening-transform builder.

        This must stay an ExplicitNode-returning method on smefitConfig (not
        a plain provider function) so the decision of whether gd_best_fit is
        needed can be made dynamically: only ``whitening["shift"] ==
        "gradient_descent"`` triggers a dependency on ``gd_best_fit`` (and
        hence ``gradient_descent_settings``). When whitening is disabled, the
        worker must still be a zero-argument callable (reportengine's
        ExplicitNode dispatch calls inspect.signature on it), so a plain
        ``None`` cannot be returned directly.
        """
        if whitening is None:
            return lambda: None
        if whitening["shift"] == "gradient_descent":
            log.info("Whitening: centering on the gradient-descent best-fit point.")
            return _whitening_gradient_descent_shift
        log.info("Whitening: centering on the coefficients' baseline point.")
        return _whitening_baseline_shift

    def produce_eft_model(
        self,
        theory: TheoryGroup,
        coefficients: CoefficientGroup,
        rge_matrix: RGEMatrix | None,
        use_quad: bool = False,
    ) -> EFTModel:
        """Produce EFT model mapping coefficients to theory predictions.

        ``rge_matrix`` is deliberately required: giving it a ``None`` default
        would let reportengine swallow any failure to build it (it catches
        ``KeyError`` and substitutes the default) and hand back a model with no
        RGE running, silently.
        """
        return EFTModel(theory, coefficients, use_quad, rge_matrix)

    def parse_external_chi2(self, external_chi2: Mapping) -> dict[str, dict[str, Any]]:
        """Parse the `external_chi2:` mapping of custom likelihood modules.

        Each entry is `ClassName: {path: …, …}`, where `path` points at the
        Python module defining that class (prefix-relative paths are resolved
        here, as is `rg_matrix`). Every other key is forwarded verbatim to the
        class constructor, which must also accept `coefficients=` and
        `rge_dict=` and expose `compute_chi2`, `num_data` and `param_names`.

        `group` is the one exception: it is read by `data_groups` for the
        report/Fisher aggregation, and `load_external_chi2` does not forward it.
        `max_scale` is forwarded resolved against the global one; see
        `load_external_chi2`.

        A runcard may define `external_chi2` with no `datasets:` at all, in
        which case the fit runs on the external likelihoods alone.

        An entry without `path` is refused here so the error points at the
        runcard.
        """
        cleaned = {}
        for name, cfg in external_chi2.items():
            entry = dict(cfg)
            if "path" not in entry:
                raise ConfigError(
                    f"external_chi2 entry '{name}' has no 'path' to the Python "
                    "module defining the class."
                )
            entry["path"] = resolve_path(entry["path"])
            if "max_scale" in entry:
                entry["max_scale"] = self.parse_max_scale(entry["max_scale"])
            cleaned[name] = entry
        return cleaned

    def produce_ext_chi2_func(
        self,
        coefficients: CoefficientGroup,
        external_chi2: Mapping[str, Mapping[str, Any]] | None = None,
        rge: Mapping[str, Any] | None = None,
        max_scale: int | float | None = None,
    ) -> list[Chi2] | None:
        """Load and wrap external chi2 modules into Chi2 objects.

        ``None`` when the runcard has no ``external_chi2:`` block -- legitimate
        reason for a none. The default lives on ``external_chi2`` and not on
        the consumers' ``ext_chi2_func``: there, reportengine would swallow any
        ``KeyError`` raised while loading and build the wrong chi2.
        """
        if external_chi2 is None:
            return None
        return load_external_chi2(
            external_chi2, coefficients, rge_dict=rge, max_scale=max_scale
        )

    def _build_chi2_impl(
        self,
        eft_model: EFTModel | None = None,
        data: DataGroup | None = None,
        fit_covmat: jnp.ndarray | None = None,
        ext_chi2_func: Sequence[Chi2] | None = None,
        coefficients: CoefficientGroup | None = None,
    ) -> Chi2:
        """Shared chi2 build logic used by both joint and individual producers."""

        if data is None and ext_chi2_func is None:
            raise ConfigError(
                "chi2",
                None,
                "No data provided and no external_chi2 configured. "
                "At least one source of chi2 is required.",
            )

        if data is not None:
            if eft_model is None or fit_covmat is None:
                raise ValueError(
                    "Data provided but eft_model or fit_covmat is None. "
                    "These are required to build the base chi2 from datasets. "
                    "It is possible that an error occurred in producing one of these nodes, "
                    "so check for errors in their production."
                )
            base_chi2: Callable[[jnp.ndarray], jnp.ndarray] | None = build_chi2(
                eft_model, data, fit_covmat
            )
        else:
            base_chi2 = None

        if eft_model is not None:
            free_names = eft_model.coefficients.free_names
        else:
            assert ext_chi2_func is not None
            free_names = ext_chi2_func[0].param_names

        # baseline ("default") values of the free coefficients; a property of the
        # coefficients dictionary, so it applies to external-chi2-only fits too.
        baseline = coefficients.baseline_free if coefficients is not None else None

        if ext_chi2_func is None:
            assert base_chi2 is not None and data is not None
            return Chi2(
                base_chi2,
                param_names=free_names,
                num_data=data.num_data,
                baseline=baseline,
            )

        ext_list = ext_chi2_func
        if base_chi2 is None:

            def total_fn_ext(coeffs: jnp.ndarray) -> jnp.ndarray:
                return sum((ext(coeffs) for ext in ext_list), jnp.array(0.0))

            total_fn: Callable[[jnp.ndarray], jnp.ndarray] = total_fn_ext

        else:
            base_fn = base_chi2

            def total_fn_both(coeffs: jnp.ndarray) -> jnp.ndarray:
                return base_fn(coeffs) + sum(
                    (ext(coeffs) for ext in ext_list), jnp.array(0.0)
                )

            total_fn = total_fn_both

        tot_num_data = (data.num_data if data else 0) + sum(
            ext.num_data for ext in ext_chi2_func
        )

        return Chi2(
            total_fn,
            param_names=free_names,
            num_data=tot_num_data,
            has_external=True,
            baseline=baseline,
        )

    def produce_chi2(
        self,
        ext_chi2_func: Sequence[Chi2] | None,
        eft_model: EFTModel | None = None,
        data: DataGroup | None = None,
        fit_covmat: jnp.ndarray | None = None,
        coefficients: CoefficientGroup | None = None,
    ) -> Chi2:
        """Produce the chi2 function, optionally combining with external chi2s.

        When no datasets are provided, base chi2 is skipped and only external
        contributions are summed.

        ``ext_chi2_func`` has no default, unlike the other inputs, for the
        reason given in :meth:`produce_ext_chi2_func`: with one, a module that
        fails to load would be dropped from the likelihood without a word.
        """
        return self._build_chi2_impl(
            eft_model, data, fit_covmat, ext_chi2_func, coefficients
        )

    def produce_datasets_chi2(
        self,
        ext_chi2_func: Sequence[Chi2] | None,
        eft_model: EFTModel | None = None,
        data: DataGroup | None = None,
        fit_covmat: jnp.ndarray | None = None,
    ) -> list[Chi2]:
        """Produce a list of per-dataset chi2 objects.

        Regular datasets each get their own chi2 (diagonal block of fit_covmat).
        External chi2 contributions are appended as individual entries.

        ``ext_chi2_func`` has no default, unlike the other inputs, for the
        reason given in :meth:`produce_ext_chi2_func`: with one, a module that
        fails to load would be dropped from the likelihood without a word.
        """

        chi2_list = build_datasets_chi2(eft_model, data, fit_covmat)

        if ext_chi2_func is not None:
            chi2_list.extend(ext_chi2_func)

        return chi2_list

    def parse_ultranest_settings(
        self,
        settings: Mapping,
        output_path: pathlib.Path | None = None,
    ) -> dict[str, Any]:
        """For a Nested Sampling fit, parses the ultranest_settings namespace from the runcard,
        and ensures the choice of settings is valid.

        ``output_path`` is optional because it is a reportengine environment
        attribute that only the CLI supplies; without it there is no folder to
        derive ``log_dir`` from, so the user must set it explicitly.
        """

        # Warn about unknown keys
        known_keys = {
            "ReactiveNS_settings",
            "Run_settings",
            "SliceSampler_settings",
            "ultranest_seed",
            "sampler_plot",
        }
        for k in settings.keys() - known_keys:
            log.warning(
                ConfigError(
                    f"Key '{k}' in ultranest_settings not known.", k, known_keys
                )
            )

        # Defaults for ReactiveNS_settings (log_dir depends on output_path)
        reactive_defaults = {
            "log_dir": (
                str(output_path / "ultranest_logs") if output_path is not None else None
            ),
            "resume": False,
            "vectorized": False,
        }
        reactive_user = settings.get("ReactiveNS_settings", {})

        ultranest_settings = {
            "ultranest_seed": settings.get("ultranest_seed", 123456),
            "sampler_plot": settings.get("sampler_plot", False),
            "ReactiveNS_settings": {**reactive_defaults, **reactive_user},
            "Run_settings": settings.get("Run_settings", {}),
            "SliceSampler_settings": settings.get("SliceSampler_settings", {}),
        }

        # Validate resume: if resuming, the logs directory must exist
        reactive = ultranest_settings["ReactiveNS_settings"]
        if reactive["resume"]:
            if not os.path.exists(reactive["log_dir"]):
                raise FileNotFoundError(
                    f"Could not find previous ultranest fit at {reactive['log_dir']}."
                )
            log.info(f"Resuming ultranest fit from {reactive['log_dir']}.")
        else:
            # UltraNest expects "overwrite" instead of False
            reactive["resume"] = "overwrite"

        return ultranest_settings

    def parse_blackjax_settings(
        self,
        settings: Mapping,
        output_path: pathlib.Path | None = None,
    ) -> dict[str, Any]:
        """Parse optional settings for a BlackJAX fit.

        ``algorithm`` picks the sampler: "nested_sampling" (the only one that
        estimates the log evidence) or "nuts". Both support ``bayesian_update``.

        - shared — ``seed``; ``log_dir``, which receives the algorithm's draws
          (``nested_samples.csv`` / ``nuts_samples.csv``) and its diagnostics
          (``nested_diagnostics.json`` / ``nuts_diagnostics.json``).
        - nested_sampling — ``n_live``; ``repeats`` (inner MCMC steps per
          dimension); ``delete_fraction``; ``log_precision`` (stop once
          ``logZ_live - logZ`` falls below it).
        - nuts — ``num_chains`` (run in parallel with ``jax.vmap``, each from
          its own over-dispersed prior draw, which is what makes R-hat
          meaningful); ``num_warmup`` (adaptation draws, discarded);
          ``num_samples`` PER CHAIN; ``target_acceptance_rate`` (raise towards
          0.95 if divergences appear); ``max_num_doublings``.

        ``output_path`` is optional because it is a reportengine environment
        attribute that only the CLI supplies; without it there is no folder to
        derive ``log_dir`` from, so the user must set it explicitly.
        """
        # Begin by checking that the user-supplied keys are known; warn the user otherwise.
        known_keys = {
            "algorithm",  # common to every algorithm
            "seed",  # common to every algorithm
            "log_dir",  # common to every algorithm
            "n_live",  # nested_sampling
            "repeats",  # nested_sampling
            "delete_fraction",  # nested_sampling
            "log_precision",  # nested_sampling
            "num_chains",  # nuts
            "num_warmup",  # nuts
            "num_samples",  # nuts
            "target_acceptance_rate",  # nuts
            "max_num_doublings",  # nuts
        }

        kdiff = settings.keys() - known_keys
        for k in kdiff:
            log.warning(
                ConfigError(f"Key '{k}' in blackjax_settings not known.", k, known_keys)
            )

        algorithm = settings.get("algorithm", "nested_sampling")
        if algorithm not in BJ_ALGORITHMS:
            raise ConfigError(
                "blackjax_settings.algorithm is not a known BlackJAX algorithm.",
                algorithm,
                sorted(BJ_ALGORITHMS),
                display_alternatives="all",
            )

        # Keys that are known, but owned by the algorithm the user did not pick.
        relevant = BJ_SHARED_SETTINGS | BJ_ALGORITHM_SETTINGS[algorithm]
        for k in sorted((settings.keys() & known_keys) - relevant):
            log.warning(
                "blackjax_settings.%s is not used by algorithm '%s' and will be ignored.",
                k,
                algorithm,
            )

        # Now construct the blackjax_settings dictionary
        blackjax_settings = {}

        # Extract settings and set default values
        blackjax_settings["algorithm"] = algorithm
        blackjax_settings["seed"] = int(settings.get("seed", 0))
        # Set directory where blackjax_logs will be saved
        blackjax_settings["log_dir"] = settings.get(
            "log_dir",
            str(output_path / "blackjax_logs") if output_path is not None else None,
        )
        # nested_sampling
        blackjax_settings["n_live"] = int(settings.get("n_live", 500))
        blackjax_settings["repeats"] = int(settings.get("repeats", 3))
        blackjax_settings["delete_fraction"] = float(
            settings.get("delete_fraction", 0.5)
        )
        blackjax_settings["log_precision"] = float(settings.get("log_precision", -2))
        # nuts
        blackjax_settings["num_chains"] = int(settings.get("num_chains", 4))
        blackjax_settings["num_warmup"] = int(settings.get("num_warmup", 1000))
        blackjax_settings["num_samples"] = int(settings.get("num_samples", 2500))
        blackjax_settings["target_acceptance_rate"] = float(
            settings.get("target_acceptance_rate", 0.8)
        )
        blackjax_settings["max_num_doublings"] = int(
            settings.get("max_num_doublings", 10)
        )

        return blackjax_settings

    def parse_optimizer_settings(self, settings: Mapping) -> dict[str, Any]:
        """Parse the optimizer_settings block.

        Keys
        ----
        optimizer : str, default "adam"
            Name of any ``optax`` optimizer factory (e.g. "adam", "sgd").
        optimizer_hyperparams : dict, default {"learning_rate": 1e-2}
            Keyword arguments forwarded verbatim to the optimizer constructor.
        clipnorm : float or None, default None
            If set, gradients are clipped to this global norm before the update.
        scheduler : dict or None, default None
            Learning-rate schedule.  Sub-keys:
              name   – name of any ``optax`` schedule factory
              params – kwargs forwarded to the schedule factory
        """
        known_keys = {"optimizer", "optimizer_hyperparams", "clipnorm", "scheduler"}
        for k in set(settings.keys()) - known_keys:
            log.warning("Unknown key '%s' in optimizer_settings.", k)
        return dict(settings)

    def produce_optimizer(
        self, optimizer_settings: Mapping[str, Any] | None = None
    ) -> optax.GradientTransformation:
        """Build and return an optax optimizer from optimizer_settings.

        When ``optimizer_settings`` is absent from the runcard, falls back to
        Adam with learning_rate=1e-2.
        """
        settings = optimizer_settings or {}
        opt_name = settings.get("optimizer", "adam")
        hyperparams = dict(
            settings.get("optimizer_hyperparams", {"learning_rate": 1e-2})
        )

        # Inject learning-rate schedule if requested
        scheduler = settings.get("scheduler")
        if scheduler is not None:
            schedule_fn = getattr(optax, scheduler["name"])(**scheduler["params"])
            hyperparams["learning_rate"] = schedule_fn

        base_opt = getattr(optax, opt_name)(**hyperparams)

        clipnorm = settings.get("clipnorm")
        if clipnorm is not None:
            log.info(
                "Optimizer: %s(%s) with gradient clipping (clipnorm=%.3g)",
                opt_name,
                ", ".join(f"{k}={v}" for k, v in hyperparams.items()),
                clipnorm,
            )
            return optax.chain(optax.clip_by_global_norm(float(clipnorm)), base_opt)

        log.info(
            "Optimizer: %s(%s)%s",
            opt_name,
            ", ".join(f"{k}={v}" for k, v in hyperparams.items()),
            f" with {scheduler['name']} scheduler" if scheduler is not None else "",
        )
        return base_opt

    def parse_gradient_descent_settings(self, settings: Mapping) -> dict[str, Any]:
        """Parse optional settings for the gradient-descent best-fit node.

        Keys
        ----
        sm_solution : bool, default False
            If True, skip optimisation and use coefficients baseline values as the
            best-fit point.
        n_steps : int, default 2000
            Maximum number of gradient-descent steps.
        tol : float, default 1e-8
            Gradient-norm convergence threshold.
        """
        known_keys = {"sm_solution", "n_steps", "tol"}
        for k in set(settings.keys()) - known_keys:
            log.warning("Unknown key '%s' in gradient_descent_settings.", k)
        return {
            "sm_solution": bool(settings.get("sm_solution", False)),
            "n_steps": int(settings.get("n_steps", 2000)),
            "tol": float(settings.get("tol", 1e-8)),
        }

    def parse_hessian_settings(self, settings: Mapping) -> dict[str, int]:
        """Parse optional settings for the Hessian fit.

        Keys
        ----
        n_samples : int, default 10000
            Number of Gaussian posterior samples to draw.
        seed : int, default 42
            Random seed for sample generation.
        """
        known_keys = {"n_samples", "seed"}
        for k in set(settings.keys()) - known_keys:
            log.warning("Unknown key '%s' in hessian_settings.", k)
        return {
            "n_samples": int(settings.get("n_samples", 10000)),
            "seed": int(settings.get("seed", 42)),
        }

    def parse_pca_settings(self, settings: Mapping | None) -> dict[str, float]:
        """Parse the settings for the principal component analysis.

        Keys
        ----
        threshold : float, default 1e-12
            A direction whose eigenvalue is below this fraction of the largest
            one is reported as flat, i.e. unconstrained by the data.
        min_weight : float, default 0.01
            Components below this are left out when a principal direction is
            written as a linear combination of coefficients. Presentation only;
            the eigenvectors themselves are never truncated.
        """
        settings = settings or {}
        known_keys = {"threshold", "min_weight"}
        for k in set(settings.keys()) - known_keys:
            log.warning("Unknown key '%s' in pca_settings.", k)

        parsed = {
            "threshold": float(settings.get("threshold", 1.0e-12)),
            "min_weight": float(settings.get("min_weight", 0.01)),
        }
        if not 0.0 <= parsed["threshold"] < 1.0:
            raise ConfigError(
                f"pca_settings.threshold is a fraction of the largest eigenvalue, "
                f"so it must lie in [0, 1); got {parsed['threshold']}"
            )
        if not 0.0 <= parsed["min_weight"] <= 1.0:
            raise ConfigError(
                f"pca_settings.min_weight is a component of a unit eigenvector, "
                f"so it must lie in [0, 1]; got {parsed['min_weight']}"
            )
        return parsed

    def parse_chi2_scan_settings(self, chi2_scan_settings: Mapping) -> dict[str, int]:
        """Parse optional chi2 scan settings.

        Keys
        ----
        n_points : int, default 50
            Number of scan points per coefficient.
        """
        known_keys = {"n_points"}
        for k in set(chi2_scan_settings.keys()) - known_keys:
            log.warning("Unknown key '%s' in chi2_scan_settings.", k)
        return {"n_points": int(chi2_scan_settings.get("n_points", 50))}

    def parse_bayesian_update(self, bayesian_update: str | Mapping) -> dict[str, Any]:
        """Parse and validate the previous fit used as prior for a Bayesian update.

        The entry is the name of the fit, or a mapping

            bayesian_update:
              name: my_previous_fit            # mandatory, the fit directory name
              path: smefit_results/fits        # optional, where to look for it

        Without ``path`` the fit is looked up in ``smefit_results/fits/`` and
        downloaded from the server if it is not there yet, exactly as for
        ``fits``. ``path`` is resolved through ``.config/paths.yaml`` like any
        other path.

        Returns the entry with ``path`` replaced by the resolved directory of
        the fit itself, so downstream nodes read it straight off the mapping.
        """
        entry: dict[str, Any] = (
            {"name": bayesian_update}
            if isinstance(bayesian_update, str)
            else dict(bayesian_update)
        )
        if "name" not in entry:
            raise ConfigError(f"bayesian_update requires a 'name': {entry}")

        known_keys = {"name", "path"}
        for k in set(entry.keys()) - known_keys:
            log.warning("Unknown key '%s' in bayesian_update.", k)

        try:
            fit_dir = resolve_fit_dir(entry["name"], entry.get("path"))
        except (FileNotFoundError, ValueError) as e:
            raise ConfigError(str(e)) from e
        if not (fit_dir / "fit_results.json").exists():
            raise ConfigError(f"fit_results.json not found at {fit_dir}")
        if not (fit_dir / "input" / "runcard.yaml").exists():
            raise ConfigError(f"input/runcard.yaml not found at {fit_dir}")

        entry["path"] = fit_dir
        return entry

    def _build_prior_impl(self, coefficients: CoefficientGroup) -> Prior:
        """Shared prior build logic used by both joint and individual producers."""
        raw_specs = coefficients.prior_specs()
        specs: dict[str, Mapping[str, Any]] = {}
        for name, spec in raw_specs.items():
            if spec is None:
                raise ValueError(f"Free coefficient '{name}' has no prior defined.")
            specs[name] = spec
        return Prior.from_specs(specs, coefficients.free_names)

    def produce_prior(
        self,
        coefficients: CoefficientGroup,
        datasets: Sequence[Mapping[str, Any]] | None = None,
        external_chi2: Mapping[str, Mapping[str, Any]] | None = None,
        whitening: Mapping[str, Any] | None = None,
        bayesian_update: Mapping[str, Any] | None = None,
    ) -> JointPrior:
        """Produce joint prior over all free coefficients.

        When ``bayesian_update`` is set, returns an ExactPosteriorPrior
        that encodes the exact posterior from the previous fit.
        """
        if bayesian_update is not None:
            log.info(
                "Producing ExactPosteriorPrior from previous fit '%s' at %s",
                bayesian_update["name"],
                bayesian_update["path"],
            )
            if whitening is not None:
                raise ConfigError(
                    "whitening is not compatible with bayesian_update: "
                    "ExactPosteriorPrior is defined in physical space and cannot be whitened."
                )
            return build_exact_posterior_prior(
                bayesian_update, coefficients, datasets, external_chi2
            )

        if whitening is not None:
            sigma = whitening["sigma_prior"]
            spec = {"dist": "uniform", "low": -sigma, "high": sigma}
            specs = {name: spec for name in coefficients.free_names}
            return Prior.from_specs(specs, coefficients.free_names)

        return self._build_prior_impl(coefficients)

    def parse_pseudodata_settings(self, pseudodata_settings: Mapping) -> dict[str, Any]:
        """Parse pseudodata projection settings."""
        known_keys = {"lumi_new", "noise", "seed", "fred_tot", "fred_sys"}
        for k in set(pseudodata_settings.keys()) - known_keys:
            log.warning("Unknown key '%s' in pseudodata_settings.", k)
        noise = pseudodata_settings.get("noise", "L0")
        if noise not in {"L0", "L1"}:
            raise ConfigError("noise", noise, "noise must be 'L0' or 'L1'")
        return {
            "lumi_new": pseudodata_settings.get("lumi_new", None),
            "noise": noise,
            "seed": pseudodata_settings.get("seed", None),
            "fred_tot": float(pseudodata_settings.get("fred_tot", 1.0)),
            "fred_sys": float(pseudodata_settings.get("fred_sys", 1.0)),
        }

    def produce_pseudodata(
        self,
        data: DataGroup,
        theory: TheoryGroup,
        pseudodata_settings: Mapping[str, Any],
        scale_masks: Mapping[str, np.ndarray],
        use_theory_covmat: bool = False,
        eft_model: EFTModel | None = None,
    ) -> DataGroup:
        """Produce a pseudodata DataGroup via projections.

        Pseudodata is generated on every point: a ``max_scale`` cut is refused
        here, and belongs in the fits that use it.
        """
        if scale_masks:
            raise ConfigError(
                "Pseudodata is generated uncut: remove max_scale from this "
                "runcard and apply it in the fits that use the pseudodata. Cut "
                f"here: {', '.join(sorted(scale_masks))}."
            )
        # the projection slices the theory by data offsets, so a size
        # mismatch would silently pair points with the wrong predictions
        data.check_matches(theory)
        return Projection(
            data=data,
            theory=theory,
            pseudodata_settings=pseudodata_settings,
            use_theory_covmat=use_theory_covmat,
            eft_model=eft_model,
        ).build_data_group()

    # ------------------------------------------------------------------
    # Previously run fits
    # ------------------------------------------------------------------

    @element_of("fits")
    def parse_fit(self, fit: str | Mapping) -> Fit:
        """Load one previously run fit from disk into a :class:`Fit`.

        ``fits`` is the list form of this key, generated by ``element_of``, and
        is what a runcard writes: a list of the entries below, each loaded into
        a :class:`Fit`. It is a namespace list, so a provider can take a single
        ``fit`` and be collected over ``("fits",)``.

        Each entry is the name of a fit, or a mapping

            - name: my_fit                     # mandatory, the fit directory name
              path: smefit_results/fits        # optional, where to look for it
              label: '$\\mathrm{My\\ fit}$'      # optional, the legend label
              contours: gaussian               # optional, kde (default) or
                                               # gaussian, in contour plots

        Without ``path`` the fit is looked up in ``smefit_results/fits/`` and
        downloaded from the server if it is not there yet. ``path`` is resolved
        through ``.config/paths.yaml`` like any other path.

        The name is how the fit is referred to everywhere downstream: it is the
        key of the per-fit plot settings, and the legend label when no ``label``
        is given. A ``label`` is passed to matplotlib verbatim, so it can be raw
        LaTeX (quote it in YAML to keep the backslashes). ``contours`` is how
        the fit's 2D posterior contours are drawn: ``kde``, kernel density
        contours, or ``gaussian``, ellipses from the samples' covariance, only
        faithful for a Gaussian posterior.
        """
        entry = {"name": fit} if isinstance(fit, str) else dict(fit)
        if "name" not in entry:
            raise ConfigError(f"Each fits entry requires a 'name': {entry}")

        known_keys = {"name", "path", "label", "contours"}
        for k in set(entry.keys()) - known_keys:
            log.warning("Unknown key '%s' in fits entry.", k)

        label = entry.get("label")
        if label is not None and not isinstance(label, str):
            raise ConfigError(
                f"The 'label' of fit '{entry['name']}' must be a string, "
                f"got {label!r}."
            )

        contours = entry.get("contours", "kde")
        if contours not in CONTOUR_STYLES:
            raise ConfigError(
                f"The 'contours' of fit '{entry['name']}' must be one of "
                f"{', '.join(CONTOUR_STYLES)}, got {contours!r}."
            )

        try:
            path = resolve_fit_dir(entry["name"], entry.get("path"))
        except (FileNotFoundError, ValueError) as e:
            raise ConfigError(str(e)) from e

        try:
            # A label and a contour style are how the runcard chooses to
            # present the fit, not something the fit directory knows about.
            return Fit.from_folder(path, label=label, contours=contours)
        except (KeyError, OSError, ValueError) as e:
            raise ConfigError(
                f"Could not load fit '{entry['name']}' from {path}: {e}"
            ) from e

    def produce_fitcontext(self, fit: Fit) -> dict[str, Any]:
        """The setup of a fit already run, as a namespace: ``fits::fitcontext``.

        Under it, any node reads the fit's own setup keys — datasets,
        coefficients, paths, covariance flags, RGE, external likelihoods — in
        place of the runcard's, so it rebuilds whatever it needs (``chi2``,
        ``datasets_chi2``, ``data_groups``, ``dataset_info``, …) exactly as the
        fit was run, with no code of its own for fits.

        The keys are taken from :meth:`Fit.rebuild_runcard` and parsed here, by a
        config of their own sharing this run's environment: values found in a
        namespace are not parsed again. Only the setup keys are taken, so the
        runcard keeps the choices of the report itself (``params_to_plot``,
        ``pca_settings``, …). A setup key the fit does not have is refused when
        the runcard sets one, as the runcard's would otherwise stand in for it.
        """
        if fit.individual_fit:
            raise ConfigError(
                f"Cannot rebuild the context of '{fit.fit_name}': it is a set of "
                "individual fits, whose best-fit values are not a joint point of "
                "the likelihood."
            )
        if fit.setting("bayesian_update") is not None:
            log.warning(
                "'%s' is a Bayesian update: the likelihood rebuilt from it covers "
                "only the data of this update, not the previous fit it used as a "
                "prior.",
                fit.fit_name,
            )

        runcard = fit.rebuild_runcard()
        setup = {key: runcard[key] for key in _FIT_SETUP_KEYS if key in runcard}
        missing = [key for key in _FIT_SETUP_KEYS if key not in setup]
        overridden = [key for key in missing if key in self.input_params]
        if overridden:
            raise ConfigError(
                f"Fit '{fit.fit_name}' has no {', '.join(overridden)} of its own, "
                "so under 'fitcontext' the runcard's would be used in its place. "
                "Remove them from the runcard."
            )

        context = dict(
            type(self)(setup, environment=self.environment).process_all_params()
        )
        from smefit.fit_result import FitResult

        assert isinstance(fit.fit_results, FitResult)
        best_fit_point = fit.fit_results.best_fit_point
        # stands in for the gradient descent of the nodes evaluated at a best fit
        context["best_fit_point"] = jnp.array(
            [best_fit_point[name] for name in context["coefficients"].free_names]
        )
        return context

    def produce_pcabasis(
        self, fit: Fit, coefficients: CoefficientGroup | None = None
    ) -> dict[str, Any]:
        """A fit in the basis of its principal components, as a namespace.

        Under ``fits::fitcontext::pcabasis`` every node takes as ``fit`` the fit
        rotated by :meth:`Fit.in_pca_basis`, so the routines reading a fit's
        posterior report on its principal components unchanged. In that basis
        ``params_to_plot`` must name components (``PC1``, ...).

        The per-source Fisher matrices are rotated too
        (:func:`smefit.fisher._fisher_in_pca_basis`), so the Fisher and global
        information routines say which sources fix each component. When no
        systematic is shared across datasets the per-source matrices add up to
        a diagonal one in this basis, and the normalised Fisher diagonals and
        the global information shares coincide.

        ``pca`` is only computed when the graph runs, so ``fit`` is handed over
        as an ``ExplicitNode`` whose result replaces it here. Its worker reads
        the unrotated fit from this namespace (``unrotated_fit``) on purpose:
        reportengine stores a result at the outermost namespace holding all of
        the node's inputs, which with ``pca`` alone would be ``fitcontext``.
        The Fisher worker takes ``unrotated_fit`` for the same reason, and
        reads the raw ``fisher_information_matrices``, since the aggregate is
        itself here.

        ``coefficients`` is taken only to refuse a namespace with no likelihood
        to take the PCA of, as ``fits::pcabasis`` is in a runcard of fits alone.
        """
        if coefficients is None:
            raise ConfigError(
                f"'pcabasis' rotates '{fit.fit_name}' by the PCA of a likelihood, "
                "and this runcard defines none here. Use it under the fit's own: "
                "'fits::fitcontext::pcabasis'."
            )
        return {
            "unrotated_fit": fit,
            "fit": ExplicitNode(_fit_in_pca_basis),
            "aggregate_fisher_information_matrices": ExplicitNode(_fisher_in_pca_basis),
        }

    def parse_interval_types(self, interval_types: str | list) -> list:
        """The credible intervals a report's bounds quote.

        A single name or a list of them, from the registry
        :meth:`Fit.confidence_bounds` accepts: ``eti`` (equal-tailed) or
        ``hdi`` (highest-density). Every bounds routine taking the key quotes one set of
        bounds per type — a list puts the types side by side in the same
        table, so different interval constructions can be compared in a single
        report. Presentation, not a property of any fit, so it is a top-level
        key read by every routine alike; when it is absent the routines
        default to ``eti``.
        """
        types = [interval_types] if isinstance(interval_types, str) else interval_types
        if not types:
            raise ConfigError("interval_types is empty: give at least one type.")
        for interval_type in types:
            if interval_type not in _INTERVAL_TYPES:
                raise ConfigError(
                    f"Unknown interval_type {interval_type!r}; expected one "
                    f"of {sorted(_INTERVAL_TYPES)}."
                )
        return list(types)

    # ------------------------------------------------------------------
    # Individual-fit producers — one free coefficient at a time
    # ------------------------------------------------------------------

    def produce_individual_fit_coefficients(
        self, coefficients: CoefficientGroup
    ) -> NSList:
        """Produce an NSList of free coefficient names for individual fits."""
        return NSList(coefficients.free_names, nskey="individual_fit_coefficient")

    def produce_individual_coefficients(
        self, coefficients: CoefficientGroup, individual_fit_coefficient: str
    ) -> CoefficientGroup:
        """Produce a single-free-parameter coefficient group for individual fits."""
        return coefficients.single_free(individual_fit_coefficient)

    def produce_individual_eft_model(
        self,
        theory: TheoryGroup,
        individual_coefficients: CoefficientGroup,
        rge_matrix: RGEMatrix | None,
        use_quad: bool = False,
    ) -> EFTModel:
        """Produce EFT model for a single-free-parameter individual fit.

        ``rge_matrix`` is required for the same reason as in
        ``produce_eft_model``.
        """
        return EFTModel(theory, individual_coefficients, use_quad, rge_matrix)

    def produce_individual_ext_chi2_func(
        self,
        individual_coefficients: CoefficientGroup,
        external_chi2: Mapping[str, Mapping[str, Any]] | None = None,
        rge: Mapping[str, Any] | None = None,
        max_scale: int | float | None = None,
    ) -> list[Chi2] | None:
        """Load and wrap external chi2 modules for a single-free-parameter individual fit.

        ``None`` without an ``external_chi2:`` block; see
        :meth:`produce_ext_chi2_func` for why the default lives here.
        """
        if external_chi2 is None:
            return None
        return load_external_chi2(
            external_chi2, individual_coefficients, rge_dict=rge, max_scale=max_scale
        )

    def produce_individual_chi2(
        self,
        individual_ext_chi2_func: Sequence[Chi2] | None,
        individual_eft_model: EFTModel | None = None,
        data: DataGroup | None = None,
        fit_covmat: jnp.ndarray | None = None,
        individual_coefficients: CoefficientGroup | None = None,
    ) -> Chi2:
        """Produce chi2 for a single-free-parameter individual fit.

        ``individual_ext_chi2_func`` has no default, unlike the other inputs,
        for the reason given in :meth:`produce_individual_ext_chi2_func`: with
        one, a module that fails to load would be dropped from the likelihood
        without a word.
        """
        return self._build_chi2_impl(
            individual_eft_model,
            data,
            fit_covmat,
            individual_ext_chi2_func,
            individual_coefficients,
        )

    def produce_individual_prior(
        self, individual_coefficients: CoefficientGroup
    ) -> Prior:
        """Produce prior for a single-free-parameter individual fit."""
        return self._build_prior_impl(individual_coefficients)

    # ------------------------------------------------------------------
    # Mass-scan producers
    # ------------------------------------------------------------------

    def produce_individual_mass_scales(
        self,
        coefficients: CoefficientGroup,
        chi2_scan_settings: Mapping[str, Any],
    ) -> NSList:
        """Produce an NSList of mass scan points from the single free coefficient's prior."""
        free_names = coefficients.free_names
        if len(free_names) != 1:
            raise ConfigError(
                "mass_scan",
                free_names,
                f"mass_scan requires exactly one free coefficient, got {len(free_names)}: {free_names}",
            )
        mass_name = free_names[0]
        n_points = chi2_scan_settings.get("n_points", 50)
        spec = coefficients.prior_specs().get(mass_name)
        if spec is not None and spec.get("dist") == "uniform":
            low, high = float(spec["low"]), float(spec["high"])
        else:
            log.warning(
                "Coefficient '%s' lacks a uniform prior; using default range [-1, 1].",
                mass_name,
            )
            low, high = -1.0, 1.0
        scan_points = np.linspace(low, high, n_points).tolist()
        return NSList(scan_points, nskey="individual_mass_scale")

    def produce_individual_mass_rge_matrix(
        self,
        rge: Mapping[str, Any],
        coefficients: CoefficientGroup,
        theory: TheoryGroup,
        individual_mass_scale: int | float,
    ) -> RGEMatrix:
        """Produce RGE matrix with init_scale set to the current mass scan point.

        Scan points are masses in TeV, matching the TeV^-2 Wilson coefficients
        they feed through the ``expr:`` constraints; ``init_scale`` is in GeV.
        """
        rge_dict = dict(rge)
        # 1e3 converts the scan point from TeV to GeV
        rge_dict["init_scale"] = 1e3 * float(individual_mass_scale)
        return build_rge_matrix(
            rge_dict=rge_dict,
            coeff_list=sorted(coefficients.names),
            theory_group=theory,
        )

    def produce_individual_mass_eft_model(
        self,
        theory: TheoryGroup,
        coefficients: CoefficientGroup,
        individual_mass_rge_matrix: RGEMatrix,
        use_quad: bool = False,
    ) -> EFTModel:
        """Produce EFT model for a single mass scan point."""
        return EFTModel(theory, coefficients, use_quad, individual_mass_rge_matrix)

    def produce_individual_mass_ext_chi2_func(
        self,
        coefficients: CoefficientGroup,
        individual_mass_scale: int | float,
        external_chi2: Mapping[str, Mapping[str, Any]] | None = None,
        rge: Mapping[str, Any] | None = None,
        max_scale: int | float | None = None,
    ) -> list[Chi2] | None:
        """Load external chi2 for a single mass scan point with init_scale overridden.

        Same TeV (scan point) -> GeV (``init_scale``) conversion as
        :meth:`produce_individual_mass_rge_matrix`. ``None`` without an
        ``external_chi2:`` block; see :meth:`produce_ext_chi2_func` for why the
        default lives here.
        """
        if external_chi2 is None:
            return None
        rge_dict = dict(rge) if rge is not None else None
        if rge_dict is not None:
            # 1e3 converts the scan point from TeV to GeV
            rge_dict["init_scale"] = 1e3 * float(individual_mass_scale)
        return load_external_chi2(
            external_chi2, coefficients, rge_dict=rge_dict, max_scale=max_scale
        )

    def produce_individual_mass_chi2(
        self,
        individual_mass_ext_chi2_func: Sequence[Chi2] | None,
        individual_mass_eft_model: EFTModel | None = None,
        data: DataGroup | None = None,
        fit_covmat: jnp.ndarray | None = None,
    ) -> Chi2:
        """Produce the total chi2 for a single mass scan point.

        ``individual_mass_ext_chi2_func`` has no default, unlike the other
        inputs, for the reason given in
        :meth:`produce_individual_mass_ext_chi2_func`: with one, a module that
        fails to load would be dropped from the likelihood without a word.
        """
        return self._build_chi2_impl(
            individual_mass_eft_model,
            data,
            fit_covmat,
            individual_mass_ext_chi2_func,
        )
