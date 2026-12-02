"""
smefit.loader.py

Loader module of smefit
"""

import json
import logging
import pathlib
from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np
import yaml

from smefit.core import Dataset, Theory
from smefit.utils import ensure_list

log = logging.getLogger(__name__)


def load_dataset(
    data_path: pathlib.Path,
    dataset_dict: Mapping[str, Any],
    keep: np.ndarray | None = None,
) -> Dataset:
    """Load dataset from given path, restricted to the points where the
    boolean mask ``keep`` is true, if given."""
    dataset_name = dataset_dict["name"]
    dataset_path = data_path / f"{dataset_name}.yaml"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset {dataset_name} not found in {data_path}")

    log.info("Loading dataset %s", dataset_name)

    stat_unc_type = dataset_dict.get("stat_unc", "current")
    syst_unc_type = dataset_dict.get("syst_unc", "current")
    for unc_type, unc_name in [
        (stat_unc_type, "stat_unc"),
        (syst_unc_type, "syst_unc"),
    ]:
        if unc_type not in ("current", "zero"):
            raise ValueError(
                f"{dataset_name}: {unc_name} must be 'current' or 'zero', got {unc_type!r}"
            )

    with open(dataset_path) as file:
        dataset = yaml.safe_load(file)

    name = dataset["dataset_name"]
    num_data = int(dataset["num_data"])

    central_values = jnp.atleast_1d(jnp.asarray(dataset["data_central"], dtype=float))
    stat_err = jnp.atleast_1d(jnp.asarray(dataset["statistical_error"], dtype=float))
    # Load systematics, ensure it's 2D array with shape (n_sys, num_data)
    # if 1D because it's a single datapoint, reshape accordingly
    syst_err = jnp.asarray(dataset["systematics"], dtype=float)

    if syst_err.size == 0:
        # no systematics at all: keep the data axis so per-point slicing works
        syst_err = jnp.zeros((0, num_data))
    elif syst_err.ndim == 1:
        # interpret as n_sys systematics for one datapoint
        syst_err = syst_err[:, None]  # (n_sys, 1)

    if stat_unc_type == "zero":
        # explicitly opt out of the statistical uncertainty for this dataset
        stat_err = jnp.zeros_like(stat_err)
        log.warning(
            "Statistical uncertainty explicitly set to zero for dataset %s",
            dataset_name,
        )
    if syst_unc_type == "zero":
        # explicitly opt out of the systematic uncertainties for this dataset
        syst_err = jnp.zeros_like(syst_err)
        log.warning(
            "Systematic uncertainties explicitly set to zero for dataset %s",
            dataset_name,
        )

    for arr, label in [
        (central_values, "data_central"),
        (stat_err, "statistical_error"),
    ]:
        if len(arr) != num_data:
            raise ValueError(
                f"{name}: {label} length {len(arr)} does not match num_data {num_data}"
            )

    sys_names = ensure_list(dataset["sys_names"])
    sys_types = ensure_list(dataset["sys_type"])

    if len(sys_names) != len(sys_types):
        raise ValueError(f"{name}: sys_names and sys_type length mismatch")

    if syst_err.shape != (len(sys_names), num_data):
        raise ValueError(
            f"{name}: systematics shape {syst_err.shape} does not match "
            f"(len(sys_names), num_data) = ({len(sys_names)}, {num_data})"
        )

    luminosity = dataset.get("luminosity", None)
    if luminosity is not None:
        if isinstance(luminosity, list):
            if len(luminosity) != num_data:
                raise ValueError(
                    f"{name}: Luminosity length {len(luminosity)} does not match num_data {num_data}"
                )
            luminosity = jnp.asarray(luminosity, dtype=float)
        elif isinstance(luminosity, (int, float)):
            luminosity = jnp.full(num_data, float(luminosity))
        else:
            raise ValueError(f"{name}: Invalid luminosity format")
    else:
        luminosity = jnp.full(num_data, jnp.nan)

    dataset = Dataset(
        name=name,
        num_data=num_data,
        central_values=central_values,
        stat_err=stat_err,
        syst_err=syst_err,
        sys_names=sys_names,
        sys_types=sys_types,
        luminosity=luminosity,
    )
    return dataset if keep is None else dataset.select(keep)


def load_scales(theory_path: pathlib.Path, dataset_name: str) -> np.ndarray:
    """The per-point energy scales (GeV) of a dataset, from its theory file.

    Read on their own, without building the predictions, so that the cut on
    them can be applied to the commondata as well as to the theory.
    """
    theory_file = theory_path / f"{dataset_name}.json"
    if not theory_file.exists():
        raise FileNotFoundError(
            f"Theory predictions for dataset {dataset_name} not found in {theory_path}"
        )
    with open(theory_file) as file:
        return np.atleast_1d(np.asarray(json.load(file)["scales"], dtype=float))


def load_theory(
    theory_path: pathlib.Path,
    dataset_dict: Mapping[str, Any],
    keep: np.ndarray | None = None,
) -> Theory:
    """Load theory predictions from given path, restricted to the points where
    the boolean mask ``keep`` is true, if given."""
    dataset_name = dataset_dict["name"]
    order = dataset_dict["order"]
    th_cov_type = dataset_dict.get("theory_cov", "current")
    theory_file = theory_path / f"{dataset_name}.json"
    if not theory_file.exists():
        raise FileNotFoundError(
            f"Theory predictions for dataset {dataset_name} not found in {theory_path}"
        )

    log.info(
        "Loading theory predictions for %s at order %s, with theory covariance type %s",
        dataset_name,
        order,
        th_cov_type,
    )

    with open(theory_file) as file:
        theory_data = json.load(file)

    # Orders are the keys holding a dict of predictions. A ValueError, not the
    # KeyError of theory_data[order]: reportengine treats a KeyError raised
    # while producing a node as "input not available" and falls back to the
    # consumer's default, so the missing order would surface somewhere else.
    available_orders = sorted(k for k, v in theory_data.items() if isinstance(v, dict))
    if order not in available_orders:
        raise ValueError(
            f"Order {order} not found in the theory predictions for dataset "
            f"{dataset_name} ({theory_file}). Available orders: "
            f"{', '.join(available_orders)}."
        )

    sm_pred = jnp.array(theory_data["best_sm"])
    if th_cov_type == "zero":
        # explicitly opt out of a theory covmat for this dataset
        sm_covmat = jnp.zeros((sm_pred.size, sm_pred.size))
    else:
        # check if the requested theory covariance type exists in the data
        if f"theory_cov_{th_cov_type}" not in theory_data:
            raise ValueError(
                f"Theory covariance type {th_cov_type} not found for dataset {dataset_name}"
            )
        sm_covmat = jnp.array(theory_data[f"theory_cov_{th_cov_type}"])
    scales = jnp.array(theory_data["scales"])
    eft_pred = theory_data[order]

    linear_keys = {key for key in eft_pred.keys() if key != "SM" and "*" not in key}
    quadratic_keys = [key for key in eft_pred.keys() if "*" in key]
    ops_in_quadratic = {op for key in quadratic_keys for op in key.split("*")}

    operators = sorted(linear_keys | ops_in_quadratic)

    theory = Theory(
        name=dataset_name,
        order=order,
        sm_pred=sm_pred,
        eft_pred=eft_pred,
        sm_covmat=sm_covmat,
        scales=scales,
        operators=operators,
    )
    return theory if keep is None else theory.select(keep)
