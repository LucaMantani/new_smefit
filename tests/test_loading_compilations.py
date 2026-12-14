"""Loading data, theory, fit_covmat and datasets_chi2 must not compile JAX code per dataset."""

import json
from types import SimpleNamespace

import jax.monitoring
import jax.numpy as jnp
import yaml

from smefit.chi2 import build_datasets_chi2
from smefit.config import smefitConfig
from smefit.core import DataGroup, TheoryGroup
from smefit.loader import load_dataset, load_theory

# jax/_src/dispatch.py: BACKEND_COMPILE_EVENT, recorded once per XLA compilation
_BACKEND_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"

_OPERATORS = ["OpA", "OpB", "OpC", "OpD", "OpE"]
N_DATASETS = 12


def _write_dataset(data_path, theory_path, k: int) -> dict:
    """Write dataset ``k``, with a shape no other dataset shares."""
    name = f"COMPILE_{k}"
    n = 11 + k  # sizes not used elsewhere in the suite, to avoid cache hits
    n_sys = 1 + k % 4
    ops = _OPERATORS[: 1 + k % len(_OPERATORS)]
    points = [float(i + 1) for i in range(n)]

    sys_names = ["UNCORR"] + [f"SHARED_{s}" for s in range(n_sys - 1)]
    sys_types = ["ADD"] + ["MULT"] * (n_sys - 1)
    commondata = {
        "dataset_name": name,
        "num_data": n,
        "data_central": points,
        "statistical_error": [0.1 * p for p in points],
        "systematics": [[0.01 * (s + 1) * p for p in points] for s in range(n_sys)],
        "sys_names": sys_names,
        "sys_type": sys_types,
        "luminosity": 100.0,
    }
    (data_path / f"{name}.yaml").write_text(yaml.dump(commondata))

    predictions = {"SM": points}
    predictions.update({op: [0.1 * p for p in points] for op in ops})
    predictions.update({f"{op}*{op}": [0.01 * p for p in points] for op in ops})
    theory = {
        "best_sm": points,
        "theory_cov_current": [
            [0.01 * p * p if i == j else 0.0 for j, p in enumerate(points)]
            for i in range(n)
        ],
        "scales": [91.0] * n,
        "LO": predictions,
    }
    (theory_path / f"{name}.json").write_text(json.dumps(theory))
    return {"name": name, "order": "LO"}


def test_loading_compilations_do_not_scale_with_datasets(tmp_path):
    data_path = tmp_path / "commondata"
    theory_path = tmp_path / "theory"
    data_path.mkdir()
    theory_path.mkdir()
    entries = [_write_dataset(data_path, theory_path, k) for k in range(N_DATASETS)]

    compilations = []

    def listener(event: str, duration: float, **kwargs) -> None:
        if event == _BACKEND_COMPILE_EVENT:
            compilations.append(duration)

    jax.monitoring.register_event_duration_secs_listener(listener)
    try:
        # canary: a fresh function always compiles, so the listener must see it
        jax.jit(lambda x: x + 1)(jnp.zeros(3))
        assert compilations, f"no {_BACKEND_COMPILE_EVENT!r} event recorded"
        compilations.clear()

        data = DataGroup([load_dataset(data_path, ds) for ds in entries])
        theory = TheoryGroup([load_theory(theory_path, ds) for ds in entries])
        fit_covmat = smefitConfig._build_fit_covmat(
            data, theory, use_t0=True, use_theory_covmat=True
        )
        # building (not evaluating) the per-dataset chi2s only reads metadata
        # off the model, so a stub stands in for an EFTModel
        model = SimpleNamespace(
            coefficients=SimpleNamespace(free_names=_OPERATORS, baseline_free=None)
        )
        build_datasets_chi2(model, data, fit_covmat)
    finally:
        jax.monitoring.unregister_event_duration_listener(listener)

    # a few compilations for the group arrays; per-dataset work would add >100
    assert (
        len(compilations) < N_DATASETS
    ), f"{len(compilations)} XLA compilations for {N_DATASETS} datasets"
