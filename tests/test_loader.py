"""Unit tests for smefit.loader — load_dataset and load_theory."""

import json

import jax.numpy as jnp
import pytest
import yaml

from smefit.api import smefitAPI
from smefit.config import smefitConfig
from smefit.loader import UNC_SCALE_KEYS, load_dataset, load_scales, load_theory

# ---------------------------------------------------------------------------
# load_dataset
# ---------------------------------------------------------------------------


def test_load_dataset_basic(fixtures_data_path):
    ds = load_dataset(fixtures_data_path, {"name": "TESTDATA"})
    assert ds.name == "TESTDATA"
    assert ds.num_data == 3
    assert jnp.allclose(ds.central_values, jnp.array([1.0, 2.0, 3.0]))
    assert jnp.allclose(ds.stat_err, jnp.array([0.1, 0.2, 0.3]))


def test_load_dataset_scalar_luminosity(fixtures_data_path):
    ds = load_dataset(fixtures_data_path, {"name": "TESTDATA"})
    assert ds.luminosity.shape == (3,)
    assert jnp.allclose(ds.luminosity, jnp.full(3, 1.5))


def test_load_dataset_list_luminosity(tmp_path):
    data = {
        "dataset_name": "TMP",
        "num_data": 3,
        "data_central": [1.0, 2.0, 3.0],
        "statistical_error": [0.1, 0.2, 0.3],
        "systematics": [[0.05, 0.10, 0.15]],
        "sys_names": ["UNCORR"],
        "sys_type": ["ADD"],
        "luminosity": [10.0, 20.0, 30.0],
    }
    (tmp_path / "TMP.yaml").write_text(yaml.dump(data))
    ds = load_dataset(tmp_path, {"name": "TMP"})
    assert jnp.allclose(ds.luminosity, jnp.array([10.0, 20.0, 30.0]))


def test_load_dataset_no_luminosity(tmp_path):
    data = {
        "dataset_name": "TMP",
        "num_data": 2,
        "data_central": [1.0, 2.0],
        "statistical_error": [0.1, 0.2],
        "systematics": [[0.05, 0.10]],
        "sys_names": ["UNCORR"],
        "sys_type": ["ADD"],
    }
    (tmp_path / "TMP.yaml").write_text(yaml.dump(data))
    ds = load_dataset(tmp_path, {"name": "TMP"})
    assert jnp.all(jnp.isnan(ds.luminosity))


def test_load_dataset_length_mismatch(tmp_path):
    data = {
        "dataset_name": "TMP",
        "num_data": 3,
        "data_central": [1.0, 2.0],  # only 2 values, but num_data=3
        "statistical_error": [0.1, 0.2, 0.3],
        "systematics": [[0.05, 0.10, 0.15]],
        "sys_names": ["UNCORR"],
        "sys_type": ["ADD"],
    }
    (tmp_path / "TMP.yaml").write_text(yaml.dump(data))
    with pytest.raises(ValueError):
        load_dataset(tmp_path, {"name": "TMP"})


def test_load_dataset_empty_systematics(tmp_path):
    data = {
        "dataset_name": "TMP",
        "num_data": 3,
        "data_central": [1.0, 2.0, 3.0],
        "statistical_error": [0.1, 0.2, 0.3],
        "systematics": [],
        "sys_names": [],
        "sys_type": [],
    }
    (tmp_path / "TMP.yaml").write_text(yaml.dump(data))
    ds = load_dataset(tmp_path, {"name": "TMP"})
    assert ds.syst_err.shape == (0, 3)
    # the data axis must survive, so per-point cuts still apply
    keep = jnp.array([True, False, True])
    assert ds.select(keep).syst_err.shape == (0, 2)
    assert load_dataset(tmp_path, {"name": "TMP"}, keep=keep).num_data == 2


def test_load_dataset_systematics_shape_mismatch(tmp_path):
    data = {
        "dataset_name": "TMP",
        "num_data": 3,
        "data_central": [1.0, 2.0, 3.0],
        "statistical_error": [0.1, 0.2, 0.3],
        "systematics": [[0.05, 0.10]],  # 2 points, but num_data=3
        "sys_names": ["UNCORR"],
        "sys_type": ["ADD"],
    }
    (tmp_path / "TMP.yaml").write_text(yaml.dump(data))
    with pytest.raises(ValueError, match="systematics shape"):
        load_dataset(tmp_path, {"name": "TMP"})


def test_load_dataset_not_found(fixtures_data_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(fixtures_data_path, {"name": "NONEXISTENT"})


def test_load_dataset_zero_stat_unc(fixtures_data_path):
    ds = load_dataset(
        fixtures_data_path, {"name": "TESTDATA", "unc_scale": {"stat": 0}}
    )
    assert jnp.allclose(ds.stat_err, jnp.zeros(3))


def test_load_dataset_zero_syst_unc(fixtures_data_path):
    ds = load_dataset(
        fixtures_data_path, {"name": "TESTDATA", "unc_scale": {"syst": 0}}
    )
    assert jnp.allclose(ds.syst_err, jnp.zeros_like(ds.syst_err))


def test_unc_scale_keys_do_not_clash_with_config_rules():
    """reportengine resolves the keys of nested runcard mappings too: one named
    after a produce_/parse_ rule is refused ('conflicts with a production rule')
    or fed to that parser."""
    rules = {
        name.split("_", 1)[1]
        for name in dir(smefitConfig)
        if name.startswith(("produce_", "parse_"))
    }
    assert not rules & set(UNC_SCALE_KEYS)


def test_unc_scale_through_reportengine(fixtures_data_path, fixtures_theory_path):
    """The block, every key set, resolves through the config and reaches both
    the data and the theory."""
    runcard = {
        "data_path": str(fixtures_data_path),
        "theory_path": str(fixtures_theory_path),
        "datasets": [{"name": "TESTDATA", "order": "NLO"}],
    }
    scaled = {
        **runcard,
        "datasets": [
            {
                "name": "TESTDATA",
                "order": "NLO",
                "unc_scale": {"stat": 0.5, "syst": 2.0, "th": 3.0},
            }
        ],
    }
    base_ds = smefitAPI.data(**runcard).datasets[0]
    ds = smefitAPI.data(**scaled).datasets[0]
    assert jnp.allclose(ds.stat_err, 0.5 * base_ds.stat_err)
    assert jnp.allclose(ds.syst_err, 2.0 * base_ds.syst_err)
    base_th = smefitAPI.theory(**runcard).theories[0]
    th = smefitAPI.theory(**scaled).theories[0]
    assert jnp.allclose(th.sm_covmat, 9.0 * base_th.sm_covmat)


def test_load_dataset_unc_scale(fixtures_data_path):
    base = load_dataset(fixtures_data_path, {"name": "TESTDATA"})
    ds = load_dataset(
        fixtures_data_path,
        {"name": "TESTDATA", "unc_scale": {"stat": 0.5, "syst": 2}},
    )
    assert jnp.allclose(ds.stat_err, 0.5 * base.stat_err)
    assert jnp.allclose(ds.syst_err, 2.0 * base.syst_err)
    assert jnp.allclose(ds.central_values, base.central_values)


def test_load_dataset_unc_scale_theory_only_leaves_data_alone(fixtures_data_path):
    base = load_dataset(fixtures_data_path, {"name": "TESTDATA"})
    ds = load_dataset(
        fixtures_data_path, {"name": "TESTDATA", "unc_scale": {"th": 3.0}}
    )
    assert jnp.allclose(ds.stat_err, base.stat_err)
    assert jnp.allclose(ds.syst_err, base.syst_err)


@pytest.mark.parametrize(
    "block, match",
    [
        ({"stat": -1.0}, "non-negative"),
        ({"syst": "big"}, "non-negative"),
        ({"stat": True}, "non-negative"),
        ({"stat": float("nan")}, "non-negative"),
        ({"stats": 2.0}, "unknown unc_scale keys"),
        (2.0, "must be a mapping"),
    ],
)
def test_load_dataset_invalid_unc_scale(fixtures_data_path, block, match):
    with pytest.raises(ValueError, match=match):
        load_dataset(fixtures_data_path, {"name": "TESTDATA", "unc_scale": block})


# ---------------------------------------------------------------------------
# load_theory
# ---------------------------------------------------------------------------


def test_load_theory_basic(fixtures_theory_path):
    ds = {"name": "TESTDATA", "order": "NLO"}
    th = load_theory(fixtures_theory_path, ds)
    assert th.name == "TESTDATA"
    assert jnp.allclose(th.sm_pred, jnp.array([10.0, 20.0, 30.0]))
    # operators must be sorted
    assert th.operators == sorted(th.operators)


def test_load_theory_operators_from_quadratic(fixtures_theory_path):
    # TESTDATA.json has OpA*OpB in NLO; both must appear in operators
    ds = {"name": "TESTDATA", "order": "NLO"}
    th = load_theory(fixtures_theory_path, ds)
    assert "OpA" in th.operators
    assert "OpB" in th.operators


def test_load_theory_missing_cov_type(fixtures_theory_path):
    with pytest.raises(ValueError):
        load_theory(
            fixtures_theory_path,
            {"name": "TESTDATA", "order": "NLO", "theory_cov": "nonexistent"},
        )


def test_load_theory_missing_order(fixtures_theory_path):
    """A missing order raises a ValueError naming the dataset and the orders
    the file does have; a KeyError would be swallowed by reportengine."""
    with pytest.raises(ValueError, match="NLO_QCD.*TESTDATA") as err:
        load_theory(fixtures_theory_path, {"name": "TESTDATA", "order": "NLO_QCD"})
    assert "Available orders: NLO." in str(err.value)


def test_load_theory_unc_scale_squares_into_covmat(fixtures_theory_path):
    entry = {"name": "TESTDATA", "order": "NLO"}
    base = load_theory(fixtures_theory_path, entry)
    th = load_theory(fixtures_theory_path, {**entry, "unc_scale": {"th": 3.0}})
    assert jnp.allclose(th.sm_covmat, 9.0 * base.sm_covmat)
    assert jnp.allclose(th.sm_pred, base.sm_pred)
    # stat/syst factors do not touch the theory side
    th = load_theory(fixtures_theory_path, {**entry, "unc_scale": {"stat": 3.0}})
    assert jnp.allclose(th.sm_covmat, base.sm_covmat)


def test_load_theory_zero_cov_type(fixtures_theory_path):
    # "zero" opts out of a theory covmat, even though "theory_cov_zero" is not in the JSON
    th = load_theory(
        fixtures_theory_path, {"name": "TESTDATA", "order": "NLO", "theory_cov": "zero"}
    )
    assert th.sm_covmat.shape == (3, 3)
    assert jnp.allclose(th.sm_covmat, jnp.zeros((3, 3)))


def test_load_theory_not_found(fixtures_theory_path):
    with pytest.raises(FileNotFoundError):
        load_theory(fixtures_theory_path, {"name": "NONEXISTENT", "order": "NLO"})


# ---------------------------------------------------------------------------
# load_scales
# ---------------------------------------------------------------------------


def test_load_scales(fixtures_theory_path):
    scales = load_scales(fixtures_theory_path, "TESTDATA")
    assert scales.tolist() == [100.0, 100.0, 100.0]


def test_load_scales_not_found(fixtures_theory_path):
    with pytest.raises(FileNotFoundError, match="NONEXISTENT"):
        load_scales(fixtures_theory_path, "NONEXISTENT")
