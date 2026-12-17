"""Unit tests for smefit/config.py."""

import inspect
import json
import logging
import os
from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import pytest
import yaml
from reportengine.configparser import BadInputType, ConfigError, ExplicitNode
from reportengine.namespaces import NSList

from smefit import credible_intervals, figures, tables
from smefit.blackjax_samplers import BJ_ALGORITHM_SETTINGS, BJ_SHARED_SETTINGS
from smefit.chi2 import Chi2
from smefit.config import smefitConfig
from smefit.core import (
    Coefficient,
    CoefficientGroup,
    DataGroup,
    Dataset,
    Theory,
    TheoryGroup,
)
from smefit.latex_labels import default_latex_labels
from smefit.model import EFTModel
from smefit.priors import Prior
from smefit.whitening import (
    _whitening_baseline_shift,
    _whitening_gradient_descent_shift,
)

# ---------------------------------------------------------------------------
# Fixture: bare smefitConfig instance (no reportengine DAG)
# ---------------------------------------------------------------------------


@pytest.fixture
def cfg(tmp_path):
    """smefitConfig instance created via __new__, bypassing reportengine's __init__."""
    c = smefitConfig.__new__(smefitConfig)
    c.output_path = tmp_path
    return c


# ---------------------------------------------------------------------------
# parse_data_path / parse_theory_path
# ---------------------------------------------------------------------------


def test_parse_data_path_valid(cfg, tmp_path):
    result = cfg.parse_data_path(str(tmp_path))
    assert result == tmp_path


def test_parse_data_path_missing(cfg, tmp_path):
    missing = str(tmp_path / "nonexistent")
    with pytest.raises(ValueError, match="does not exist"):
        cfg.parse_data_path(missing)


def test_parse_data_path_prefix_resolved(cfg, tmp_path):
    (tmp_path / "smefit_database" / "commondata").mkdir(parents=True)
    with patch(
        "smefit.paths.load_user_paths",
        return_value={"smefit_database": str(tmp_path / "smefit_database")},
    ):
        result = cfg.parse_data_path("smefit_database/commondata")
    assert result == tmp_path / "smefit_database" / "commondata"


def test_parse_data_path_prefix_missing_key(cfg):
    with patch("smefit.paths.load_user_paths", return_value={}):
        with pytest.raises(ValueError, match="smefit_setup_local"):
            cfg.parse_data_path("smefit_database/commondata")


def test_parse_theory_path_valid(cfg, tmp_path):
    result = cfg.parse_theory_path(str(tmp_path))
    assert result == tmp_path


def test_parse_theory_path_missing(cfg, tmp_path):
    missing = str(tmp_path / "nonexistent")
    with pytest.raises(ValueError, match="does not exist"):
        cfg.parse_theory_path(missing)


def test_parse_theory_path_prefix_resolved(cfg, tmp_path):
    (tmp_path / "smefit_database" / "theory").mkdir(parents=True)
    with patch(
        "smefit.paths.load_user_paths",
        return_value={"smefit_database": str(tmp_path / "smefit_database")},
    ):
        result = cfg.parse_theory_path("smefit_database/theory")
    assert result == tmp_path / "smefit_database" / "theory"


def test_parse_theory_path_prefix_missing_key(cfg):
    with patch("smefit.paths.load_user_paths", return_value={}):
        with pytest.raises(ValueError, match="smefit_setup_local"):
            cfg.parse_theory_path("smefit_database/theory")


# ---------------------------------------------------------------------------
# parse_coefficients
# ---------------------------------------------------------------------------


def test_parse_coefficients_builds_group(cfg):
    raw = {
        "OpA": {"free": True, "prior": {"dist": "uniform", "low": -1.0, "high": 1.0}},
        "OpB": {"free": False, "value": 2.0},
    }
    group = cfg.parse_coefficients(raw)
    assert isinstance(group, CoefficientGroup)
    assert "OpA" in group.free_names
    assert "OpB" not in group.free_names


def test_parse_coefficients_with_valid_expr(cfg):
    raw = {
        "OpA": {"free": True, "prior": {"dist": "uniform", "low": -1.0, "high": 1.0}},
        "OpC": {"free": False, "vars": ["OpA"], "expr": "OpA**2"},
    }
    group = cfg.parse_coefficients(raw)
    assert "OpC" in group.names
    assert "OpC" not in group.free_names


def test_parse_coefficients_invalid_vars_raises(cfg):
    """vars may not reference another expression coefficient."""
    raw = {
        "OpA": {"free": True, "prior": {"dist": "uniform", "low": -1.0, "high": 1.0}},
        "OpB": {"free": False, "vars": ["OpA"], "expr": "OpA**2"},
        "OpC": {"free": False, "vars": ["OpB"], "expr": "OpB**2"},
    }
    with pytest.raises(
        ValueError, match="must be a free coefficient or a fixed coefficient"
    ):
        cfg.parse_coefficients(raw)


# ---------------------------------------------------------------------------
# parse_rge
# ---------------------------------------------------------------------------


def test_parse_rge_valid(cfg):
    rge = {"init_scale": 1000.0, "obs_scale": "dynamic"}
    result = cfg.parse_rge(rge)
    assert result == rge


def test_parse_rge_resolves_rg_matrix_given_as_a_fit_name(cfg, tmp_path):
    fit_dir = tmp_path / "fits" / "my_fit"
    fit_dir.mkdir(parents=True)
    (fit_dir / "rge_matrix.pkl").write_bytes(b"")
    with patch(
        "smefit.paths.load_user_paths",
        return_value={"smefit_results": str(tmp_path)},
    ):
        result = cfg.parse_rge({"init_scale": 1000.0, "rg_matrix": "my_fit"})

    assert result["rg_matrix"] == str(fit_dir / "rge_matrix.pkl")


def test_parse_rge_unknown_rg_matrix_raises(cfg, tmp_path):
    with patch(
        "smefit.paths.load_user_paths",
        return_value={"smefit_results": str(tmp_path)},
    ), patch("smefit.paths.fetch_fit_if_missing"):
        with pytest.raises(ConfigError, match="no_such_fit"):
            cfg.parse_rge({"init_scale": 1000.0, "rg_matrix": "no_such_fit"})


def test_parse_rge_missing_init_scale_raises(cfg):
    with pytest.raises(ConfigError):
        cfg.parse_rge({"obs_scale": "dynamic"})


def test_parse_rge_invalid_obs_scale_raises(cfg):
    with pytest.raises(ConfigError):
        cfg.parse_rge({"init_scale": 1000.0, "obs_scale": "bad_value"})


def test_parse_rge_fixed_obs_scale_ok(cfg):
    rge = {"init_scale": 1000.0, "obs_scale": 91.2}
    result = cfg.parse_rge(rge)
    assert result["obs_scale"] == 91.2


def test_parse_rge_invalid_smeft_accuracy_raises(cfg):
    with pytest.raises(ConfigError):
        cfg.parse_rge({"init_scale": 1000.0, "smeft_accuracy": "bad_value"})


def test_parse_rge_invalid_yukawa_raises(cfg):
    with pytest.raises(ConfigError):
        cfg.parse_rge({"init_scale": 1000.0, "yukawa": "bad_value"})


def test_parse_rge_valid_yukawas_accepted(cfg):
    for yukawa in ("top", "none", "full"):
        result = cfg.parse_rge({"init_scale": 1000.0, "yukawa": yukawa})
        assert result["yukawa"] == yukawa


# ---------------------------------------------------------------------------
# produce_rge_matrix
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_rge_matrix():
    """Stand-in for an RGEMatrix — produce_rge_matrix only logs and writes it."""
    matrix = MagicMock()
    matrix.stacked_mats.shape = (1, 3, 2)
    matrix.obs_operators = ["Op1", "Op2", "Op3"]
    return matrix


def test_produce_rge_matrix_builds_writes_and_returns(
    cfg, theory_a, fake_rge_matrix, monkeypatch
):
    """The node sorts the coefficient names, builds, then writes to output_path."""
    from smefit import config as config_mod

    build = MagicMock(return_value=fake_rge_matrix)
    monkeypatch.setattr(config_mod, "build_rge_matrix", build)

    theory = TheoryGroup([theory_a])
    coefficients = CoefficientGroup(
        [Coefficient(name="OpB", free=True), Coefficient(name="OpA", free=True)]
    )
    rge = {"init_scale": 1000.0, "obs_scale": "dynamic"}

    result = cfg.produce_rge_matrix(coefficients, theory, rge, cfg.output_path)

    assert result is fake_rge_matrix
    build.assert_called_once_with(
        rge_dict=rge, coeff_list=["OpA", "OpB"], theory_group=theory
    )
    fake_rge_matrix.write.assert_called_once_with(cfg.output_path)


def test_produce_rge_matrix_caching(cfg, theory_a, fake_rge_matrix, monkeypatch):
    """The matrix is expensive, so it is built once and reused."""
    from smefit import config as config_mod

    build = MagicMock(return_value=fake_rge_matrix)
    monkeypatch.setattr(config_mod, "build_rge_matrix", build)

    theory = TheoryGroup([theory_a])
    coefficients = CoefficientGroup([Coefficient(name="OpA", free=True)])
    rge = {"init_scale": 1000.0}

    first = cfg.produce_rge_matrix(coefficients, theory, rge, cfg.output_path)
    second = cfg.produce_rge_matrix(coefficients, theory, rge, cfg.output_path)

    assert first is second
    assert build.call_count == 1


def test_produce_rge_matrix_cached_per_coefficients(cfg, theory_a, monkeypatch):
    """Another fit's coefficients get a matrix of their own, not the cached one."""
    from smefit import config as config_mod

    build = MagicMock(side_effect=lambda **kwargs: MagicMock())
    monkeypatch.setattr(config_mod, "build_rge_matrix", build)

    theory = TheoryGroup([theory_a])
    rge = {"init_scale": 1000.0}
    first = cfg.produce_rge_matrix(
        CoefficientGroup([Coefficient(name="OpA", free=True)]), theory, rge
    )
    second = cfg.produce_rge_matrix(
        CoefficientGroup([Coefficient(name="OpB", free=True)]), theory, rge
    )

    assert first is not second
    assert build.call_count == 2


# ---------------------------------------------------------------------------
# produce_rge_matrix / rge_matrix as a required dependency
#
# output_path is a reportengine *environment* attribute, supplied by the CLI's
# -o flag and absent under smefitAPI. It used to be a required parameter of
# produce_rge_matrix (for a disk-cache side effect only), so under the API the
# node could not resolve -- and produce_eft_model's `rge_matrix=None` default
# let reportengine swallow that failure, silently building a chi2 with no RGE
# running. These tests pin both halves of the fix.
# ---------------------------------------------------------------------------


def test_produce_rge_matrix_none_without_rge_block(cfg):
    """No `rge:` in the runcard is the one legitimate reason for an empty matrix."""
    assert cfg.produce_rge_matrix(MagicMock(), MagicMock()) is None


def test_produce_rge_matrix_output_path_is_optional():
    """output_path only drives the disk cache, so it must not be required."""
    params = inspect.signature(smefitConfig.produce_rge_matrix).parameters
    assert params["output_path"].default is None
    assert params["rge"].default is None
    # the physics inputs stay required, so a real failure there is still loud
    assert params["coefficients"].default is inspect.Parameter.empty
    assert params["theory"].default is inspect.Parameter.empty


@pytest.mark.parametrize(
    "method", ["produce_eft_model", "produce_individual_eft_model"]
)
def test_eft_model_requires_rge_matrix(method):
    """A default here would let reportengine swallow a failed rge_matrix build."""
    param = inspect.signature(getattr(smefitConfig, method)).parameters["rge_matrix"]
    assert param.default is inspect.Parameter.empty


def test_produce_rge_matrix_skips_save_without_output_path(
    cfg, fake_rge_matrix, monkeypatch
):
    """With no output folder the matrix is computed but not cached to disk."""
    from smefit import config as config_mod

    monkeypatch.setattr(
        config_mod, "build_rge_matrix", MagicMock(return_value=fake_rge_matrix)
    )
    rge = {"init_scale": 1000.0, "obs_scale": "dynamic"}

    result = cfg.produce_rge_matrix(MagicMock(), MagicMock(), rge=rge, output_path=None)

    assert result is fake_rge_matrix
    fake_rge_matrix.write.assert_not_called()


def test_produce_rge_matrix_saves_with_output_path(
    cfg, tmp_path, fake_rge_matrix, monkeypatch
):
    """The CLI contract -- <output>/rge_matrix.pkl -- is unchanged."""
    from smefit import config as config_mod

    monkeypatch.setattr(
        config_mod, "build_rge_matrix", MagicMock(return_value=fake_rge_matrix)
    )
    rge = {"init_scale": 1000.0, "obs_scale": "dynamic"}

    cfg.produce_rge_matrix(MagicMock(), MagicMock(), rge=rge, output_path=tmp_path)

    fake_rge_matrix.write.assert_called_once_with(tmp_path)


def test_produce_rge_matrix_save_does_not_depend_on_request_order(
    cfg, tmp_path, fake_rge_matrix, monkeypatch
):
    """A request without an output folder that builds the matrix first does
    not stop a later one with a folder from writing it."""
    from smefit import config as config_mod

    build = MagicMock(return_value=fake_rge_matrix)
    monkeypatch.setattr(config_mod, "build_rge_matrix", build)
    coefficients, theory = MagicMock(), MagicMock()
    rge = {"init_scale": 1000.0, "obs_scale": "dynamic"}

    cfg.produce_rge_matrix(coefficients, theory, rge=rge, output_path=None)
    cfg.produce_rge_matrix(coefficients, theory, rge=rge, output_path=tmp_path)

    assert build.call_count == 1
    fake_rge_matrix.write.assert_called_once_with(tmp_path)


# ---------------------------------------------------------------------------
# parse_ultranest_settings
# ---------------------------------------------------------------------------


def test_parse_ultranest_defaults(cfg, tmp_path):
    result = cfg.parse_ultranest_settings({}, tmp_path)
    assert result["ultranest_seed"] == 123456
    assert result["sampler_plot"] is False
    assert result["ReactiveNS_settings"]["resume"] == "overwrite"
    assert result["ReactiveNS_settings"]["vectorized"] is False
    assert "ultranest_logs" in result["ReactiveNS_settings"]["log_dir"]


def test_parse_ultranest_resume_false_becomes_overwrite(cfg, tmp_path):
    settings = {"ReactiveNS_settings": {"resume": False}}
    result = cfg.parse_ultranest_settings(settings, tmp_path)
    assert result["ReactiveNS_settings"]["resume"] == "overwrite"


def test_parse_ultranest_resume_true_existing_dir(cfg, tmp_path):
    log_dir = str(tmp_path / "ultranest_logs")
    os.makedirs(log_dir)
    settings = {"ReactiveNS_settings": {"log_dir": log_dir, "resume": True}}
    result = cfg.parse_ultranest_settings(settings, tmp_path)
    assert result["ReactiveNS_settings"]["resume"] is True


def test_parse_ultranest_resume_missing_dir_raises(cfg, tmp_path):
    missing_dir = str(tmp_path / "no_such_dir")
    settings = {"ReactiveNS_settings": {"log_dir": missing_dir, "resume": True}}
    with pytest.raises(FileNotFoundError):
        cfg.parse_ultranest_settings(settings, tmp_path)


def test_parse_ultranest_no_output_path_still_parses(cfg):
    """Under the smefit API there is no output folder: parsing must still resolve.

    log_dir has nothing to be derived from and is left as None, so a runcard
    that actually runs the sampler this way has to set it explicitly.
    """
    result = cfg.parse_ultranest_settings({}, output_path=None)
    assert result["ReactiveNS_settings"]["log_dir"] is None
    assert result["ReactiveNS_settings"]["resume"] == "overwrite"


def test_parse_ultranest_no_output_path_explicit_log_dir(cfg, tmp_path):
    log_dir = str(tmp_path / "my_logs")
    settings = {"ReactiveNS_settings": {"log_dir": log_dir}}
    result = cfg.parse_ultranest_settings(settings, output_path=None)
    assert result["ReactiveNS_settings"]["log_dir"] == log_dir


# ---------------------------------------------------------------------------
# parse_blackjax_settings
# ---------------------------------------------------------------------------


def test_parse_blackjax_defaults(cfg, tmp_path):
    result = cfg.parse_blackjax_settings({}, tmp_path)
    assert result["algorithm"] == "nested_sampling"
    assert result["n_live"] == 500
    assert result["log_precision"] == -2
    assert result["seed"] == 0
    assert "blackjax_logs" in result["log_dir"]
    # NUTS defaults are always present; num_chains * num_samples == the default n_samples
    assert result["num_chains"] * result["num_samples"] == 10000
    assert result["num_warmup"] == 1000


def test_parse_blackjax_custom_values(cfg, tmp_path):
    settings = {"n_live": 200, "seed": 42}
    result = cfg.parse_blackjax_settings(settings, tmp_path)
    assert result["n_live"] == 200
    assert result["seed"] == 42
    assert result["num_chains"] == 4  # still default


def test_parse_blackjax_nuts_custom_values(cfg, tmp_path):
    settings = {"algorithm": "nuts", "num_chains": 2, "target_acceptance_rate": 0.95}
    result = cfg.parse_blackjax_settings(settings, tmp_path)
    assert result["algorithm"] == "nuts"
    assert result["num_chains"] == 2
    assert result["target_acceptance_rate"] == 0.95


def test_parse_blackjax_unknown_algorithm_raises(cfg, tmp_path):
    with pytest.raises(ConfigError):
        cfg.parse_blackjax_settings({"algorithm": "metropolis"}, tmp_path)


def test_parse_blackjax_warns_on_irrelevant_key(cfg, tmp_path, caplog):
    with caplog.at_level("WARNING"):
        cfg.parse_blackjax_settings({"algorithm": "nuts", "n_live": 100}, tmp_path)
    assert any("not used by algorithm 'nuts'" in m for m in caplog.messages)


def test_parse_blackjax_relevant_key_does_not_warn(cfg, tmp_path, caplog):
    """The mirror case: n_live belongs to nested_sampling, so it must not warn."""
    with caplog.at_level("WARNING"):
        cfg.parse_blackjax_settings({"n_live": 100}, tmp_path)
    assert not any("not used by algorithm" in m for m in caplog.messages)


def test_parse_blackjax_log_dir_does_not_warn(cfg, tmp_path, caplog):
    """log_dir used to be defaulted but missing from known_keys, so setting it warned."""
    with caplog.at_level("WARNING"):
        result = cfg.parse_blackjax_settings({"log_dir": str(tmp_path)}, tmp_path)

    assert result["log_dir"] == str(tmp_path)
    assert not any("not known" in m for m in caplog.messages)


def test_parse_blackjax_known_keys_cover_all_algorithm_settings(cfg, tmp_path, caplog):
    """Guard: the literal known_keys set in parse_blackjax_settings must stay in
    step with BJ_SHARED_SETTINGS/BJ_ALGORITHM_SETTINGS in smefit.blackjax_samplers.

    The literal has to stay inline (generate_skill_reference.py AST-extracts it),
    so nothing but this test keeps the two definitions from drifting apart.
    """
    every_key = set(BJ_SHARED_SETTINGS).union(*BJ_ALGORITHM_SETTINGS.values())
    settings = {k: 1 for k in every_key}
    settings["algorithm"] = "nuts"
    settings["log_dir"] = str(tmp_path)

    with caplog.at_level("WARNING"):
        cfg.parse_blackjax_settings(settings, tmp_path)

    assert not any("not known" in m for m in caplog.messages)


def test_parse_blackjax_no_output_path_still_parses(cfg):
    """Same as ultranest: no output folder means log_dir is left as None."""
    result = cfg.parse_blackjax_settings({}, output_path=None)
    assert result["log_dir"] is None
    assert result["n_live"] == 500  # the rest of the block still parses


def test_parse_blackjax_no_output_path_explicit_log_dir(cfg, tmp_path):
    log_dir = str(tmp_path / "my_logs")
    result = cfg.parse_blackjax_settings({"log_dir": log_dir}, output_path=None)
    assert result["log_dir"] == log_dir


def test_parse_blackjax_log_dir_is_a_known_key(cfg, tmp_path, caplog):
    """log_dir is the escape hatch when there is no output folder, so it must
    not be reported as an unknown key."""
    with caplog.at_level("WARNING"):
        cfg.parse_blackjax_settings({"log_dir": str(tmp_path)}, tmp_path)
    assert "not known" not in caplog.text


# ---------------------------------------------------------------------------
# produce_data / produce_theory caching
# ---------------------------------------------------------------------------

_TESTDATA = [{"name": "TESTDATA", "order": "NLO"}]
# data and theory are cached on the identity of scale_masks: share one, uncut
_NO_CUT: dict = {}


def test_produce_data_caching(cfg, fixtures_data_path):
    first = cfg.produce_data(_TESTDATA, fixtures_data_path, _NO_CUT)
    second = cfg.produce_data(_TESTDATA, fixtures_data_path, _NO_CUT)
    assert first is second


def test_produce_data_cached_per_data_path(cfg, fixtures_data_path, tmp_path):
    """Another data_path gets a DataGroup of its own, not the cached one."""
    shifted = tmp_path / "commondata"
    shifted.mkdir()
    dataset = yaml.safe_load((fixtures_data_path / "TESTDATA.yaml").read_text())
    dataset["data_central"] = [3.0, 1.0, 5.0]
    (shifted / "TESTDATA.yaml").write_text(yaml.dump(dataset))

    first = cfg.produce_data(_TESTDATA, fixtures_data_path, _NO_CUT)
    second = cfg.produce_data(_TESTDATA, shifted, _NO_CUT)

    assert first is not second
    assert not jnp.allclose(first.cv, second.cv)


def test_produce_theory_caching(cfg, fixtures_theory_path):
    first = cfg.produce_theory(_TESTDATA, fixtures_theory_path, _NO_CUT)
    second = cfg.produce_theory(_TESTDATA, fixtures_theory_path, _NO_CUT)
    assert first is second


def test_produce_theory_cached_per_theory_path(cfg, fixtures_theory_path, tmp_path):
    """Another theory_path gets a TheoryGroup of its own, not the cached one."""
    other = tmp_path / "theory"
    other.mkdir()
    (other / "TESTDATA.json").write_text(
        (fixtures_theory_path / "TESTDATA.json").read_text()
    )

    first = cfg.produce_theory(_TESTDATA, fixtures_theory_path, _NO_CUT)
    second = cfg.produce_theory(_TESTDATA, other, _NO_CUT)

    assert first is not second


# ---------------------------------------------------------------------------
# produce_fit_covmat
# ---------------------------------------------------------------------------


def test_produce_fit_covmat_exp(cfg, dataset_a, theory_a):
    data = DataGroup([dataset_a])
    theory = TheoryGroup([theory_a])
    covmat = cfg.produce_fit_covmat(data, theory)
    assert covmat.shape == (3, 3)


def test_produce_fit_covmat_with_theory_covmat(cfg, dataset_a, theory_a):
    data = DataGroup([dataset_a])
    theory = TheoryGroup([theory_a])
    covmat_no_th = cfg.produce_fit_covmat(data, theory, use_theory_covmat=False)
    # the same config: the cache is keyed on the flags too
    covmat_with_th = cfg.produce_fit_covmat(data, theory, use_theory_covmat=True)
    # adding sm_covmat makes entries larger
    assert jnp.all(covmat_with_th >= covmat_no_th)


def test_produce_fit_covmat_caching(cfg, dataset_a, theory_a):
    data = DataGroup([dataset_a])
    theory = TheoryGroup([theory_a])
    result1 = cfg.produce_fit_covmat(data, theory)
    result2 = cfg.produce_fit_covmat(data, theory)
    assert result1 is result2


def test_produce_fit_covmat_cached_per_data(
    cfg, dataset_a, dataset_b, theory_a, theory_b
):
    """Another fit's datasets get a covariance of their own, not the cached one."""
    first = cfg.produce_fit_covmat(DataGroup([dataset_a]), TheoryGroup([theory_a]))
    second = cfg.produce_fit_covmat(DataGroup([dataset_b]), TheoryGroup([theory_b]))
    assert first is not second


def test_cached_keeps_identity_keyed_inputs_alive(cfg):
    """An ``id`` key is only unique while its object lives, so the entry holds it.

    Otherwise a temporary input could be freed and its address reused by the
    next one, which would then be handed the first one's cached value.
    """
    first_input = object()
    first_id = id(first_input)
    cfg._cached("resource", (), lambda: "first", by_identity=(first_input,))
    del first_input
    # still alive: no new object can take its id
    assert all(id(object()) != first_id for _ in range(1000))
    second = cfg._cached("resource", (), lambda: "second", by_identity=(object(),))
    assert second == "second"


def test_produce_fit_covmat_name_mismatch_raises(cfg, dataset_a, theory_b):
    data = DataGroup([dataset_a])
    theory = TheoryGroup([theory_b])
    with pytest.raises(ValueError, match="different datasets"):
        cfg.produce_fit_covmat(data, theory)


def test_produce_pseudodata_size_mismatch_raises(cfg, dataset_a, theory_a):
    # the projection slices the theory by data offsets: a 2-point dataset
    # against 3 predictions must be refused, not silently truncated
    data = DataGroup([dataset_a.select(jnp.array([True, True, False]))])
    theory = TheoryGroup([theory_a])
    settings = cfg.parse_pseudodata_settings({})
    with pytest.raises(ValueError, match="DS_A: 2 data vs 3 theory points"):
        cfg.produce_pseudodata(data, theory, settings, scale_masks={})


def test_produce_fit_covmat_singular_dataset_raises(cfg, dataset_a, theory_a):
    # zero out DS_A's stat and syst uncertainties, and its theory covmat: its
    # diagonal block becomes all zeros, i.e. singular
    zero_dataset = Dataset(
        name=dataset_a.name,
        num_data=dataset_a.num_data,
        central_values=dataset_a.central_values,
        stat_err=jnp.zeros_like(dataset_a.stat_err),
        syst_err=jnp.zeros_like(dataset_a.syst_err),
        sys_names=dataset_a.sys_names,
        sys_types=dataset_a.sys_types,
        luminosity=dataset_a.luminosity,
    )
    zero_theory = Theory(
        name=theory_a.name,
        order=theory_a.order,
        sm_pred=theory_a.sm_pred,
        eft_pred=theory_a.eft_pred,
        sm_covmat=jnp.zeros_like(theory_a.sm_covmat),
        scales=theory_a.scales,
        operators=list(theory_a.operators),
    )
    data = DataGroup([zero_dataset])
    theory = TheoryGroup([zero_theory])
    with pytest.raises(ValueError, match="singular.*DS_A"):
        cfg.produce_fit_covmat(data, theory, use_theory_covmat=True)


def test_produce_fit_covmat_lists_all_singular_datasets(
    cfg, dataset_a, dataset_b, theory_a, theory_b
):
    # zero out both DS_A and DS_B (stat, syst, and theory covmat), leaving
    # nothing else in the fit: both blocks are singular and should be listed
    zero_dataset_a = Dataset(
        name=dataset_a.name,
        num_data=dataset_a.num_data,
        central_values=dataset_a.central_values,
        stat_err=jnp.zeros_like(dataset_a.stat_err),
        syst_err=jnp.zeros_like(dataset_a.syst_err),
        sys_names=dataset_a.sys_names,
        sys_types=dataset_a.sys_types,
        luminosity=dataset_a.luminosity,
    )
    zero_dataset_b = Dataset(
        name=dataset_b.name,
        num_data=dataset_b.num_data,
        central_values=dataset_b.central_values,
        stat_err=jnp.zeros_like(dataset_b.stat_err),
        syst_err=jnp.zeros_like(dataset_b.syst_err),
        sys_names=dataset_b.sys_names,
        sys_types=dataset_b.sys_types,
        luminosity=dataset_b.luminosity,
    )
    zero_theory_a = Theory(
        name=theory_a.name,
        order=theory_a.order,
        sm_pred=theory_a.sm_pred,
        eft_pred=theory_a.eft_pred,
        sm_covmat=jnp.zeros_like(theory_a.sm_covmat),
        scales=theory_a.scales,
        operators=list(theory_a.operators),
    )
    zero_theory_b = Theory(
        name=theory_b.name,
        order=theory_b.order,
        sm_pred=theory_b.sm_pred,
        eft_pred=theory_b.eft_pred,
        sm_covmat=jnp.zeros_like(theory_b.sm_covmat),
        scales=theory_b.scales,
        operators=list(theory_b.operators),
    )
    data = DataGroup([zero_dataset_a, zero_dataset_b])
    theory = TheoryGroup([zero_theory_a, zero_theory_b])
    with pytest.raises(ValueError, match="DS_A") as exc_info:
        cfg.produce_fit_covmat(data, theory, use_theory_covmat=True)
    assert "DS_B" in str(exc_info.value)


# ---------------------------------------------------------------------------
# _build_chi2_impl
# ---------------------------------------------------------------------------


def test_build_chi2_no_data_no_ext_raises(cfg):
    with pytest.raises(ConfigError):
        cfg._build_chi2_impl()


def test_build_chi2_base_only(cfg):
    mock_eft = MagicMock()
    mock_eft.coefficients.free_names = ["OpA"]
    mock_data = MagicMock()
    mock_data.num_data = 5

    with patch("smefit.config.build_chi2", return_value=lambda c: jnp.sum(c**2)):
        result = cfg._build_chi2_impl(
            eft_model=mock_eft, data=mock_data, fit_covmat=jnp.eye(3)
        )
    assert isinstance(result, Chi2)
    assert result.num_data == 5
    assert not result.has_external


def test_build_chi2_ext_only(cfg):
    ext = Chi2(lambda c: jnp.sum(c**2), param_names=["OpA"], num_data=7)
    result = cfg._build_chi2_impl(ext_chi2_func=[ext])
    assert isinstance(result, Chi2)
    assert result.num_data == 7
    assert result.has_external
    assert float(result(jnp.array([2.0]))) == pytest.approx(4.0)


def test_build_chi2_baseline_from_coefficients(cfg):
    """baseline flows from the coefficients node into the Chi2 (base-only path)."""
    prior = {"dist": "uniform", "low": -1.0, "high": 1.0}
    coefficients = CoefficientGroup(
        [
            Coefficient(name="OpA", free=True, prior=prior, baseline_value=0.7),
            Coefficient(name="OpB", free=True, prior=prior, baseline_value=-0.3),
        ]
    )
    mock_eft = MagicMock()
    mock_eft.coefficients.free_names = ["OpA", "OpB"]
    mock_data = MagicMock()
    mock_data.num_data = 5

    with patch("smefit.config.build_chi2", return_value=lambda c: jnp.sum(c**2)):
        result = cfg._build_chi2_impl(
            eft_model=mock_eft,
            data=mock_data,
            fit_covmat=jnp.eye(3),
            coefficients=coefficients,
        )
    assert jnp.allclose(result.baseline, jnp.array([0.7, -0.3]))


def test_build_chi2_ext_only_baseline_from_coefficients(cfg):
    """External-chi2-only fits still honor baseline_value (no eft_model)."""
    prior = {"dist": "uniform", "low": -1.0, "high": 1.0}
    coefficients = CoefficientGroup(
        [Coefficient(name="OpA", free=True, prior=prior, baseline_value=1.5)]
    )
    ext = Chi2(lambda c: jnp.sum(c**2), param_names=["OpA"], num_data=7)
    result = cfg._build_chi2_impl(ext_chi2_func=[ext], coefficients=coefficients)
    assert result.has_external
    assert jnp.allclose(result.baseline, jnp.array([1.5]))


def test_build_chi2_combined(cfg):
    mock_eft = MagicMock()
    mock_eft.coefficients.free_names = ["OpA"]
    mock_data = MagicMock()
    mock_data.num_data = 5
    ext = Chi2(lambda c: jnp.sum(c**2), param_names=["OpA"], num_data=7)

    with patch("smefit.config.build_chi2", return_value=lambda c: jnp.sum(c**2)):
        result = cfg._build_chi2_impl(
            eft_model=mock_eft,
            data=mock_data,
            fit_covmat=jnp.eye(3),
            ext_chi2_func=[ext],
        )
    assert result.num_data == 12  # 5 + 7
    assert result.has_external
    assert float(result(jnp.array([2.0]))) == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# produce_datasets_chi2
# ---------------------------------------------------------------------------

_PRIOR = {"dist": "uniform", "low": -1.0, "high": 1.0}


def test_produce_datasets_chi2_returns_list(cfg, dataset_a, theory_a):
    data = DataGroup([dataset_a])
    theory = TheoryGroup([theory_a])
    model = EFTModel(
        theory,
        CoefficientGroup([Coefficient("OpA", free=True, prior=_PRIOR)]),
        use_quad=False,
    )

    result = cfg.produce_datasets_chi2(
        eft_model=model, data=data, fit_covmat=jnp.eye(3), ext_chi2_func=None
    )

    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], Chi2)
    assert result[0].name == "DS_A"
    assert result[0].num_data == 3


def test_produce_datasets_chi2_appends_external(cfg, dataset_a, theory_a):
    data = DataGroup([dataset_a])
    theory = TheoryGroup([theory_a])
    model = EFTModel(
        theory,
        CoefficientGroup([Coefficient("OpA", free=True, prior=_PRIOR)]),
        use_quad=False,
    )
    ext = Chi2(lambda c: jnp.sum(c**2), ["OpA"], num_data=5, name="EXT")

    result = cfg.produce_datasets_chi2(
        eft_model=model, data=data, fit_covmat=jnp.eye(3), ext_chi2_func=[ext]
    )

    assert len(result) == 2
    assert result[0].name == "DS_A"
    assert result[1] is ext


# ---------------------------------------------------------------------------
# produce_prior
# ---------------------------------------------------------------------------


def test_produce_prior_no_whitening(cfg, coeff_group):
    result = cfg.produce_prior(coeff_group)
    assert isinstance(result, Prior)
    assert result.param_names == ["OpA"]


def test_produce_prior_with_whitening(cfg, coeff_group):
    whitening = {"sigma_prior": 3.0, "eps": 1e-8}
    result = cfg.produce_prior(coeff_group, whitening=whitening)
    assert isinstance(result, Prior)
    # Each distribution should be uniform on [-3, 3]
    from smefit.priors import _UniformDist

    assert isinstance(result.dists[0], _UniformDist)
    assert result.dists[0].low == pytest.approx(-3.0)
    assert result.dists[0].high == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# parse_chi2_scan_settings
# ---------------------------------------------------------------------------


def test_parse_chi2_scan_settings_defaults(cfg):
    result = cfg.parse_chi2_scan_settings({})
    assert result["n_points"] == 50


def test_parse_chi2_scan_settings_custom(cfg):
    result = cfg.parse_chi2_scan_settings({"n_points": 20})
    assert result["n_points"] == 20


def test_parse_chi2_scan_settings_unknown_key_warns(cfg, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="smefit.config"):
        cfg.parse_chi2_scan_settings({"n_points": 10, "bad_key": "oops"})
    assert any("bad_key" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# parse_whitening / produce_whitening_transformation
# ---------------------------------------------------------------------------


def test_parse_whitening_defaults(cfg):
    result = cfg.parse_whitening({})
    assert result == {"sigma_prior": 5.0, "eps": 1e-8, "shift": "baseline"}


def test_parse_whitening_shift_gradient_descent(cfg):
    result = cfg.parse_whitening({"shift": "gradient_descent"})
    assert result["shift"] == "gradient_descent"


def test_parse_whitening_shift_invalid_raises(cfg):
    with pytest.raises(ConfigError, match="whitening.shift"):
        cfg.parse_whitening({"shift": "bogus"})


def test_parse_whitening_unknown_key_warns(cfg, caplog):
    with caplog.at_level("WARNING"):
        cfg.parse_whitening({"bogus": 1})
    assert "Unknown key 'bogus'" in caplog.text


def test_produce_whitening_transformation_disabled(cfg):
    node = cfg.produce_whitening_transformation(whitening=None)
    assert isinstance(node, ExplicitNode)
    # zero-argument worker: no dependency on gd_best_fit or anything else
    assert inspect.signature(node.value).parameters == {}
    assert node.value() is None


def test_produce_whitening_transformation_baseline_shift(cfg):
    whitening = {"sigma_prior": 5.0, "eps": 1e-8, "shift": "baseline"}
    node = cfg.produce_whitening_transformation(whitening=whitening)
    assert isinstance(node, ExplicitNode)
    assert node.value is _whitening_baseline_shift
    # must not depend on gd_best_fit, so gradient_descent_settings is never required
    assert "gd_best_fit" not in inspect.signature(node.value).parameters


def test_produce_whitening_transformation_gradient_descent_shift(cfg):
    whitening = {"sigma_prior": 5.0, "eps": 1e-8, "shift": "gradient_descent"}
    node = cfg.produce_whitening_transformation(whitening=whitening)
    assert isinstance(node, ExplicitNode)
    assert node.value is _whitening_gradient_descent_shift
    assert "gd_best_fit" in inspect.signature(node.value).parameters


def test_baseline_shift_worker_centers_at_baseline():
    """With no baseline set, chi2.baseline defaults to zeros."""
    chi2 = Chi2(lambda c: jnp.sum(c**2), param_names=["OpA", "OpB"], num_data=1)
    whitening = {"sigma_prior": 5.0, "eps": 1e-8, "shift": "baseline"}
    transform = _whitening_baseline_shift(chi2, whitening)
    assert jnp.allclose(transform.shift, jnp.zeros(2))
    # Hessian of sum(c**2) is 2*I -> H = L L^T with L = sqrt(2)*I -> W = L^-T = I/sqrt(2)
    expected = jnp.eye(2) / jnp.sqrt(2.0)
    assert jnp.allclose(transform.matrix, expected, atol=1e-5)


def test_gradient_descent_shift_worker_centers_at_gd_best_fit():
    chi2 = Chi2(lambda c: jnp.sum(c**2), param_names=["OpA", "OpB"], num_data=1)
    whitening = {"sigma_prior": 5.0, "eps": 1e-8, "shift": "gradient_descent"}
    gd_best_fit = jnp.array([1.0, 2.0])
    transform = _whitening_gradient_descent_shift(chi2, gd_best_fit, whitening)
    assert jnp.allclose(transform.shift, gd_best_fit)
    expected = jnp.eye(2) / jnp.sqrt(2.0)
    assert jnp.allclose(transform.matrix, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# parse_gradient_descent_settings
# ---------------------------------------------------------------------------


def test_parse_gradient_descent_settings_defaults(cfg):
    result = cfg.parse_gradient_descent_settings({})
    assert result["sm_solution"] is False
    assert result["n_steps"] == 2000
    assert result["tol"] == pytest.approx(1e-8)


def test_parse_gradient_descent_settings_custom(cfg):
    result = cfg.parse_gradient_descent_settings(
        {"sm_solution": True, "n_steps": 500, "tol": 1e-6}
    )
    assert result["sm_solution"] is True
    assert result["n_steps"] == 500
    assert result["tol"] == pytest.approx(1e-6)


def test_parse_gradient_descent_settings_unknown_key_warns(cfg, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="smefit.config"):
        cfg.parse_gradient_descent_settings({"unknown_key": 99})
    assert any("unknown_key" in r.message for r in caplog.records)


# parse_hessian_settings
# ---------------------------------------------------------------------------


def test_parse_hessian_settings_defaults(cfg):
    result = cfg.parse_hessian_settings({})
    assert result["n_samples"] == 10000
    assert result["seed"] == 42


def test_parse_hessian_settings_custom(cfg):
    result = cfg.parse_hessian_settings({"n_samples": 500, "seed": 7})
    assert result["n_samples"] == 500
    assert result["seed"] == 7


def test_parse_hessian_settings_unknown_key_warns(cfg, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="smefit.config"):
        cfg.parse_hessian_settings({"unknown_key": 99})
    assert any("unknown_key" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# parse_pca_settings
# ---------------------------------------------------------------------------


def test_parse_pca_settings_defaults(cfg):
    assert cfg.parse_pca_settings({}) == {"threshold": 1.0e-12, "min_weight": 0.01}


def test_parse_pca_settings_accepts_a_bare_block(cfg):
    """`pca_settings:` with nothing under it is YAML None, and means "defaults"."""
    assert cfg.parse_pca_settings(None) == cfg.parse_pca_settings({})


def test_parse_pca_settings_custom(cfg):
    result = cfg.parse_pca_settings({"threshold": 1e-2, "min_weight": 0.2})
    assert result == {"threshold": 1e-2, "min_weight": 0.2}


def test_parse_pca_settings_threshold_out_of_range_raises(cfg):
    with pytest.raises(ConfigError, match="pca_settings.threshold"):
        cfg.parse_pca_settings({"threshold": 1.5})


def test_parse_pca_settings_min_weight_out_of_range_raises(cfg):
    with pytest.raises(ConfigError, match="pca_settings.min_weight"):
        cfg.parse_pca_settings({"min_weight": -0.1})


def test_parse_pca_settings_unknown_key_warns(cfg, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="smefit.config"):
        cfg.parse_pca_settings({"unknown_key": 99})
    assert any("unknown_key" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# parse_optimizer_settings / produce_optimizer
# ---------------------------------------------------------------------------


def test_parse_optimizer_settings_passthrough(cfg):
    settings = {"optimizer": "sgd", "optimizer_hyperparams": {"learning_rate": 0.1}}
    result = cfg.parse_optimizer_settings(settings)
    assert result["optimizer"] == "sgd"
    assert result["optimizer_hyperparams"]["learning_rate"] == pytest.approx(0.1)


def test_parse_optimizer_settings_unknown_key_warns(cfg, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="smefit.config"):
        cfg.parse_optimizer_settings({"bad_key": 1})
    assert any("bad_key" in r.message for r in caplog.records)


def test_produce_optimizer_default(cfg):
    """No optimizer_settings → default Adam is returned."""
    opt = cfg.produce_optimizer()
    assert hasattr(opt, "init") and hasattr(opt, "update")


def test_produce_optimizer_with_settings(cfg):
    """Custom hyperparams are accepted without error."""
    settings = {"optimizer": "adam", "optimizer_hyperparams": {"learning_rate": 5e-3}}
    opt = cfg.produce_optimizer(settings)
    assert hasattr(opt, "init") and hasattr(opt, "update")


def test_produce_optimizer_with_clipnorm(cfg):
    """Clipnorm wraps the optimizer in a chain."""
    import optax

    settings = {
        "optimizer": "adam",
        "optimizer_hyperparams": {"learning_rate": 1e-2},
        "clipnorm": 1.0,
    }
    opt = cfg.produce_optimizer(settings)
    # optax.chain returns a GradientTransformationExtraArgs / named tuple;
    # the key check is that init/update exist and the object is not plain adam
    assert hasattr(opt, "init") and hasattr(opt, "update")
    # A chain wraps multiple transforms; verify by initialising on a dummy param
    import jax.numpy as jnp

    state = opt.init(jnp.zeros(2))
    assert state is not None


def test_produce_optimizer_with_scheduler(cfg):
    """A scheduler is injected as learning_rate without error."""
    settings = {
        "optimizer": "adam",
        "optimizer_hyperparams": {},
        "scheduler": {
            "name": "linear_schedule",
            "params": {
                "init_value": 1e-2,
                "end_value": 1e-4,
                "transition_steps": 1000,
            },
        },
    }
    opt = cfg.produce_optimizer(settings)
    assert hasattr(opt, "init") and hasattr(opt, "update")


# ---------------------------------------------------------------------------
# parse_latex_labels
# ---------------------------------------------------------------------------


def test_parse_latex_labels_returns_the_mapping(cfg):
    labels = {"OtG": "$c_{tG}$", "LHC-top": r"$t\bar{t}$"}
    assert cfg.parse_latex_labels(labels) == labels


def test_parse_latex_labels_rejects_a_non_mapping(cfg):
    with pytest.raises(ConfigError, match="must be a mapping"):
        cfg.parse_latex_labels(["OtG"])


def test_parse_latex_labels_rejects_a_non_string_label(cfg):
    with pytest.raises(ConfigError, match="'OtG' must be a string"):
        cfg.parse_latex_labels({"OtG": 1.0})


# ---------------------------------------------------------------------------
# produce_latex_label
# ---------------------------------------------------------------------------


def test_produce_latex_label_resolves_with_no_runcard_key(cfg):
    assert cfg.produce_latex_label()("OtG") == "$c_{tG}$"


def test_produce_latex_label_applies_the_runcard_key(cfg):
    latex_label = cfg.produce_latex_label(latex_labels={"OtG": "$c$"})
    assert latex_label("OtG") == "$c$"
    assert latex_label("OQQ1") == default_latex_labels["OQQ1"]


@pytest.mark.parametrize(
    "consumer",
    [
        tables.chi2_scan_table,
        tables.mass_scan_table,
        tables.fisher_diagonals_normalised,
        tables.global_information_table,
        tables.coefficient_bounds_table,
        tables.pca_components,
        tables.pca_spectrum,
        figures.plot_chi2_scan,
        figures.plot_pca_spectrum,
        figures.plot_posterior_correlations,
    ],
)
def test_report_routines_require_latex_label(consumer):
    """A default would swallow a failure to resolve the node (the `=None` rule of
    the smefit-dev skill): the only optional thing here is the runcard key."""
    param = inspect.signature(consumer).parameters["latex_label"]
    assert param.default is inspect.Parameter.empty


# ---------------------------------------------------------------------------
# parse_coefficient_classes / produce_coefficient_class
# ---------------------------------------------------------------------------


def test_parse_coefficient_classes_returns_the_classes(cfg):
    classes = {"Top": ["OtG", "OtW"], "Higgs": "OpG"}
    assert cfg.parse_coefficient_classes(classes) == {
        "Top": ["OtG", "OtW"],
        "Higgs": ["OpG"],  # a bare name is a one-element class
    }


def test_parse_coefficient_classes_rejects_a_non_mapping(cfg):
    with pytest.raises(ConfigError, match="must be a mapping"):
        cfg.parse_coefficient_classes(["OtG"])


def test_parse_coefficient_classes_rejects_a_class_without_a_list(cfg):
    with pytest.raises(ConfigError, match="Class 'Top' must list its coefficients"):
        cfg.parse_coefficient_classes({"Top": {"OtG": 1}})


def test_parse_coefficient_classes_rejects_a_coefficient_in_two_classes(cfg):
    with pytest.raises(ConfigError, match="'OtG' is moved into two classes"):
        cfg.parse_coefficient_classes({"Top": ["OtG"], "Glue": ["OtG"]})


def test_produce_coefficient_class_resolves_with_no_runcard_key(cfg):
    assert cfg.produce_coefficient_class()("OtG") == "2FB"


def test_produce_coefficient_class_amends_the_built_in_classes(cfg):
    coefficient_class = cfg.produce_coefficient_class(
        coefficient_classes={"4H": ["O81qq"]}
    )
    assert coefficient_class("O81qq") == "4H"
    assert coefficient_class("O11qq") == "2L2H"


def test_plot_spider_requires_coefficient_class():
    """As for latex_label: only the runcard key may be absent."""
    param = inspect.signature(figures.plot_spider).parameters["coefficient_class"]
    assert param.default is inspect.Parameter.empty


# ---------------------------------------------------------------------------
# produce_data_groups
# ---------------------------------------------------------------------------


def test_produce_data_groups_no_group_keys_returns_none(cfg):
    datasets = [{"name": "DS_A", "order": "LO"}, {"name": "DS_B", "order": "NLO_QCD"}]
    assert cfg.produce_data_groups(datasets) is None


def test_produce_data_groups_all_grouped(cfg):
    datasets = [
        {"name": "DS_A", "order": "LO", "group": "G1"},
        {"name": "DS_B", "order": "LO", "group": "G2"},
        {"name": "DS_C", "order": "LO", "group": "G1"},
    ]
    result = cfg.produce_data_groups(datasets)
    assert result == {"G1": ["DS_A", "DS_C"], "G2": ["DS_B"]}


def test_produce_data_groups_partial_grouping(cfg):
    """Datasets without a group key are simply omitted from the result."""
    datasets = [
        {"name": "DS_A", "order": "LO", "group": "G1"},
        {"name": "DS_B", "order": "LO"},
    ]
    result = cfg.produce_data_groups(datasets)
    assert result == {"G1": ["DS_A"]}


def test_produce_data_groups_preserves_insertion_order(cfg):
    datasets = [
        {"name": "DS_C", "order": "LO", "group": "G3"},
        {"name": "DS_A", "order": "LO", "group": "G1"},
        {"name": "DS_B", "order": "LO", "group": "G2"},
    ]
    result = cfg.produce_data_groups(datasets)
    assert list(result.keys()) == ["G3", "G1", "G2"]


def test_produce_data_groups_merges_ext_chi2_groups(cfg):
    datasets = [{"name": "DS_A", "order": "LO", "group": "G1"}]
    external_chi2 = {"EXT_DS": {"path": "/ext.py", "group": "G2"}}
    result = cfg.produce_data_groups(datasets, external_chi2)
    assert result == {"G1": ["DS_A"], "G2": ["EXT_DS"]}


def test_produce_data_groups_without_external_chi2(cfg):
    datasets = [{"name": "DS_A", "order": "LO", "group": "G1"}]
    result = cfg.produce_data_groups(datasets)
    assert result == {"G1": ["DS_A"]}


def test_produce_data_groups_ext_chi2_appended_to_existing_group(cfg):
    datasets = [{"name": "DS_A", "order": "LO", "group": "G1"}]
    external_chi2 = {"EXT_DS": {"path": "/ext.py", "group": "G1"}}
    result = cfg.produce_data_groups(datasets, external_chi2)
    assert result == {"G1": ["DS_A", "EXT_DS"]}


def test_produce_data_groups_external_chi2_only(cfg):
    external_chi2 = {
        "ExtA": {"path": "/a.py", "group": "G1"},
        "ExtB": {"path": "/b.py"},
    }
    assert cfg.produce_data_groups(external_chi2=external_chi2) == {"G1": ["ExtA"]}


# ---------------------------------------------------------------------------
# parse_external_chi2
# ---------------------------------------------------------------------------


def test_parse_external_chi2_no_group_key(cfg):
    raw = {"MyExt": {"path": "/some/path.py", "use_quad": False}}
    result = cfg.parse_external_chi2(raw)
    assert result == {"MyExt": {"path": "/some/path.py", "use_quad": False}}


def test_parse_external_chi2_keeps_group(cfg):
    """The group stays on its entry, where data_groups reads it."""
    raw = {
        "MyExt": {"path": "/some/path.py", "group": "G1", "use_quad": True},
    }
    result = cfg.parse_external_chi2(raw)
    assert result["MyExt"] == {"path": "/some/path.py", "group": "G1", "use_quad": True}


def test_parse_external_chi2_keeps_no_state(cfg):
    """Everything is in the returned value: data_groups needs no other node to
    have parsed the key, and one config's parsing leaves another unaffected."""
    cfg.parse_external_chi2({"ExtA": {"path": "/a.py", "group": "G1"}})
    assert not hasattr(cfg, "_ext_chi2_groups")


def test_parse_external_chi2_resolves_prefix_path(cfg):
    raw = {"MyExt": {"path": "new_smefit/external_chi2/foo.py"}}
    with patch(
        "smefit.paths.load_user_paths",
        return_value={"new_smefit": "/home/user/smefit/new_smefit"},
    ):
        result = cfg.parse_external_chi2(raw)
    assert (
        result["MyExt"]["path"] == "/home/user/smefit/new_smefit/external_chi2/foo.py"
    )


def test_parse_external_chi2_requires_path(cfg):
    with pytest.raises(ConfigError, match="'MyExt' has no 'path'"):
        cfg.parse_external_chi2({"MyExt": {"group": "G1"}})


# ---------------------------------------------------------------------------
# ext_chi2_func as a required dependency
#
# The chi2 consumers used to take `ext_chi2_func=None`, so a KeyError raised
# while loading an external module (an entry with no path, a constructor
# reading a missing option) was taken by reportengine for an absent resource:
# the default was substituted and the fit ran without that likelihood, with
# no error. The default now lives on `external_chi2` and the consumers
# require the loaded modules.
# ---------------------------------------------------------------------------

_EXT_CHI2_PRODUCERS = [
    "produce_ext_chi2_func",
    "produce_individual_ext_chi2_func",
    "produce_individual_mass_ext_chi2_func",
]

_EXT_CHI2_CONSUMERS = [
    ("produce_chi2", "ext_chi2_func"),
    ("produce_datasets_chi2", "ext_chi2_func"),
    ("produce_individual_chi2", "individual_ext_chi2_func"),
    ("produce_individual_mass_chi2", "individual_mass_ext_chi2_func"),
]


@pytest.mark.parametrize("method, param", _EXT_CHI2_CONSUMERS)
def test_chi2_requires_ext_chi2_func(method, param):
    """A default here would let reportengine swallow a failed external chi2."""
    params = inspect.signature(getattr(smefitConfig, method)).parameters
    assert params[param].default is inspect.Parameter.empty


@pytest.mark.parametrize("method", _EXT_CHI2_PRODUCERS)
def test_ext_chi2_func_none_without_external_chi2_block(cfg, method):
    """No `external_chi2:` in the runcard is the one reason for there to be none."""
    params = inspect.signature(getattr(smefitConfig, method)).parameters
    assert params["external_chi2"].default is None
    with patch("smefit.config.load_external_chi2") as load:
        assert getattr(cfg, method)(MagicMock(), **_fanout_args(method)) is None
    load.assert_not_called()


def _fanout_args(method):
    if method == "produce_individual_mass_ext_chi2_func":
        return {"individual_mass_scale": 1.0}
    return {}


_BROKEN_EXT_CHI2 = """\
class BrokenChi2:
    num_data = 2

    def __init__(self, coefficients, rge_dict=None, settings=None):
        self.scale = (settings or {})["scale"]  # KeyError

    def compute_chi2(self, c):
        return 0.0
"""


@pytest.fixture
def api_runcard(fixtures_data_path, fixtures_theory_path):
    return {
        "data_path": str(fixtures_data_path),
        "theory_path": str(fixtures_theory_path),
        "datasets": [{"name": "TESTDATA", "order": "NLO"}],  # 3 data points
        "coefficients": {"OpA": {"free": True}, "OpB": {"free": True}},
    }


@pytest.mark.parametrize(
    "resource, extra",
    [
        ("chi2", {}),
        ("datasets_chi2", {}),
        # the fan-out element, given in place of individual_fit_coefficients
        ("individual_chi2", {"individual_fit_coefficient": "OpA"}),
    ],
)
def test_failing_external_chi2_is_not_dropped(tmp_path, api_runcard, resource, extra):
    """Resolved through reportengine, where the swallowing happened: the
    constructor's KeyError must reach the caller, not vanish from the chi2."""
    from smefit.api import smefitAPI

    module = tmp_path / f"broken_ext_{resource}.py"
    module.write_text(_BROKEN_EXT_CHI2.replace("BrokenChi2", f"Broken_{resource}"))
    external_chi2 = {f"Broken_{resource}": {"path": str(module)}}

    with pytest.raises(ValueError, match=f"Broken_{resource}"):
        getattr(smefitAPI, resource)(
            **api_runcard, external_chi2=external_chi2, **extra
        )


def test_external_chi2_entry_without_path_is_not_dropped(api_runcard):
    from smefit.api import smefitAPI

    with pytest.raises(ConfigError, match="'BrokenChi2' has no 'path'"):
        smefitAPI.chi2(**api_runcard, external_chi2={"BrokenChi2": {}})


def test_chi2_without_external_chi2_resolves(api_runcard):
    """The required ext_chi2_func still resolves for a datasets-only runcard."""
    from smefit.api import smefitAPI

    chi2 = smefitAPI.chi2(**api_runcard)
    assert chi2.num_data == 3
    assert not chi2.has_external


def test_chi2_with_external_chi2_counts_its_data(tmp_path, api_runcard):
    from smefit.api import smefitAPI

    module = tmp_path / "working_ext_chi2.py"
    module.write_text(
        _BROKEN_EXT_CHI2.replace("BrokenChi2", "WorkingChi2").replace(
            '(settings or {})["scale"]  # KeyError', "settings"
        )
    )
    chi2 = smefitAPI.chi2(
        **api_runcard, external_chi2={"WorkingChi2": {"path": str(module)}}
    )
    assert chi2.num_data == 3 + 2
    assert chi2.has_external


# ---------------------------------------------------------------------------
# Mass-scan producers
# ---------------------------------------------------------------------------


def test_produce_individual_mass_scales_requires_single_free_coefficient(cfg):
    cg = CoefficientGroup(
        [
            Coefficient("OpA", free=True, prior=_PRIOR),
            Coefficient("OpB", free=True, prior=_PRIOR),
        ]
    )
    with pytest.raises(ConfigError) as exc_info:
        cfg.produce_individual_mass_scales(cg, {"n_points": 5})
    assert exc_info.value.bad_item == ["OpA", "OpB"]


def test_produce_individual_mass_scales_uses_uniform_prior(cfg):
    cg = CoefficientGroup(
        [
            Coefficient(
                "OpM", free=True, prior={"dist": "uniform", "low": -2.0, "high": 2.0}
            )
        ]
    )
    result = cfg.produce_individual_mass_scales(cg, {"n_points": 5})
    assert isinstance(result, NSList)
    assert len(result) == 5
    assert result[0] == pytest.approx(-2.0)
    assert result[-1] == pytest.approx(2.0)


def test_produce_individual_mass_scales_fallback_range_and_warns(cfg, caplog):
    cg = CoefficientGroup(
        [
            Coefficient(
                "OpM", free=True, prior={"dist": "normal", "loc": 0.0, "scale": 1.0}
            )
        ]
    )
    with caplog.at_level(logging.WARNING, logger="smefit.config"):
        result = cfg.produce_individual_mass_scales(cg, {"n_points": 3})
    assert result[0] == pytest.approx(-1.0)
    assert result[-1] == pytest.approx(1.0)
    assert any("lacks a uniform prior" in r.message for r in caplog.records)


def test_produce_individual_mass_scales_default_n_points(cfg):
    cg = CoefficientGroup(
        [
            Coefficient(
                "OpM", free=True, prior={"dist": "uniform", "low": 0.0, "high": 1.0}
            )
        ]
    )
    result = cfg.produce_individual_mass_scales(cg, {})
    assert len(result) == 50


def test_produce_individual_mass_rge_matrix_overrides_init_scale(cfg, theory_a):
    cg = CoefficientGroup([Coefficient("OpA", free=True, prior=_PRIOR)])
    theory = TheoryGroup([theory_a])
    rge = {"init_scale": 10.0, "obs_scale": 1000.0}

    with patch(
        "smefit.config.build_rge_matrix", return_value="RGE_MATRIX"
    ) as mock_build:
        result = cfg.produce_individual_mass_rge_matrix(rge, cg, theory, 42.0)

    assert result == "RGE_MATRIX"
    _, kwargs = mock_build.call_args
    # the scan point is a mass in TeV, init_scale is in GeV
    assert kwargs["rge_dict"]["init_scale"] == 42000.0
    assert kwargs["coeff_list"] == ["OpA"]
    assert kwargs["theory_group"] is theory
    # the caller's rge dict must not be mutated in place
    assert rge["init_scale"] == 10.0


def test_produce_individual_mass_eft_model_builds_model(cfg, theory_a):
    cg = CoefficientGroup([Coefficient("OpA", free=True, prior=_PRIOR)])
    theory = TheoryGroup([theory_a])

    result = cfg.produce_individual_mass_eft_model(
        theory, cg, individual_mass_rge_matrix=None, use_quad=True
    )

    assert isinstance(result, EFTModel)
    assert result.use_quad is True
    assert result.coefficients is cg


def test_produce_individual_mass_ext_chi2_func_overrides_init_scale_when_rge_set(cfg):
    cg = CoefficientGroup([Coefficient("OpA", free=True, prior=_PRIOR)])
    rge = {"init_scale": 10.0}

    with patch("smefit.config.load_external_chi2", return_value="EXT") as mock_load:
        result = cfg.produce_individual_mass_ext_chi2_func(
            cg, 42.0, external_chi2={"ext_mod": {}}, rge=rge
        )

    assert result == "EXT"
    _, kwargs = mock_load.call_args
    # the scan point is a mass in TeV, init_scale is in GeV
    assert kwargs["rge_dict"]["init_scale"] == 42000.0
    assert rge["init_scale"] == 10.0  # caller's dict must not be mutated


def test_produce_individual_mass_ext_chi2_func_no_rge(cfg):
    cg = CoefficientGroup([Coefficient("OpA", free=True, prior=_PRIOR)])

    with patch("smefit.config.load_external_chi2", return_value="EXT") as mock_load:
        result = cfg.produce_individual_mass_ext_chi2_func(
            cg, 42.0, external_chi2={"ext_mod": {}}, rge=None
        )

    assert result == "EXT"
    _, kwargs = mock_load.call_args
    assert kwargs["rge_dict"] is None


def test_produce_individual_mass_chi2_delegates_to_build_chi2_impl(cfg):
    mock_eft = MagicMock()
    mock_eft.coefficients.free_names = ["OpA"]
    mock_data = MagicMock()
    mock_data.num_data = 5

    with patch("smefit.config.build_chi2", return_value=lambda c: jnp.sum(c**2)):
        result = cfg.produce_individual_mass_chi2(
            individual_mass_ext_chi2_func=None,
            individual_mass_eft_model=mock_eft,
            data=mock_data,
            fit_covmat=jnp.eye(3),
        )

    assert isinstance(result, Chi2)
    assert result.num_data == 5
    assert not result.has_external


# ---------------------------------------------------------------------------
# parse_fit / the fits key it generates
# ---------------------------------------------------------------------------


def _write_fit_dir(path, use_quad=False, action="run_analytic_fit"):
    """Minimal fit directory, as written by a smefit run."""
    (path / "input").mkdir(parents=True)
    (path / "fit_results.json").write_text(
        json.dumps(
            {
                "free_parameters": ["OpA", "OpB"],
                "best_fit_point": {"OpA": 0.0, "OpB": 1.0},
                "max_loglikelihood": -1.0,
                "num_data": 5,
                "samples": {"OpA": [0.0], "OpB": [1.0]},
            }
        )
    )
    (path / "input" / "runcard.yaml").write_text(
        yaml.dump({"use_quad": use_quad, "actions_": [action]})
    )
    return path


def test_parse_fits_accepts_plain_names(cfg, tmp_path):
    _write_fit_dir(tmp_path / "fits" / "fit_a")

    with patch(
        "smefit.paths.load_user_paths",
        return_value={"smefit_results": str(tmp_path)},
    ):
        result = cfg.parse_fits(["fit_a"])

    assert [f.fit_name for f in result] == ["fit_a"]
    assert result[0].label is None


def test_parse_fits_accepts_mappings(cfg, tmp_path):
    _write_fit_dir(tmp_path / "elsewhere" / "fit_a")

    result = cfg.parse_fits(
        [{"name": "fit_a", "path": str(tmp_path / "elsewhere"), "label": "$A$"}]
    )

    assert result[0].fit_name == "fit_a"
    assert result[0].label == "$A$"


def test_parse_fits_is_a_namespace_list(cfg, tmp_path):
    """``fits`` is an NSList, so providers can be collected over ("fits",).

    The nskey is what a provider taking a single ``fit`` is resolved against,
    so downstream per-fit figures and tables depend on it.
    """
    _write_fit_dir(tmp_path / "fit_a")

    result = cfg.parse_fits([{"name": "fit_a", "path": str(tmp_path)}])

    assert isinstance(result, NSList)
    assert result.nskey == "fit"
    assert result.as_namespace() == [{"fit": result[0]}]


def test_parse_fits_rejects_a_bare_string(cfg):
    """``fits: my_fit`` is a list key; without the dash it used to iterate
    the characters of the string and complain about a fit called 'm'."""
    with pytest.raises(BadInputType, match="not of type list"):
        cfg.parse_fits("my_fit")


def test_parse_fit_rejects_a_non_string_entry(cfg):
    with pytest.raises(BadInputType, match="not of type"):
        cfg.parse_fits([3])


def test_parse_fits_keeps_a_latex_label_verbatim(cfg, tmp_path):
    """A label is passed to matplotlib as given, backslashes and all."""
    _write_fit_dir(tmp_path / "elsewhere" / "fit_a")
    label = r"$\mathrm{FCC}\textnormal{-}\mathrm{ee\ descoped}$"

    result = cfg.parse_fits(
        [{"name": "fit_a", "path": str(tmp_path / "elsewhere"), "label": label}]
    )

    assert result[0].label == label


def test_parse_fits_rejects_a_non_string_label(cfg, tmp_path):
    _write_fit_dir(tmp_path / "elsewhere" / "fit_a")

    with pytest.raises(ConfigError, match="must be a string"):
        cfg.parse_fits(
            [{"name": "fit_a", "path": str(tmp_path / "elsewhere"), "label": ["$A$"]}]
        )


def test_parse_fits_contours_default_to_kde(cfg, tmp_path):
    _write_fit_dir(tmp_path / "fit_a")
    _write_fit_dir(tmp_path / "fit_b")

    result = cfg.parse_fits(
        [
            {"name": "fit_a", "path": str(tmp_path)},
            {"name": "fit_b", "path": str(tmp_path), "contours": "gaussian"},
        ]
    )

    assert [f.contours for f in result] == ["kde", "gaussian"]


@pytest.mark.parametrize("contours", ["ellipse", True, "KDE"])
def test_parse_fits_rejects_an_unknown_contour_style(cfg, tmp_path, contours):
    _write_fit_dir(tmp_path / "fit_a")

    with pytest.raises(ConfigError, match="must be one of kde, gaussian"):
        cfg.parse_fits([{"name": "fit_a", "path": str(tmp_path), "contours": contours}])


def test_parse_interval_types_wraps_a_single_name(cfg):
    """``interval_types: eti`` in a runcard, as for ``params_to_plot: OtG``."""
    assert cfg.parse_interval_types("eti") == ["eti"]


def test_parse_interval_types_keeps_a_list_in_order(cfg, monkeypatch):
    monkeypatch.setitem(
        credible_intervals._INTERVAL_TYPES, "fake", lambda _v, _l, _b: [(-1.0, 1.0)]
    )

    assert cfg.parse_interval_types(["fake", "eti"]) == ["fake", "eti"]


def test_parse_interval_types_rejects_an_unknown_type(cfg):
    """A typo fails when the runcard is read, not halfway through a report."""
    with pytest.raises(ConfigError, match="Unknown interval_type 'hpd'"):
        cfg.parse_interval_types(["eti", "hpd"])


def test_parse_interval_types_rejects_an_empty_list(cfg):
    with pytest.raises(ConfigError, match="interval_types is empty"):
        cfg.parse_interval_types([])


def test_parse_fits_requires_a_name(cfg):
    with pytest.raises(ConfigError, match="requires a .name."):
        cfg.parse_fits([{"label": "$A$"}])


def test_parse_fits_missing_fit_raises(cfg, tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        cfg.parse_fits([{"name": "does_not_exist", "path": str(tmp_path)}])


def test_parse_fits_unknown_key_warns(cfg, tmp_path, caplog):
    _write_fit_dir(tmp_path / "elsewhere" / "fit_a")

    with caplog.at_level(logging.WARNING, logger="smefit.config"):
        cfg.parse_fits(
            [{"name": "fit_a", "path": str(tmp_path / "elsewhere"), "unknown_key": 1}]
        )

    assert any("unknown_key" in r.message for r in caplog.records)


def test_parse_fits_resolves_prefix_path(cfg, tmp_path):
    _write_fit_dir(tmp_path / "my_fits" / "my_fit")

    with patch(
        "smefit.paths.load_user_paths",
        return_value={"smefit_results": str(tmp_path)},
    ):
        result = cfg.parse_fits([{"name": "my_fit", "path": "smefit_results/my_fits"}])

    assert result[0].fit_name == "my_fit"


def test_parse_fits_loads_every_fit(cfg, tmp_path):
    _write_fit_dir(tmp_path / "lin", use_quad=False)
    _write_fit_dir(tmp_path / "quad", use_quad=True, action="run_ultranest_fit")

    fits = cfg.parse_fits(
        [
            {"name": "lin", "path": str(tmp_path)},
            {"name": "quad", "path": str(tmp_path), "label": "$Q$"},
        ]
    )

    assert [f.fit_name for f in fits] == ["lin", "quad"]
    # metadata read from each fit's own runcard
    assert [f.use_quad for f in fits] == [False, True]
    assert [f.fit_type for f in fits] == ["analytic", "ultranest"]
    # the label of the runcard entry, None when it has none
    assert [f.label for f in fits] == [None, "$Q$"]
    assert fits[0].fit_results.free_parameters == ["OpA", "OpB"]


def test_parse_fits_reports_an_unreadable_fit(cfg, tmp_path):
    fit = _write_fit_dir(tmp_path / "broken")
    (fit / "fit_results.json").write_text("{not json")

    with pytest.raises(ConfigError, match="Could not load fit 'broken'"):
        cfg.parse_fits([{"name": "broken", "path": str(tmp_path)}])


def test_parse_fits_reports_a_fit_with_an_unreadable_runcard(cfg, tmp_path):
    """A broken runcard is reported like any other unloadable fit.

    from_folder raises the same ValueError whichever of its two files fails to
    parse, so this needs nothing here beyond what the json case already needs.
    """
    fit = _write_fit_dir(tmp_path / "broken")
    (fit / "input" / "runcard.yaml").write_text(
        "actions_: [run_analytic_fit\n bad: : :"
    )

    with pytest.raises(
        ConfigError, match="Could not load fit 'broken'.*not valid YAML"
    ):
        cfg.parse_fits([{"name": "broken", "path": str(tmp_path)}])


def test_parse_fit_loads_a_single_fit(cfg, tmp_path):
    """``fit:`` works on its own — the singular key element_of gives us."""
    _write_fit_dir(tmp_path / "fit_a")

    fit = cfg.parse_fit({"name": "fit_a", "path": str(tmp_path)})

    assert fit.fit_name == "fit_a"


# ---------------------------------------------------------------------------
# parse_actions_
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "actions",
    [
        ["run_analytic_fit", "run_individual_analytic_fits"],
        ["run_analytic_fit", "run_hessian_fit"],
        ["run_individual_hessian_fits", "run_individual_analytic_fits"],
        ["run_analytic_fit", "pcabasis run_analytic_fit"],
    ],
)
def test_parse_actions_rejects_more_than_one_fit(cfg, actions):
    """Every fit action writes <output_path>/fit_results.json, so a second one
    would overwrite the first, and the folder would then be read back as the
    fit of the first action (issue #188)."""
    with pytest.raises(ConfigError, match="runs 2 fits"):
        cfg.parse_actions_(actions)


@pytest.mark.parametrize(
    "actions",
    [
        ["run_analytic_fit"],
        ["run_analytic_fit", "report(main=True)", "run_pca"],
        ["report(main=True)"],
    ],
)
def test_parse_actions_accepts_a_single_fit(cfg, actions):
    targets = cfg.parse_actions_(actions)
    assert [t.name for t in targets] == [a.split("(")[0] for a in actions]
