"""Unit tests for smefit.fit_result — FitResult, FitResultGroup and Fit."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import yaml

from smefit import credible_intervals
from smefit.fit_result import Fit, FitResult, FitResultGroup, pull_settings

if TYPE_CHECKING:
    from smefit.pca import PCA


def _make_result(
    free=("OpA", "OpB"),
    best_fit=None,
    max_loglikelihood=-5.0,
    num_data=10,
    samples=None,
):
    if best_fit is None:
        best_fit = {name: 1.0 for name in free}
    return FitResult(
        free_parameters=list(free),
        best_fit_point=best_fit,
        max_loglikelihood=max_loglikelihood,
        num_data=num_data,
        samples=samples,
    )


# ---------------------------------------------------------------------------
# Derived scalar properties
# ---------------------------------------------------------------------------


def test_n_free():
    fr = _make_result(free=["OpA", "OpB"])
    assert fr.n_free == 2


def test_ndof():
    fr = _make_result(free=["OpA", "OpB"], num_data=10)
    assert fr.ndof == 8


def test_chi2_val():
    fr = _make_result(max_loglikelihood=-5.0)
    assert fr.chi2_val == pytest.approx(10.0)


def test_chi2_ndof():
    fr = _make_result(free=["OpA", "OpB"], num_data=10, max_loglikelihood=-5.0)
    # ndof = 8, chi2 = 10
    assert fr.chi2_ndof == pytest.approx(10.0 / 8.0)


def test_chi2_ndof_zero_dof():
    # n_free == num_data → ndof = 0 → should return nan
    fr = _make_result(free=["OpA", "OpB"], num_data=2, max_loglikelihood=-5.0)
    assert math.isnan(fr.chi2_ndof)


def test_bic():
    fr = _make_result(free=["OpA", "OpB"], num_data=10, max_loglikelihood=-5.0)
    expected = 2 * math.log(10) - 2 * (-5.0)
    assert fr.bic == pytest.approx(expected)


def test_aic():
    fr = _make_result(free=["OpA", "OpB"], max_loglikelihood=-5.0)
    expected = 2 * 2 - 2 * (-5.0)
    assert fr.aic == pytest.approx(expected)


# ---------------------------------------------------------------------------
# std property
# ---------------------------------------------------------------------------


def test_std_no_samples():
    fr = _make_result(samples=None)
    assert fr.std == {}


def test_std_with_samples():
    samples = {
        "OpA": jnp.array([1.0, 1.0, 1.0]),  # constant → std = 0
        "OpB": jnp.array([0.0, 1.0, 2.0]),  # std = sqrt(2/3)
    }
    fr = _make_result(free=["OpA", "OpB"], samples=samples)
    std = fr.std
    assert std["OpA"] == pytest.approx(0.0, abs=1e-6)
    assert std["OpB"] == pytest.approx(
        float(jnp.std(jnp.array([0.0, 1.0, 2.0]))), rel=1e-5
    )


# ---------------------------------------------------------------------------
# posterior_array
# ---------------------------------------------------------------------------


def test_posterior_array_has_a_row_per_sample_and_a_column_per_name():
    samples = {
        "OpA": jnp.array([0.0, 1.0, 2.0]),
        "OpB": jnp.array([5.0, 6.0, 7.0]),
    }
    fr = _make_result(free=["OpB", "OpA"], samples=samples)

    np.testing.assert_array_equal(
        fr.posterior_array(), [[5.0, 0.0], [6.0, 1.0], [7.0, 2.0]]
    )
    np.testing.assert_array_equal(fr.posterior_array(["OpA"]), [[0.0], [1.0], [2.0]])


def test_posterior_array_no_samples():
    fr = _make_result(samples=None)
    with pytest.raises(ValueError, match="no posterior samples"):
        fr.posterior_array()


def test_posterior_array_names_the_missing_coefficients():
    fr = _make_result(free=["OpA"], samples={"OpA": jnp.array([0.0, 1.0])})
    with pytest.raises(ValueError, match=r"posterior samples for \['OpZ'\]"):
        fr.posterior_array(["OpA", "OpZ"])


# ---------------------------------------------------------------------------
# correlations property
# ---------------------------------------------------------------------------


def test_correlations_no_samples():
    fr = _make_result(samples=None)
    with pytest.raises(ValueError, match="no posterior samples"):
        fr.correlations


def test_correlations_of_perfectly_dependent_samples():
    """A parameter correlates perfectly with itself, and with a copy of itself
    either way round."""
    samples = {
        "OpA": jnp.array([0.0, 1.0, 2.0, 3.0]),
        "OpB": jnp.array([0.0, 1.0, 2.0, 3.0]),
        "OpC": jnp.array([0.0, -1.0, -2.0, -3.0]),
    }
    fr = _make_result(free=["OpA", "OpB", "OpC"], samples=samples)

    corr = fr.correlations
    assert corr.loc["OpA", "OpA"] == pytest.approx(1.0, abs=1e-5)
    assert corr.loc["OpA", "OpB"] == pytest.approx(1.0, abs=1e-5)
    assert corr.loc["OpA", "OpC"] == pytest.approx(-1.0, abs=1e-5)


def test_correlations_covers_the_free_parameters_in_order():
    """Derived coefficients are in `samples` too, and are left out: they are
    functions of the free ones."""
    samples = {
        "OpB": jnp.array([0.0, 1.0, 2.0]),
        "OpA": jnp.array([2.0, 0.0, 1.0]),
        "OpDerived": jnp.array([0.0, 1.0, 4.0]),
    }
    fr = _make_result(free=["OpB", "OpA"], samples=samples)

    corr = fr.correlations
    assert corr.index.tolist() == ["OpB", "OpA"]
    assert corr.columns.tolist() == ["OpB", "OpA"]


def test_correlations_is_symmetric():
    samples = {
        "OpA": jnp.array([0.0, 1.0, 2.0, 5.0]),
        "OpB": jnp.array([2.0, 0.0, 1.0, 1.5]),
    }
    fr = _make_result(free=["OpA", "OpB"], samples=samples)

    corr = fr.correlations
    assert corr.loc["OpA", "OpB"] == pytest.approx(corr.loc["OpB", "OpA"])


def test_correlations_of_a_single_free_parameter_is_one_by_one():
    """corrcoef gives a scalar for one variable; it is still a 1x1 matrix."""
    fr = _make_result(free=["OpA"], samples={"OpA": jnp.array([0.0, 1.0, 2.0])})

    corr = fr.correlations
    assert corr.shape == (1, 1)
    assert corr.loc["OpA", "OpA"] == pytest.approx(1.0, abs=1e-5)


def test_correlations_of_a_frozen_parameter_are_nan():
    """A parameter whose samples never moved correlates with nothing, and says
    so rather than failing the whole fit's correlations."""
    samples = {
        "OpA": jnp.array([0.0, 1.0, 2.0]),
        "OpB": jnp.array([1.0, 1.0, 1.0]),
    }
    fr = _make_result(free=["OpA", "OpB"], samples=samples)

    corr = fr.correlations
    assert corr.loc["OpA", "OpA"] == pytest.approx(1.0, abs=1e-5)
    assert math.isnan(corr.loc["OpA", "OpB"])
    assert math.isnan(corr.loc["OpB", "OpB"])


# ---------------------------------------------------------------------------
# print_summary
# ---------------------------------------------------------------------------


def test_print_summary_with_prior(capsys):
    fr = FitResult(
        free_parameters=["OpA"],
        best_fit_point={"OpA": 1.25, "OpDerived": 0.5},
        max_loglikelihood=-3.0,
        num_data=8,
        logz=-10.5,
        samples={
            "OpA": jnp.array([1.0, 1.25, 1.5]),
            "OpDerived": jnp.array([0.4, 0.5, 0.6]),
        },
        prior_specs={"OpA": {"dist": "uniform", "low": -2.0, "high": 2.0}},
    )
    fr.print_summary()
    out = capsys.readouterr().out
    assert "Fit Result" in out
    assert "OpA" in out
    assert "OpDerived" in out
    assert "log Z" in out
    assert "Prior" in out


# ---------------------------------------------------------------------------
# write / JSON round-trip
# ---------------------------------------------------------------------------


def test_write_json_roundtrip(tmp_path):
    samples = {"OpA": jnp.array([1.0, 2.0, 3.0]), "OpB": jnp.array([-1.0, 0.0, 1.0])}
    fr = FitResult(
        free_parameters=["OpA", "OpB"],
        best_fit_point={"OpA": 1.5, "OpB": 0.0},
        max_loglikelihood=-3.0,
        num_data=8,
        samples=samples,
    )

    fr.write(tmp_path)

    out_file = tmp_path / "fit_results.json"
    assert out_file.exists()

    with out_file.open() as f:
        payload = json.load(f)

    assert payload["free_parameters"] == ["OpA", "OpB"]
    assert payload["num_data"] == 8
    assert payload["n_free"] == 2
    assert payload["ndof"] == 6
    assert payload["max_loglikelihood"] == pytest.approx(-3.0)
    assert payload["chi2"] == pytest.approx(6.0)
    assert payload["best_fit_point"]["OpA"] == pytest.approx(1.5)
    assert payload["samples"]["OpA"] == pytest.approx([1.0, 2.0, 3.0])


def test_from_json_names_an_unparsable_file(tmp_path):
    """from_json reads a fit_results.json on its own, without the rest of the
    fit directory, so it must fail as informatively as Fit.from_folder does."""
    (tmp_path / "fit_results.json").write_text("{not json")

    with pytest.raises(ValueError, match=r"fit_results\.json' is not valid JSON"):
        FitResult.from_json(tmp_path)


# ---------------------------------------------------------------------------
# FitResultGroup.write
# ---------------------------------------------------------------------------


def _make_individual_result(
    name, best_val, samples_vals, max_loglikelihood=-5.0, num_data=10
):
    """Build a single-free-parameter result as produced by an individual fit."""
    return FitResult(
        free_parameters=[name],
        best_fit_point={name: best_val},
        max_loglikelihood=max_loglikelihood,
        num_data=num_data,
        samples={name: jnp.array(samples_vals)},
    )


def test_group_write_no_overwrite(tmp_path):
    """Each coefficient's best_fit and std must come from its own fit, not be
    overwritten by later fits."""
    r1 = _make_individual_result("OpA", best_val=1.0, samples_vals=[0.8, 1.0, 1.2])
    r2 = _make_individual_result("OpB", best_val=2.0, samples_vals=[1.8, 2.0, 2.2])
    group = FitResultGroup([r1, r2])
    group.write(tmp_path)

    with (tmp_path / "fit_results.json").open() as f:
        payload = json.load(f)

    assert payload["best_fit_point"]["OpA"] == pytest.approx(1.0)
    assert payload["best_fit_point"]["OpB"] == pytest.approx(2.0)
    assert payload["std"]["OpA"] == pytest.approx(
        float(jnp.std(jnp.array([0.8, 1.0, 1.2]))), rel=1e-5
    )
    assert payload["std"]["OpB"] == pytest.approx(
        float(jnp.std(jnp.array([1.8, 2.0, 2.2]))), rel=1e-5
    )
    assert payload["samples"]["OpA"] == pytest.approx([0.8, 1.0, 1.2])
    assert payload["samples"]["OpB"] == pytest.approx([1.8, 2.0, 2.2])


def test_group_write_metadata(tmp_path):
    """Summary JSON has correct aggregated metadata."""
    r1 = _make_individual_result(
        "OpA", best_val=1.0, samples_vals=[1.0], max_loglikelihood=-3.0, num_data=10
    )
    r2 = _make_individual_result(
        "OpB", best_val=2.0, samples_vals=[2.0], max_loglikelihood=-7.0, num_data=10
    )
    group = FitResultGroup([r1, r2])
    group.write(tmp_path)

    with (tmp_path / "fit_results.json").open() as f:
        payload = json.load(f)

    assert payload["free_parameters"] == ["OpA", "OpB"]
    assert payload["n_free"] == 2
    assert payload["num_data"] == 10
    assert payload["chi2"]["OpA"] == pytest.approx(6.0)
    assert payload["chi2"]["OpB"] == pytest.approx(14.0)
    # each fit's own information criteria, as its single-fit payload records them
    for name, result in (("OpA", r1), ("OpB", r2)):
        assert payload["ndof"][name] == 9
        assert payload["bic"][name] == pytest.approx(result.bic)
        assert payload["aic"][name] == pytest.approx(result.aic)
    assert payload["aic"]["OpA"] == pytest.approx(2 * 1 + 6.0)


def test_group_write_round_trips_through_from_payload(tmp_path):
    """The group reads back the schema it writes, without going through Fit."""
    r1 = _make_individual_result(
        "OpA", best_val=1.0, samples_vals=[0.8, 1.0, 1.2], max_loglikelihood=-3.0
    )
    r2 = _make_individual_result(
        "OpB", best_val=2.0, samples_vals=[1.8, 2.0, 2.2], max_loglikelihood=-7.0
    )
    FitResultGroup([r1, r2]).write(tmp_path)

    with (tmp_path / "fit_results.json").open() as f:
        payload = json.load(f)
    recovered = FitResultGroup.from_payload(payload)

    assert isinstance(recovered, FitResultGroup)
    assert [r.free_parameters[0] for r in recovered.results] == ["OpA", "OpB"]
    assert [r.chi2_val for r in recovered.results] == pytest.approx([6.0, 14.0])
    assert recovered.results[0].best_fit_point["OpA"] == pytest.approx(1.0)


def test_group_write_merges_prior_specs(tmp_path):
    """Each fit's prior is collected into one map, and handed back to its own
    coefficient when the group is read again."""
    prior_a = {"dist": "uniform", "low": -2.0, "high": 2.0}
    prior_b = {"dist": "normal", "mean": 0.0, "std": 1.0}
    r1 = _make_individual_result("OpA", best_val=1.0, samples_vals=[1.0])
    r2 = _make_individual_result("OpB", best_val=2.0, samples_vals=[2.0])
    r1.prior_specs = {"OpA": prior_a}
    r2.prior_specs = {"OpB": prior_b}
    FitResultGroup([r1, r2]).write(tmp_path)

    with (tmp_path / "fit_results.json").open() as f:
        payload = json.load(f)
    assert payload["prior_specs"] == {"OpA": prior_a, "OpB": prior_b}

    recovered = FitResultGroup.from_payload(payload)
    assert [r.prior_specs for r in recovered.results] == [
        {"OpA": prior_a},
        {"OpB": prior_b},
    ]


# ---------------------------------------------------------------------------
# Fit: the FitResult of a fit on disk, plus the metadata describing it
# ---------------------------------------------------------------------------


def _make_written_result(**kwargs):
    """The FitResult a fitting routine produces, ready to be written."""
    defaults = dict(
        free_parameters=["OpA", "OpB"],
        best_fit_point={"OpA": 1.5, "OpB": 0.0},
        max_loglikelihood=-3.0,
        num_data=8,
    )
    defaults.update(kwargs)
    return FitResult(**defaults)


def test_fit_holds_its_fit_result():
    """A Fit is not a FitResult: it has one."""
    result = _make_written_result()
    fit = Fit(fit_results=result, fit_name="my_fit")

    assert not isinstance(fit, FitResult)
    assert fit.fit_results is result
    assert fit.fit_results.ndof == 6
    assert fit.fit_results.chi2_val == pytest.approx(6.0)


def test_fit_is_named_by_its_fit_name():
    """str(fit) is the fit name: reportengine builds the file name of a per-fit
    figure or table out of it, and the dataclass repr would be unusable there.
    """
    fit = Fit(fit_results=_make_written_result(), fit_name="my_fit")
    assert str(fit) == "my_fit"


def test_plot_label_prefers_the_label_and_falls_back_to_the_name():
    """A plot has to say which fit it is drawn from; the runcard's label is how
    the fit is presented, and the name is the fallback when it gave none."""
    result = _make_written_result()
    assert Fit(fit_results=result, fit_name="my_fit").plot_label == "my_fit"
    assert (
        Fit(fit_results=result, fit_name="my_fit", label=r"$\mathrm{Mine}$").plot_label
        == r"$\mathrm{Mine}$"
    )


def test_fit_metadata_defaults():
    fit = Fit(fit_results=_make_written_result(), fit_name="my_fit")
    assert fit.fit_name == "my_fit"
    assert fit.fit_type is None
    assert fit.use_quad is False
    assert fit.individual_fit is False


def test_label_is_given_by_the_caller_not_the_fit_directory(tmp_path):
    """A label is how a runcard presents a fit; nothing on disk records it."""
    out = _write_runcard(tmp_path / "my_fit")
    _make_written_result().write(out)

    assert Fit.from_folder(out).label is None
    assert (
        Fit.from_folder(out, label=r"$\mathrm{My\ fit}$").label == r"$\mathrm{My\ fit}$"
    )


def test_contours_are_given_by_the_caller_not_the_fit_directory(tmp_path):
    """Like a label, how a fit's contours are drawn is the runcard's choice."""
    out = _write_runcard(tmp_path / "my_fit")
    _make_written_result().write(out)

    assert Fit.from_folder(out).contours == "kde"
    assert Fit.from_folder(out, contours="gaussian").contours == "gaussian"


def _write_group(path):
    """The ``fit_results.json`` a ``run_individual_*_fits`` run leaves behind."""
    r1 = _make_individual_result("OpA", best_val=1.0, samples_vals=[0.8, 1.0, 1.2])
    r2 = _make_individual_result("OpB", best_val=2.0, samples_vals=[1.8, 2.0, 2.2])
    FitResultGroup([r1, r2]).write(path)
    return path


def _write_payload_of(action, path):
    """The payload *action* would have written: a summary when it ran individually.

    A fit directory whose runcard and results disagree is rejected, so a test
    that is not about that must write the payload its action implies.
    """
    if action.startswith("run_individual_"):
        return _write_group(path)
    _make_written_result().write(path)
    return path


def _write_runcard(path, use_quad=False, action="run_analytic_fit"):
    """The runcard copy a smefit run leaves in the fit directory."""
    (path / "input").mkdir(parents=True, exist_ok=True)
    config = {"use_quad": use_quad}
    if action is not None:
        config["actions_"] = [action]
    (path / "input" / "runcard.yaml").write_text(yaml.dump(config))
    return path


def test_written_payload_carries_no_metadata(tmp_path):
    """A fit's json holds the numbers it produced, not how it was configured."""
    _make_written_result().write(tmp_path)

    with (tmp_path / "fit_results.json").open() as f:
        payload = json.load(f)

    assert "use_quad" not in payload
    assert "fit_type" not in payload
    assert "individual_fit" not in payload
    assert payload["max_loglikelihood"] == pytest.approx(-3.0)


def test_fit_from_folder_roundtrip(tmp_path):
    out = _write_runcard(tmp_path / "my_fit", use_quad=True)
    _make_written_result(
        samples={"OpA": jnp.array([1.0, 2.0]), "OpB": jnp.array([0.0, 1.0])}
    ).write(out)

    recovered = Fit.from_folder(out)

    assert isinstance(recovered, Fit)
    # the directory name is the identity of a fit on disk
    assert recovered.fit_name == "my_fit"
    assert isinstance(recovered.fit_results, FitResult)
    assert recovered.fit_results.max_loglikelihood == pytest.approx(-3.0)
    assert list(recovered.fit_results.samples["OpA"]) == pytest.approx([1.0, 2.0])
    assert recovered.path == out


# ---------------------------------------------------------------------------
# The fit's RGE matrices, and rebuilding from the fit
# ---------------------------------------------------------------------------

_RGE_SETTINGS = {
    "init_scale": 1000.0,
    "smeft_accuracy": "integrate",
    "adm_QCD": False,
    "yukawa": "top",
}


def _write_rge(path):
    from smefit.rge import RGEMatrix

    RGEMatrix(
        stacked_mats=jnp.array([[[1.0]]]),
        obs_operators=["Op1"],
        init_operators=["OpA"],
        scales=[100.0],
        settings=_RGE_SETTINGS,
    ).write(path)


def _fit_with(tmp_path, rge=None, with_matrix=False):
    out = _write_runcard(tmp_path / "my_fit")
    _make_written_result().write(out)
    if rge is not None:
        rc = yaml.safe_load((out / "input" / "runcard.yaml").read_text())
        rc["rge"] = rge
        (out / "input" / "runcard.yaml").write_text(yaml.dump(rc))
    if with_matrix:
        _write_rge(out)
    return Fit.from_folder(out)


def test_rge_cache_is_none_without_a_matrix(tmp_path):
    assert _fit_with(tmp_path).rge_cache is None


def test_rge_cache_loads_the_matrices_the_fit_wrote(tmp_path):
    fit = _fit_with(tmp_path, with_matrix=True)

    cache = fit.rge_cache
    assert cache.settings == _RGE_SETTINGS
    assert cache.frames[100.0].loc["Op1", "OpA"] == pytest.approx(1.0)
    assert cache.source == fit.path / "rge_matrix.pkl"
    # loaded once, then kept
    assert fit.rge_cache is cache


def test_a_hand_built_fit_has_no_rge_cache():
    fit = Fit(fit_results=_make_written_result(), fit_name="my_fit")

    assert fit.path is None
    assert fit.rge_cache is None


def test_rebuild_runcard_carries_the_fit_rge_cache(tmp_path):
    fit = _fit_with(
        tmp_path,
        rge={"init_scale": 1000.0, "rg_matrix": "elsewhere.pkl"},
        with_matrix=True,
    )

    runcard = fit.rebuild_runcard()

    # the fit's own matrices win over whatever its runcard pointed at
    assert runcard["rge"]["rg_matrix"] == str(fit.path / "rge_matrix.pkl")
    assert runcard["rge"]["init_scale"] == 1000.0
    # the record of how the fit was run is untouched
    assert fit.fit_runcard["rge"]["rg_matrix"] == "elsewhere.pkl"


def test_rebuild_runcard_does_not_load_the_matrices(tmp_path, monkeypatch):
    """Rebuilding hands the file on; only code reading rge_cache loads it."""
    from smefit.rge import RGECache

    fit = _fit_with(tmp_path, rge={"init_scale": 1000.0}, with_matrix=True)
    monkeypatch.setattr(RGECache, "load", lambda *a: pytest.fail("loaded"))

    fit.rebuild_runcard()


def test_rebuild_runcard_without_a_matrix_is_the_fit_runcard(tmp_path):
    fit = _fit_with(tmp_path, rge={"init_scale": 1000.0})

    assert fit.rebuild_runcard() == fit.fit_runcard


def test_rebuild_runcard_adds_no_rge_block_to_a_fit_without_one(tmp_path):
    fit = _fit_with(tmp_path, with_matrix=True)

    assert "rge" not in fit.rebuild_runcard()


# ---------------------------------------------------------------------------
# Checking a rebuild against the fit's input manifest
# ---------------------------------------------------------------------------


def _fit_on_database(tmp_path, fixtures_data_path, fixtures_theory_path):
    """A fit run on a writable copy of the fixture database, with its input_manifest."""
    import shutil

    from smefit.input_manifest import InputManifest

    data, theory = tmp_path / "commondata", tmp_path / "theory"
    shutil.copytree(fixtures_data_path, data)
    shutil.copytree(fixtures_theory_path, theory)
    datasets = [{"name": "TESTDATA", "order": "NLO"}]

    out = tmp_path / "my_fit"
    (out / "input").mkdir(parents=True)
    runcard = {
        "data_path": str(data),
        "theory_path": str(theory),
        "datasets": datasets,
        "actions_": ["run_analytic_fit"],
    }
    (out / "input" / "runcard.yaml").write_text(yaml.dump(runcard))
    _make_written_result().write(out)
    InputManifest.from_runcard(runcard).write(out)
    return Fit.from_folder(out), data, theory


def test_rebuild_from_unchanged_inputs_does_not_warn(
    tmp_path, caplog, fixtures_data_path, fixtures_theory_path
):
    fit, _, _ = _fit_on_database(tmp_path, fixtures_data_path, fixtures_theory_path)

    with caplog.at_level("WARNING", logger="smefit.fit_result"):
        fit.rebuild_runcard()

    assert caplog.records == []


def test_rebuild_from_changed_inputs_raises_naming_them(
    tmp_path, fixtures_data_path, fixtures_theory_path
):
    fit, _, theory = _fit_on_database(
        tmp_path, fixtures_data_path, fixtures_theory_path
    )
    with open(theory / "TESTDATA.json", "a") as f:
        f.write("\n")

    with pytest.raises(ValueError, match="theory/TESTDATA.json: changed"):
        fit.rebuild_runcard()


def test_rebuild_from_changed_inputs_can_be_allowed(
    tmp_path, caplog, fixtures_data_path, fixtures_theory_path
):
    fit, _, theory = _fit_on_database(
        tmp_path, fixtures_data_path, fixtures_theory_path
    )
    with open(theory / "TESTDATA.json", "a") as f:
        f.write("\n")

    with caplog.at_level("WARNING", logger="smefit.fit_result"):
        runcard = fit.rebuild_runcard(allow_changed_inputs=True)

    assert "theory/TESTDATA.json: changed" in caplog.text
    assert runcard == fit.fit_runcard


def test_rebuild_with_a_missing_input_only_warns(
    tmp_path, caplog, fixtures_data_path, fixtures_theory_path
):
    """A rebuild that needs the file fails loading it; one that does not is fine."""
    fit, data, _ = _fit_on_database(tmp_path, fixtures_data_path, fixtures_theory_path)
    (data / "TESTDATA.yaml").unlink()

    with caplog.at_level("WARNING", logger="smefit.fit_result"):
        runcard = fit.rebuild_runcard()

    assert "commondata/TESTDATA.yaml: missing" in caplog.text
    assert runcard == fit.fit_runcard


def test_rebuild_with_a_different_smefit_only_warns(
    tmp_path, caplog, fixtures_data_path, fixtures_theory_path
):
    import json

    fit, _, _ = _fit_on_database(tmp_path, fixtures_data_path, fixtures_theory_path)
    manifest = fit.path / "input" / "manifest.json"
    payload = json.loads(manifest.read_text())
    payload["smefit_commit"] = "old-commit"
    manifest.write_text(json.dumps(payload))
    fit = Fit.from_folder(fit.path)

    with caplog.at_level("WARNING", logger="smefit.fit_result"):
        fit.rebuild_runcard()

    assert "smefit commit: old-commit ->" in caplog.text


def test_rebuild_of_a_fit_without_a_manifest_is_unchecked(tmp_path, caplog):
    fit = _fit_with(tmp_path)

    with caplog.at_level("INFO", logger="smefit.fit_result"):
        fit.rebuild_runcard()

    assert "has no input manifest" in caplog.text


def test_rebuild_without_a_database_directory_only_warns(
    tmp_path, caplog, fixtures_data_path, fixtures_theory_path
):
    """An absent commondata directory must not block e.g. a theory-only rebuild."""
    import shutil

    fit, data, _ = _fit_on_database(tmp_path, fixtures_data_path, fixtures_theory_path)
    shutil.rmtree(data)

    with caplog.at_level("WARNING", logger="smefit.fit_result"):
        runcard = fit.rebuild_runcard()

    assert "commondata/TESTDATA.yaml: missing" in caplog.text
    assert runcard == fit.fit_runcard


# ---------------------------------------------------------------------------
# Fit metadata: read from the runcard, never from the payload
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_quad", [True, False])
def test_use_quad_comes_from_the_runcard(tmp_path, use_quad):
    out = _write_runcard(tmp_path / "my_fit", use_quad=use_quad)
    _make_written_result().write(out)

    assert Fit.from_folder(out).use_quad is use_quad


def test_fixed_coefficients_are_those_held_at_a_value():
    """Only a constant value counts; an expr coefficient has a distribution."""
    fit = Fit(
        fit_results=_make_written_result(),
        fit_name="my_fit",
        fit_runcard={
            "coefficients": {
                "OpA": {"free": True, "prior": {"dist": "uniform"}},
                "OpB": {"free": False, "vars": ["OpA"], "expr": "OpA**2"},
                "OpC": {"free": False, "value": 0.0},
            }
        },
    )

    assert fit.fixed_coefficients == ["OpC"]


def test_fixed_coefficients_is_empty_without_a_runcard():
    assert (
        Fit(fit_results=_make_written_result(), fit_name="f").fixed_coefficients == []
    )


def test_use_quad_ignores_a_stale_payload_entry(tmp_path):
    """Fits written when use_quad was serialised must not be believed."""
    out = _write_runcard(tmp_path / "my_fit", use_quad=True)
    _make_written_result().write(out)
    with (out / "fit_results.json").open() as f:
        payload = json.load(f)
    payload["use_quad"] = False
    (out / "fit_results.json").write_text(json.dumps(payload))

    assert Fit.from_folder(out).use_quad is True


@pytest.mark.parametrize(
    "action, fit_type",
    [
        ("run_analytic_fit", "analytic"),
        ("run_hessian_fit", "hessian"),
        ("run_ultranest_fit", "ultranest"),
        ("run_blackjax_fit", "blackjax"),
        ("run_individual_analytic_fits", "analytic"),
        ("run_individual_blackjax_fits", "blackjax"),
    ],
)
def test_fit_type_comes_from_the_runcard_action(tmp_path, action, fit_type):
    out = _write_runcard(tmp_path / "my_fit", action=action)
    _write_payload_of(action, out)

    assert Fit.from_folder(out).fit_type == fit_type


def test_fit_type_ignores_the_arguments_of_an_action(tmp_path):
    out = _write_runcard(tmp_path / "my_fit", action="run_analytic_fit(main=True)")
    _make_written_result().write(out)

    assert Fit.from_folder(out).fit_type == "analytic"


def test_fit_type_looks_past_a_nested_namespace_entry(tmp_path):
    """An ``actions_`` entry that nests actions under a namespace is a mapping."""
    out = tmp_path / "my_fit"
    (out / "input").mkdir(parents=True)
    (out / "input" / "runcard.yaml").write_text(
        yaml.dump({"actions_": [{"scan": ["plot_chi2"]}, "run_hessian_fit"]})
    )
    _make_written_result().write(out)

    assert Fit.from_folder(out).fit_type == "hessian"


def test_fit_type_is_unset_when_no_fit_action_ran(tmp_path, caplog):
    out = _write_runcard(tmp_path / "my_fit", action="report")
    _make_written_result().write(out)

    assert Fit.from_folder(out).fit_type is None
    assert "no known fit action" in caplog.text


def test_individual_fit_comes_from_the_runcard_action(tmp_path):
    out = _write_runcard(tmp_path / "my_fit", action="run_individual_ultranest_fits")
    _write_group(out)

    assert Fit.from_folder(out).individual_fit is True


def test_a_joint_action_is_not_an_individual_fit(tmp_path):
    out = _write_runcard(tmp_path / "my_fit", action="run_ultranest_fit")
    _make_written_result().write(out)

    assert Fit.from_folder(out).individual_fit is False


def test_a_fit_without_a_runcard_cannot_be_loaded(tmp_path):
    """Numbers alone are not a fit: how they were produced is required."""
    out = tmp_path / "no_runcard"
    _make_written_result().write(out)

    with pytest.raises(FileNotFoundError, match="runcard.yaml"):
        Fit.from_folder(out)


def test_a_fit_without_results_cannot_be_loaded(tmp_path):
    out = _write_runcard(tmp_path / "no_results")

    with pytest.raises(FileNotFoundError, match="fit_results.json"):
        Fit.from_folder(out)


def test_an_unparsable_payload_names_the_file_at_fault(tmp_path):
    """A decoder locates the fault within a file; from_folder names the file.

    Two are read, so a bare "line 1 column 2" would not say which.
    """
    out = _write_runcard(tmp_path / "bad_json")
    (out / "fit_results.json").write_text("{not json")

    with pytest.raises(ValueError, match=r"fit_results\.json' is not valid JSON"):
        Fit.from_folder(out)


def test_an_unparsable_runcard_names_the_file_at_fault(tmp_path):
    """A truncated runcard is a broken fit directory, not a PyYAML traceback."""
    out = _write_runcard(tmp_path / "bad_yaml")
    _make_written_result().write(out)
    (out / "input" / "runcard.yaml").write_text(
        "actions_: [run_analytic_fit\n bad: : :"
    )

    with pytest.raises(ValueError, match=r"runcard\.yaml' is not valid YAML"):
        Fit.from_folder(out)


def test_fit_from_folder_on_an_individual_fit_summary(tmp_path):
    """A summary is read back as the group of single-parameter fits it is."""
    _write_runcard(tmp_path, action="run_individual_analytic_fits")
    r1 = _make_individual_result(
        "OpA", best_val=1.0, samples_vals=[0.8, 1.0, 1.2], max_loglikelihood=-3.0
    )
    r2 = _make_individual_result(
        "OpB", best_val=2.0, samples_vals=[1.8, 2.0, 2.2], max_loglikelihood=-7.0
    )
    FitResultGroup([r1, r2]).write(tmp_path)

    recovered = Fit.from_folder(tmp_path)

    assert recovered.individual_fit is True
    assert recovered.fit_type == "analytic"
    assert isinstance(recovered.fit_results, FitResultGroup)
    assert [r.free_parameters[0] for r in recovered.fit_results.results] == [
        "OpA",
        "OpB",
    ]


def test_an_individual_fit_keeps_every_coefficient_its_own_numbers(tmp_path):
    """Each result is a genuine one-parameter fit, not a slice of a joint one."""
    _write_runcard(tmp_path, action="run_individual_ultranest_fits")
    r1 = _make_individual_result(
        "OpA", best_val=1.0, samples_vals=[0.8, 1.0, 1.2], max_loglikelihood=-3.0
    )
    r1.logz = -8.0
    r2 = _make_individual_result(
        "OpB", best_val=2.0, samples_vals=[1.8, 2.0, 2.2], max_loglikelihood=-7.0
    )
    r2.logz = -9.0
    FitResultGroup([r1, r2]).write(tmp_path)

    first, second = Fit.from_folder(tmp_path).fit_results.results

    assert first.chi2_val == pytest.approx(6.0)
    assert second.chi2_val == pytest.approx(14.0)
    assert (first.logz, second.logz) == (-8.0, -9.0)
    assert first.best_fit_point["OpA"] == pytest.approx(1.0)
    assert first.samples["OpA"] == pytest.approx([0.8, 1.0, 1.2])
    # one free parameter each: the ndof of a one-at-a-time fit, not of a joint one
    assert first.n_free == 1
    assert first.ndof == r1.ndof


def test_a_summary_payload_under_a_joint_action_is_rejected(tmp_path):
    """The action says how to read the payload; a payload that disagrees is an error.

    Nothing about how a fit was run is written to ``fit_results.json``, so its
    shape is never what decides — it is only checked against the action.
    """
    _write_runcard(tmp_path, action="run_analytic_fit")
    _write_group(tmp_path)

    with pytest.raises(ValueError, match="inconsistent"):
        Fit.from_folder(tmp_path)


def test_a_joint_payload_under_an_individual_action_is_rejected(tmp_path):
    _write_runcard(tmp_path, action="run_individual_analytic_fits")
    _make_written_result().write(tmp_path)

    with pytest.raises(ValueError, match="inconsistent"):
        Fit.from_folder(tmp_path)


# ---------------------------------------------------------------------------
# FitResultGroup — the per-coefficient fields read under the FitResult names
# ---------------------------------------------------------------------------


def test_group_free_parameters_lists_every_coefficient_fitted():
    """Under the FitResult name, so that a routine reading one coefficient at
    a time — the bounds — reads both kinds of fit the same way."""
    r1 = _make_individual_result("OpA", best_val=1.0, samples_vals=[0.8, 1.2])
    r2 = _make_individual_result("OpB", best_val=2.0, samples_vals=[1.8, 2.2])

    assert FitResultGroup([r1, r2]).free_parameters == ["OpA", "OpB"]


def test_group_best_fit_point_takes_each_coefficient_from_its_own_fit():
    """An individual fit also stores the other coefficients, at their fixed
    values: the group must read each one from the fit that varied it."""
    r1 = FitResult(
        free_parameters=["OpA"],
        best_fit_point={"OpA": 1.0, "OpB": 0.0},
        max_loglikelihood=-5.0,
        num_data=10,
    )
    r2 = FitResult(
        free_parameters=["OpB"],
        best_fit_point={"OpA": 0.0, "OpB": 2.0},
        max_loglikelihood=-5.0,
        num_data=10,
    )

    assert FitResultGroup([r1, r2]).best_fit_point == {"OpA": 1.0, "OpB": 2.0}


def test_group_samples_merges_the_individual_posteriors():
    """Each coefficient's samples come from its own single-parameter fit."""
    r1 = _make_individual_result("OpA", best_val=1.0, samples_vals=[0.8, 1.2])
    r2 = _make_individual_result("OpB", best_val=2.0, samples_vals=[1.8, 2.2])

    samples = FitResultGroup([r1, r2]).samples

    assert list(samples) == ["OpA", "OpB"]
    assert samples["OpA"] == pytest.approx([0.8, 1.2])
    assert samples["OpB"] == pytest.approx([1.8, 2.2])


def test_group_samples_is_none_when_no_fit_kept_any():
    """Same absent-samples signal as FitResult, so consumers test it once."""
    result = _make_result(free=("OpA",), samples=None)

    assert FitResultGroup([result]).samples is None


@pytest.mark.parametrize("individual", [False, True])
def test_likelihood_ratio_pulls_use_the_original_one_parameter_model(
    fixtures_data_path, fixtures_theory_path, individual
):
    # OpB contributes 0.5 units along OpA to the full likelihood. Individual
    # fits drop an expression that does not depend on the target coefficient.
    # OpA's starting point is deliberately far from the zero null.
    runcard = {
        "data_path": str(fixtures_data_path),
        "theory_path": str(fixtures_theory_path),
        "datasets": [{"name": "TESTDATA", "order": "NLO"}],
        "coefficients": {
            "Const": {"free": False, "value": 1.0},
            "OpA": {"baseline_value": 6.0},
            "OpB": {"free": False, "vars": ["Const"], "expr": "Const"},
        },
    }
    shift = 9.0 if individual else 9.5
    result = _make_result(free=["OpA"], best_fit={"OpA": -shift}, samples=None)
    fit = Fit(
        FitResultGroup([result]) if individual else result, "test", fit_runcard=runcard
    )
    # In TESTDATA the errors divided by the bin index are constant, with
    # independent stat and UNCORR pieces and a single shared CORR piece.
    sigma = math.sqrt((0.1**2 + 0.05**2) / 3 + 0.02**2)
    # The best fit is negative, and so is the pull.
    assert fit.pulls("likelihood_ratio", ["OpA"]) == {
        "OpA": (pytest.approx(-shift / sigma, rel=1e-4), False)
    }


def _sampled_fit():
    return Fit(_make_result(free=["OpA"], samples={"OpA": jnp.zeros(4)}), "sampled")


def _sampleless_fit():
    return Fit(_make_result(free=["OpA"]), "sampleless")


@pytest.mark.parametrize(
    ("pull_types", "expected"),
    [
        (None, ["eti"]),
        # as an action argument, plot_coefficient_pulls(pull_types="...")
        ("likelihood_ratio", ["likelihood_ratio"]),
        (("hdi", "likelihood_ratio", "eti"), ["hdi", "likelihood_ratio", "eti"]),
        # an unknown name is left for Fit.pulls to refuse
        (("b", "a"), ["b", "a"]),
    ],
)
def test_pull_settings(pull_types, expected, caplog):
    assert pull_settings(pull_types, _sampled_fit()) == expected
    assert not caplog.records


def test_pull_settings_reject_an_empty_list():
    with pytest.raises(ValueError, match="pull_types is empty"):
        pull_settings([], _sampled_fit())


@pytest.mark.parametrize(
    ("pull_types", "expected", "message"),
    [
        # the default
        (None, ["likelihood_ratio"], "no eti pulls: plotting its likelihood_ratio "),
        (["eti", "hdi"], ["likelihood_ratio"], "no eti or hdi pulls: plotting its "),
        # once, in the place of the first type asked for
        (
            ["hdi", "likelihood_ratio", "eti"],
            ["likelihood_ratio"],
            "no hdi or eti pulls: plotting only its likelihood_ratio pulls.",
        ),
    ],
)
def test_pull_settings_replace_the_types_needing_samples_for_a_fit_without(
    pull_types, expected, message, caplog
):
    assert pull_settings(pull_types, _sampleless_fit()) == expected
    [record] = caplog.records
    assert record.levelname == "WARNING"
    assert "Fit 'sampleless' stored no posterior samples" in record.getMessage()
    assert message in record.getMessage()


def test_pull_settings_leave_a_fit_without_samples_alone_if_it_needs_none(caplog):
    assert pull_settings("likelihood_ratio", _sampleless_fit()) == ["likelihood_ratio"]
    assert not caplog.records


def test_pull_settings_replace_nothing_for_a_set_of_individual_fits_with_samples():
    fit = _individual_fit("individual", {"OtG": jnp.zeros(4)})
    assert pull_settings(None, fit) == ["eti"]


def test_pulls_refuse_an_unknown_pull_type():
    with pytest.raises(ValueError, match="Unknown pull_type 'lr'"):
        Fit(_make_result(free=["OpA"]), "single").pulls("lr")


def test_likelihood_ratio_pulls_refuse_a_different_basis():
    fit = Fit(
        _make_result(free=["PC1"]),
        "rotated",
        fit_runcard={"coefficients": {"OpA": {}}},
    )
    with pytest.raises(ValueError, match=r"rotated.*PC1.*OpA"):
        fit.pulls("likelihood_ratio", ["PC1"])


def test_likelihood_ratio_pulls_refuse_a_fit_without_free_coefficients():
    fit = Fit(FitResultGroup([]), "empty", fit_runcard={"coefficients": {}})
    with pytest.raises(ValueError, match="no free coefficients"):
        fit.pulls("likelihood_ratio")


def test_likelihood_ratio_pulls_refuse_a_bayesian_update():
    fit = Fit(
        _make_result(free=["OpA"]),
        "update",
        fit_runcard={"coefficients": {"OpA": {}}, "bayesian_update": {"fit": "prev"}},
    )
    with pytest.raises(ValueError, match="Bayesian update"):
        fit.pulls("likelihood_ratio")


def _likelihood_ratio_pull(monkeypatch, chi2, best_value, prior_specs=None):
    """The likelihood-ratio pull of OpA in a one-coefficient fit whose stored
    best fit is ``best_value`` and whose likelihood is ``chi2``."""
    from smefit.api import smefitAPI

    monkeypatch.setattr(smefitAPI, "chi2", lambda **kwargs: chi2)
    result = _make_result(free=["OpA"], best_fit={"OpA": best_value})
    result.prior_specs = prior_specs
    fit = Fit(result, "single", fit_runcard={"coefficients": {"OpA": {}}})
    ((pull, is_lower_bound),) = fit.pulls("likelihood_ratio", ["OpA"]).values()
    assert not is_lower_bound
    return pull


def test_likelihood_ratio_pull_is_zero_when_a_sampled_best_fit_misses_a_minimum_at_zero(
    monkeypatch,
):
    """A sampler stores its best sample, not the minimum: with the minimum at
    zero, chi2 at the stored point is above chi2 at zero. That is a zero pull,
    not an error."""

    def chi2(c):
        return 1.0 + (c[0] / 0.1) ** 2

    assert _likelihood_ratio_pull(monkeypatch, chi2, 0.01) == pytest.approx(
        0.0, abs=1e-3
    )


def test_likelihood_ratio_pull_is_taken_from_the_minimum_not_the_stored_best_fit(
    monkeypatch, caplog
):
    # Minimum at 0.5 with width 0.1: a 5 sigma pull. The stored point, 0.48,
    # lies 0.04 above the minimum in chi2, which would give 4.996.
    def chi2(c):
        return 1.0 + ((c[0] - 0.5) / 0.1) ** 2

    with caplog.at_level("WARNING", logger="smefit.fit_result"):
        pull = _likelihood_ratio_pull(monkeypatch, chi2, 0.48)
    assert pull == pytest.approx(5.0, rel=1e-4)
    # Sampling noise, well below one unit of chi2: nothing to warn about.
    assert not caplog.records


def test_likelihood_ratio_pull_finds_a_deeper_minimum_than_the_stored_one(
    monkeypatch, caplog
):
    """Two minima, near -1 and +1, the one at -1 deeper by about 2: a stored
    best fit in the shallower one still gives the pull of the deeper, sign
    included, and the report says the stored point is not at the minimum."""

    def chi2(c):
        return 10.0 * (c[0] ** 2 - 1.0) ** 2 + c[0]

    grid = np.linspace(-2.0, 2.0, 400_001)
    minimum = np.min(10.0 * (grid**2 - 1.0) ** 2 + grid)
    with caplog.at_level("WARNING", logger="smefit.fit_result"):
        pull = _likelihood_ratio_pull(monkeypatch, chi2, 1.0)
    assert pull == pytest.approx(-math.sqrt(10.0 - minimum), rel=1e-4)
    assert "above the minimum" in caplog.text


@pytest.mark.parametrize("minimum", [-0.5, 0.5])
def test_likelihood_ratio_pull_takes_the_sign_of_the_minimum(monkeypatch, minimum):
    def chi2(c):
        return 1.0 + ((c[0] - minimum) / 0.1) ** 2

    assert _likelihood_ratio_pull(monkeypatch, chi2, minimum) == pytest.approx(
        5.0 * np.sign(minimum), rel=1e-4
    )


def test_likelihood_ratio_pull_keeps_to_a_prior_that_stops_at_zero(monkeypatch):
    """The data prefer a negative coefficient, which the prior forbids: the
    fit's best fit is zero, and so is its pull."""

    def chi2(c):
        return 1.0 + ((c[0] + 0.5) / 0.1) ** 2

    prior = {"OpA": {"dist": "uniform", "low": 0.0, "high": 1.0}}
    assert _likelihood_ratio_pull(monkeypatch, chi2, 0.001, prior) == pytest.approx(
        0.0, abs=1e-3
    )


def test_likelihood_ratio_pulls_refuse_a_non_finite_chi2(monkeypatch):
    def chi2(c):
        return jnp.nan * c[0]

    with pytest.raises(ValueError, match="non-finite chi2"):
        _likelihood_ratio_pull(monkeypatch, chi2, 0.5)


def test_likelihood_ratio_pulls_refuse_a_non_finite_best_fit(monkeypatch):
    with pytest.raises(ValueError, match="non-finite best-fit value"):
        _likelihood_ratio_pull(monkeypatch, lambda c: c[0] ** 2, float("nan"))


# ---------------------------------------------------------------------------
# Fit.pulls: the eti and hdi pull types
# ---------------------------------------------------------------------------


def _gaussian_draws(mean, width, size=20000):
    """Draws at the Gaussian quantiles: a posterior with no sampling noise."""
    from scipy.stats import norm

    return jnp.array(mean + width * norm.ppf((np.arange(size) + 0.5) / size))


@pytest.mark.parametrize("pull_type", ["eti", "hdi"])
def test_marginal_pulls_read_each_posterior_in_the_requested_order(pull_type):
    fit = _joint_fit(
        "global",
        {"OtG": _gaussian_draws(1.0, 0.5), "OpQM": _gaussian_draws(0.0, 1.0)},
    )

    pulls = fit.pulls(pull_type, ["OpQM", "OtG"])

    assert list(pulls) == ["OpQM", "OtG"]
    assert pulls["OpQM"] == (0.0, False)
    assert pulls["OtG"][0] == pytest.approx(2.0, abs=0.05)
    assert not pulls["OtG"][1]


@pytest.mark.parametrize("pull_type", ["eti", "hdi"])
def test_marginal_pulls_are_negative_for_a_posterior_below_zero(pull_type):
    fit = _joint_fit(
        "global",
        {"OtG": _gaussian_draws(-1.0, 0.5), "OpQM": _gaussian_draws(0.6, 0.4)},
    )

    pulls = fit.pulls(pull_type)

    assert pulls["OtG"] == (pytest.approx(-2.0, abs=0.05), False)
    assert pulls["OpQM"] == (pytest.approx(1.5, abs=0.05), False)


def test_marginal_pulls_read_a_set_of_individual_fits():
    fit = _individual_fit("individual", {"OtG": _gaussian_draws(-0.6, 0.4)})

    [(pull, lower_bound)] = fit.pulls("eti").values()

    assert pull == pytest.approx(-1.5, abs=0.01)
    assert not lower_bound


@pytest.mark.parametrize("pull_type", ["eti", "hdi"])
def test_marginal_pulls_need_posterior_samples(pull_type):
    """Asked for directly, a pull type is never swapped for another: that is
    for a report to decide (pull_settings)."""
    fit = Fit(fit_results=_make_result(free=["OtG"]), fit_name="no_samples")

    with pytest.raises(
        ValueError, match=f"no_samples.*no posterior samples.*no {pull_type} pulls"
    ):
        fit.pulls(pull_type)


def test_marginal_pulls_pass_a_prior_edge_at_zero_as_a_bound(monkeypatch):
    seen = {}

    def recording(values, interval_type, bounds):
        seen[float(values[0])] = bounds
        return 0.0, False

    monkeypatch.setattr("smefit.fit_result.credible_pull", recording)
    _prior_fit({"OtG": _POSITIVE, "OpQM": _GAUSSIAN}).pulls("hdi")

    assert seen == {1.0: (0.0, None), 2.0: None}


def test_marginal_pulls_of_a_posterior_piled_up_at_a_prior_edge_at_zero(caplog):
    """A sign-definite coefficient whose posterior is largest at zero: zero is
    in every HDI, so no pull. It is also the lowest value of the posterior,
    outside every ETI, so it has no ETI pull, and the others keep theirs."""
    fit = _prior_fit({"OtG": _POSITIVE, "OpQM": _GAUSSIAN})
    fit.fit_results.samples = {
        "OtG": jnp.abs(_gaussian_draws(0.0, 1.0)),
        "OpQM": _gaussian_draws(0.0, 1.0),
    }

    assert fit.pulls("hdi", "OtG") == {"OtG": (0.0, False)}
    eti = fit.pulls("eti")
    assert eti["OtG"] is None
    assert eti["OpQM"] == (0.0, False)
    assert "No eti pull in fit 'fit' for OtG" in caplog.text


# ---------------------------------------------------------------------------
# Fit.confidence_bounds
# ---------------------------------------------------------------------------


def _joint_fit(name, samples):
    """A joint fit as the bounds see one: samples for every free coefficient,
    drawn together."""
    return Fit(
        fit_results=_make_result(
            free=tuple(samples),
            samples={key: jnp.array(vals) for key, vals in samples.items()},
        ),
        fit_name=name,
    )


def _individual_fit(name, samples):
    """A one-coefficient-at-a-time fit: one single-parameter FitResult each,
    which is what a `fits:` entry pointing at an individual_fits output loads
    as."""
    return Fit(
        fit_results=FitResultGroup(
            [
                _make_individual_result(key, best_val=0.0, samples_vals=vals)
                for key, vals in samples.items()
            ]
        ),
        fit_name=name,
    )


# percentile p of 0..1000 is 10 * p, so the 68% interval is [160, 840], the
# 95% one [25, 975]
_RAMP = list(range(0, 1001))


@pytest.fixture
def joint_fit():
    return _joint_fit("fit_a", {"OtG": _RAMP, "OpQM": [1.0, 2.0, 3.0]})


def _single(bounds):
    """``(low, high)`` of a coefficient whose region is one interval,
    as every equal-tailed one is."""
    ((low, high),) = bounds
    return low, high


def test_confidence_bounds_are_equal_tailed_percentiles(joint_fit):
    """68% means 16/84 — the convention the old report pipeline used, and the
    one the tables have always quoted."""
    assert _single(joint_fit.confidence_bounds(68)["OtG"]) == pytest.approx(
        (160.0, 840.0)
    )


def test_confidence_bounds_at_95_percent(joint_fit):
    assert _single(joint_fit.confidence_bounds(95)["OtG"]) == pytest.approx(
        (25.0, 975.0)
    )


def test_confidence_bounds_cover_every_free_coefficient_in_order(joint_fit):
    """Consumers iterate the result directly, so it keeps the fit's order."""
    assert list(joint_fit.confidence_bounds(68)) == ["OtG", "OpQM"]


def test_confidence_bounds_leave_out_a_coefficient_without_samples():
    fit = Fit(
        fit_results=_make_result(
            free=("OtG", "OpQM"), samples={"OtG": jnp.array(_RAMP)}
        ),
        fit_name="fit",
    )

    assert list(fit.confidence_bounds(68)) == ["OtG"]


def test_confidence_bounds_ignore_nans():
    """A sampler that wrote a NaN should shrink the sample, not the bounds to
    NaN."""
    with_nan = _joint_fit("fit", {"OtG": [0.0, 1.0, 2.0, math.nan]})
    without = _joint_fit("fit", {"OtG": [0.0, 1.0, 2.0]})

    assert _single(with_nan.confidence_bounds(68)["OtG"]) == pytest.approx(
        _single(without.confidence_bounds(68)["OtG"])
    )


def test_confidence_bounds_reproduce_a_gaussian_sigma():
    """The percentile bounds of a Gaussian posterior are the familiar
    +-sigma."""
    rng = np.random.default_rng(0)
    fit = _joint_fit("fit", {"OtG": rng.normal(loc=2.0, scale=0.5, size=200_000)})

    low, high = _single(fit.confidence_bounds(68.27)["OtG"])

    assert (high + low) / 2 == pytest.approx(2.0, abs=0.01)
    assert (high - low) / 2 == pytest.approx(0.5, rel=0.02)


@pytest.mark.parametrize("level", [0, 100, -5, 0.95, 120])
def test_confidence_bounds_reject_a_level_that_is_not_a_percentage(joint_fit, level):
    """`confidence_level: 0.95` is the plausible mistake, and it would
    silently give a 0.95% interval."""
    with pytest.raises(ValueError, match="between 1 and 100"):
        joint_fit.confidence_bounds(level)


def test_confidence_bounds_default_to_the_equal_tailed_interval(joint_fit):
    assert joint_fit.confidence_bounds(
        68, interval_type="eti"
    ) == joint_fit.confidence_bounds(68)


def test_confidence_bounds_take_the_interval_type_asked_for(monkeypatch):
    """The per-call interval_type picks the construction; the default stays
    equal-tailed."""
    monkeypatch.setitem(
        credible_intervals._INTERVAL_TYPES, "fake", lambda _v, _l, _b: [(-1.0, 1.0)]
    )
    fit = _joint_fit("fit_a", {"OtG": _RAMP})

    assert _single(fit.confidence_bounds(68, interval_type="fake")["OtG"]) == (
        pytest.approx((-1.0, 1.0))
    )
    assert _single(fit.confidence_bounds(68)["OtG"]) == pytest.approx((160.0, 840.0))


def test_confidence_bounds_keep_every_piece_of_a_disjoint_region(monkeypatch):
    """An interval type may split a multimodal posterior into several pieces;
    the bounds keep them all, in the order the interval type gives them."""
    pieces = [(-2.0, -1.0), (1.0, 2.0)]
    monkeypatch.setitem(
        credible_intervals._INTERVAL_TYPES, "fake", lambda _v, _l, _b: pieces
    )
    fit = _joint_fit("fit_a", {"OtG": _RAMP})

    assert fit.confidence_bounds(68, interval_type="fake")["OtG"] == pieces


def test_confidence_bounds_bound_only_the_params_asked_for(joint_fit):
    """In the fit's order, not the order asked, and a name the fit does not
    bound is ignored."""
    assert list(joint_fit.confidence_bounds(68, params=["OpQM", "OtG", "OpNope"])) == [
        "OtG",
        "OpQM",
    ]
    assert list(joint_fit.confidence_bounds(68, params=["OpQM"])) == ["OpQM"]


def _counting_interval(monkeypatch, name="counting"):
    """Register an interval type that records the first sample of every
    coefficient it bounds — OtG's samples start at 0, OpQM's at 1."""
    calls = []

    def counting(values, _level, _bounds):
        calls.append(float(values[0]))
        return [(0.0, 1.0)]

    monkeypatch.setitem(credible_intervals._INTERVAL_TYPES, name, counting)
    return calls


def test_confidence_bounds_compute_each_coefficient_once(monkeypatch, joint_fit):
    """A report draws the same bounds in a plot, a comparison plot and a
    table: the second call reads the first one's work."""
    calls = _counting_interval(monkeypatch)

    first = joint_fit.confidence_bounds(68, interval_type="counting")
    second = joint_fit.confidence_bounds(68, interval_type="counting")

    assert first == second
    assert calls == [0.0, 1.0]


def test_confidence_bounds_compute_only_what_params_left_out(monkeypatch, joint_fit):
    calls = _counting_interval(monkeypatch)

    joint_fit.confidence_bounds(68, interval_type="counting", params=["OtG"])
    joint_fit.confidence_bounds(68, interval_type="counting")

    assert calls == [0.0, 1.0]


def test_confidence_bounds_cache_by_level_value_and_interval_type(
    monkeypatch, joint_fit
):
    """68 and 68.0 are one level; another level or interval type is not a
    cache hit."""
    calls = _counting_interval(monkeypatch)
    other = _counting_interval(monkeypatch, name="other")

    joint_fit.confidence_bounds(68, interval_type="counting", params=["OtG"])
    joint_fit.confidence_bounds(68.0, interval_type="counting", params=["OtG"])
    assert calls == [0.0]

    joint_fit.confidence_bounds(95, interval_type="counting", params=["OtG"])
    joint_fit.confidence_bounds(68, interval_type="other", params=["OtG"])
    assert calls == [0.0, 0.0]
    assert other == [0.0]


def test_confidence_bounds_cannot_be_corrupted_through_their_result(joint_fit):
    joint_fit.confidence_bounds(68)["OtG"].append((-1.0, -2.0))
    assert len(joint_fit.confidence_bounds(68)["OtG"]) == 1


def test_confidence_bounds_still_validate_on_a_cache_hit(joint_fit):
    joint_fit.confidence_bounds(68)
    with pytest.raises(ValueError, match="Unknown interval_type"):
        joint_fit.confidence_bounds(68, interval_type="hpd")


def test_bounded_parameters_are_the_free_coefficients_with_samples():
    fit = _joint_fit("fit", {"OtG": _RAMP})
    fit.fit_results.free_parameters = ["OtG", "OpQM"]
    assert fit.bounded_parameters == ["OtG"]


def test_confidence_bounds_reject_an_unknown_interval_type(joint_fit):
    """The error lists what is available, so a typo is a one-line fix."""
    with pytest.raises(ValueError, match="'hpd'.*\\['eti', 'hdi'\\]"):
        joint_fit.confidence_bounds(68, interval_type="hpd")


def test_confidence_bounds_reject_a_fit_without_samples():
    """A Hessian fit that kept no posterior has nothing to take a percentile
    of, and the error has to name which fit that was."""
    fit = Fit(fit_results=_make_result(free=("OtG",)), fit_name="sample_less")

    with pytest.raises(ValueError, match="sample_less.*no posterior samples"):
        fit.confidence_bounds(68)


def test_confidence_bounds_read_an_individual_fit():
    """The whole point of going through Fit: individual bounds are a fits:
    entry pointing at an individual_fits output, not a mode switch."""
    fit = _individual_fit("individual", {"OtG": _RAMP, "OpQM": [1.0, 2.0, 3.0]})

    assert _single(fit.confidence_bounds(68)["OtG"]) == pytest.approx((160.0, 840.0))


def test_confidence_bounds_of_an_individual_fit_match_the_joint_reading():
    """Same samples, same numbers, whichever container they arrived in."""
    samples = {"OtG": [0.0, 1.0, 2.0, 3.0], "OpQM": [-1.0, 0.0, 1.0]}

    assert _joint_fit("j", samples).confidence_bounds(95) == _individual_fit(
        "i", samples
    ).confidence_bounds(95)


# ---------------------------------------------------------------------------
# Fit.confidence_bounds — the prior's hard bounds reach the interval type
# ---------------------------------------------------------------------------

_POSITIVE = {"dist": "uniform", "low": 0.0, "high": 3.0}
_NEGATIVE = {"dist": "uniform", "low": -3.0, "high": 0}
_UNIFORM = {"dist": "uniform", "low": -1.0, "high": 5.0}
_GAUSSIAN = {"dist": "gaussian", "mean": 0.0, "std": 1.0}


def _bounds_seen(monkeypatch, fit):
    """The ``bounds`` argument each coefficient's interval was called with."""
    seen = {}

    def recording(values, _level, bounds):
        seen[float(values[0])] = bounds
        return [(0.0, 1.0)]

    monkeypatch.setitem(credible_intervals._INTERVAL_TYPES, "recording", recording)
    fit.confidence_bounds(68, interval_type="recording")
    return seen


def _prior_fit(prior_specs, whitening_active=False):
    """A joint fit whose OtG samples start at 1 and OpQM samples at 2."""
    result = _make_result(
        free=("OtG", "OpQM"),
        samples={"OtG": jnp.array([1.0, 2.0]), "OpQM": jnp.array([2.0, 3.0])},
    )
    result.prior_specs = prior_specs
    result.whitening_active = whitening_active
    return Fit(fit_results=result, fit_name="fit")


def test_confidence_bounds_pass_a_prior_edge_at_zero_as_a_bound(monkeypatch):
    """A sign-definite coefficient, either sign, is bounded at 0 only — the
    prior's other edge is not a bound."""
    fit = _prior_fit({"OtG": _POSITIVE, "OpQM": _NEGATIVE})

    assert _bounds_seen(monkeypatch, fit) == {1.0: (0.0, None), 2.0: (None, 0.0)}


def test_confidence_bounds_pass_no_bound_for_a_prior_away_from_zero(monkeypatch):
    """A prior range not ending at 0 only sets the sampled volume."""
    fit = _prior_fit({"OtG": _UNIFORM, "OpQM": _GAUSSIAN})

    assert _bounds_seen(monkeypatch, fit) == {1.0: None, 2.0: None}


def test_confidence_bounds_pass_no_bounds_for_a_whitened_fit(monkeypatch):
    """A whitened fit's prior specs bound the whitened coordinates, not the
    physical samples the interval is taken of."""
    fit = _prior_fit({"OtG": _POSITIVE, "OpQM": _NEGATIVE}, whitening_active=True)

    assert _bounds_seen(monkeypatch, fit) == {1.0: None, 2.0: None}


def test_confidence_bounds_pass_each_individual_fit_its_own_prior(monkeypatch):
    otg = _make_individual_result("OtG", best_val=1.0, samples_vals=[1.0, 2.0])
    otg.prior_specs = {"OtG": _POSITIVE}
    opqm = _make_individual_result("OpQM", best_val=2.0, samples_vals=[2.0, 3.0])
    opqm.prior_specs = {"OpQM": _NEGATIVE}
    fit = Fit(fit_results=FitResultGroup([otg, opqm]), fit_name="individual")

    assert _bounds_seen(monkeypatch, fit) == {1.0: (0.0, None), 2.0: (None, 0.0)}


def test_hdi_bounds_of_a_positivity_bound_coefficient_start_at_zero():
    """End to end through the ``hdi`` entry: a posterior piled up against a
    ``uniform`` prior's lower edge reaches it rather than leaking past it."""
    rng = np.random.default_rng(0)
    fit = _prior_fit(
        {"OtG": {"dist": "uniform", "low": 0.0, "high": 10.0}, "OpQM": _GAUSSIAN}
    )
    fit.fit_results.samples = {
        "OtG": jnp.abs(jnp.array(rng.normal(0.0, 1.0, 5000))),
        "OpQM": jnp.array(rng.normal(0.0, 1.0, 5000)),
    }

    [(low, high)] = fit.confidence_bounds(95, interval_type="hdi")["OtG"]

    assert low == 0.0
    assert high == pytest.approx(1.96, abs=0.1)


# ---------------------------------------------------------------------------
# Fit.in_pca_basis: the posterior rotated into the principal components
# ---------------------------------------------------------------------------


def _pca_over(fisher: np.ndarray, names: list[str]) -> PCA:
    """The PCA node run on a hand-built Fisher matrix."""
    from smefit.pca import pca

    frame = pd.DataFrame(np.asarray(fisher, dtype=float), index=names, columns=names)
    return pca(frame, {"threshold": 1.0e-12, "min_weight": 0.01})


def _gaussian_fit(fisher: np.ndarray, names: list[str], n_samples: int = 20000) -> Fit:
    """A fit whose samples are drawn from the Gaussian of covariance F^-1 / 2.

    That is the posterior of chi2 = c^T H c with H = 2F, so its principal
    components are uncorrelated with variance 1 / (2 lambda_i).
    """
    rng = np.random.default_rng(0)
    cov = 0.5 * np.linalg.inv(np.asarray(fisher, dtype=float))
    draws = rng.multivariate_normal(np.zeros(len(names)), cov, size=n_samples)
    result = FitResult(
        free_parameters=list(names),
        best_fit_point={name: 0.0 for name in names},
        max_loglikelihood=-3.0,
        num_data=8,
        logz=-1.5,
        samples={name: jnp.array(draws[:, i]) for i, name in enumerate(names)},
    )
    return Fit(fit_results=result, fit_name="gaussian", label="$G$")


_FISHER: np.ndarray = np.array([[4.0, 1.5], [1.5, 1.0]])


def test_in_pca_basis_names_the_components() -> None:
    fit = _gaussian_fit(_FISHER, ["OpA", "OpB"])
    rotated = fit.in_pca_basis(_pca_over(_FISHER, ["OpA", "OpB"]))

    assert rotated.fit_results.free_parameters == ["PC1", "PC2"]
    assert set(rotated.fit_results.samples) == {"PC1", "PC2"}
    assert set(rotated.fit_results.best_fit_point) == {"PC1", "PC2"}


def test_in_pca_basis_decorrelates_a_gaussian_posterior() -> None:
    """For a Gaussian whose curvature is the Fisher matrix, the PCs are the
    axes of the ellipse: uncorrelated, with variance 1 / (2 lambda_i)."""
    names = ["OpA", "OpB"]
    decomposition = _pca_over(_FISHER, names)
    rotated = _gaussian_fit(_FISHER, names).in_pca_basis(decomposition)

    corr = rotated.fit_results.correlations
    assert abs(corr.loc["PC1", "PC2"]) < 0.02
    variances = [
        float(jnp.var(rotated.fit_results.samples[pc])) for pc in ["PC1", "PC2"]
    ]
    np.testing.assert_allclose(variances, 0.5 / decomposition.eigenvalues, rtol=0.03)


def test_in_pca_basis_is_a_rotation() -> None:
    """Not centred: each sample keeps its norm, and the samples are V^T c."""
    names = ["OpA", "OpB"]
    decomposition = _pca_over(_FISHER, names)
    fit = _gaussian_fit(_FISHER, names, n_samples=50)
    rotated = fit.in_pca_basis(decomposition)

    c = np.stack([np.asarray(fit.fit_results.samples[n]) for n in names], axis=1)
    p = np.stack(
        [np.asarray(rotated.fit_results.samples[pc]) for pc in ["PC1", "PC2"]], axis=1
    )
    # samples are held as jnp arrays, float32 unless x64 is enabled
    np.testing.assert_allclose(p, c @ decomposition.eigenvectors, rtol=1e-5)
    np.testing.assert_allclose(
        np.linalg.norm(p, axis=1), np.linalg.norm(c, axis=1), rtol=1e-5
    )


def test_in_pca_basis_rotates_the_best_fit_point() -> None:
    names = ["OpA", "OpB"]
    decomposition = _pca_over(_FISHER, names)
    fit = _gaussian_fit(_FISHER, names, n_samples=10)
    fit.fit_results.best_fit_point = {"OpA": 1.0, "OpB": -2.0, "OpExpr": 5.0}

    best = fit.in_pca_basis(decomposition).fit_results.best_fit_point

    expected = np.array([1.0, -2.0]) @ decomposition.eigenvectors
    assert [best["PC1"], best["PC2"]] == pytest.approx(list(expected))


def test_in_pca_basis_matches_coefficients_by_name_not_position() -> None:
    """A PCA listing the coefficients in another order rotates the same way."""
    fit = _gaussian_fit(_FISHER, ["OpA", "OpB"], n_samples=50)
    swapped = _FISHER[::-1, ::-1]

    straight = fit.in_pca_basis(_pca_over(_FISHER, ["OpA", "OpB"]))
    reordered = fit.in_pca_basis(_pca_over(swapped, ["OpB", "OpA"]))

    for pc in ["PC1", "PC2"]:
        np.testing.assert_allclose(
            reordered.fit_results.samples[pc], straight.fit_results.samples[pc]
        )


def test_in_pca_basis_drops_constrained_samples_and_priors() -> None:
    names = ["OpA", "OpB"]
    fit = _gaussian_fit(_FISHER, names, n_samples=10)
    fit.fit_results.samples["OpExpr"] = fit.fit_results.samples["OpA"] ** 2
    fit.fit_results.prior_specs = {
        n: {"dist": "uniform", "low": 0.0, "high": 1.0} for n in names
    }

    rotated = fit.in_pca_basis(_pca_over(_FISHER, names)).fit_results

    assert set(rotated.samples) == {"PC1", "PC2"}
    assert rotated.prior_specs is None
    assert rotated.whitening_transformation is None


def test_in_pca_basis_keeps_the_fit_metadata_and_leaves_the_original() -> None:
    names = ["OpA", "OpB"]
    fit = _gaussian_fit(_FISHER, names, n_samples=10)
    fit.fit_runcard = {"use_quad": True}

    rotated = fit.in_pca_basis(_pca_over(_FISHER, names))

    assert rotated is not fit
    assert (rotated.fit_name, rotated.plot_label, rotated.use_quad) == (
        "gaussian",
        "$G$",
        True,
    )
    assert rotated.fit_results.max_loglikelihood == -3.0
    assert rotated.fit_results.num_data == 8
    assert rotated.fit_results.logz == -1.5
    assert fit.fit_results.free_parameters == names


def test_in_pca_basis_feeds_confidence_bounds() -> None:
    """The point of the rotation: posterior routines read PCs unchanged."""
    names = ["OpA", "OpB"]
    decomposition = _pca_over(_FISHER, names)
    rotated = _gaussian_fit(_FISHER, names).in_pca_basis(decomposition)

    bounds = rotated.confidence_bounds(95)

    assert list(bounds) == ["PC1", "PC2"]
    for i, pc in enumerate(["PC1", "PC2"]):
        [(low, high)] = bounds[pc]
        sigma = np.sqrt(0.5 / decomposition.eigenvalues[i])
        assert (high - low) / 2 == pytest.approx(1.96 * sigma, rel=0.05)


def test_in_pca_basis_refuses_a_pca_over_other_coefficients() -> None:
    fit = _gaussian_fit(_FISHER, ["OpA", "OpB"], n_samples=10)

    with pytest.raises(ValueError, match="same coefficients"):
        fit.in_pca_basis(_pca_over(_FISHER, ["OpA", "OpC"]))


def test_in_pca_basis_refuses_a_fit_without_samples() -> None:
    fit = Fit(fit_results=_make_result(free=("OpA", "OpB")), fit_name="empty")

    with pytest.raises(ValueError, match="no posterior samples"):
        fit.in_pca_basis(_pca_over(_FISHER, ["OpA", "OpB"]))


def test_in_pca_basis_refuses_individual_fits() -> None:
    group = FitResultGroup(
        [
            _make_individual_result("OpA", best_val=0.0, samples_vals=[0.0, 1.0]),
            _make_individual_result("OpB", best_val=0.0, samples_vals=[0.0, 1.0]),
        ]
    )
    fit = Fit(fit_results=group, fit_name="individual")

    with pytest.raises(ValueError, match="one coefficient at a time"):
        fit.in_pca_basis(_pca_over(_FISHER, ["OpA", "OpB"]))
