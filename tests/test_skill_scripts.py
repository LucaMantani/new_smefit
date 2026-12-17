"""Tests for the standalone scripts bundled with the agent skills.

`validate_runcard.py` and `smefit_db.py` are stdlib-only scripts that the agent
is instructed to trust, so they need the same coverage as the package itself.
They are run as subprocesses (never imported), which is exactly how a skill
invokes them.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS = REPO_ROOT / ".agents" / "skills"
VALIDATOR = SKILLS / "smefit-runcard" / "scripts" / "validate_runcard.py"
KEYS_JSON = SKILLS / "smefit-runcard" / "references" / "runcard-keys.json"
SMEFIT_DB = SKILLS / "smefit-datasets" / "scripts" / "smefit_db.py"
FIXTURES = Path(__file__).parent / "fixtures"
TEMPLATES = sorted((REPO_ROOT / "template_runcards").glob("*.yaml"))


def run_script(script, *args, cwd=None):
    """Run a skill script the way a skill would; return (returncode, output)."""
    proc = subprocess.run(
        [sys.executable, str(script), *[str(a) for a in args]],
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd else None,
        timeout=120,
    )
    return proc.returncode, proc.stdout + proc.stderr


def write_runcard(tmp_path, **overrides):
    """A minimal runcard against tests/fixtures, with per-test overrides.

    Keys set to None are removed, so tests can drop a required key.
    """
    runcard = {
        "data_path": str(FIXTURES / "commondata"),
        "theory_path": str(FIXTURES / "theory"),
        "use_quad": False,
        "datasets": [{"name": "TESTDATA", "order": "NLO"}],
        "coefficients": {
            "OpA": {"free": True, "prior": {"dist": "uniform", "low": -1, "high": 1}}
        },
        "actions_": ["run_analytic_fit"],
    }
    runcard.update(overrides)
    runcard = {k: v for k, v in runcard.items() if v is not None}
    path = tmp_path / "runcard.yaml"
    path.write_text(yaml.safe_dump(runcard))
    return path


def validate(tmp_path, **overrides):
    return run_script(VALIDATOR, write_runcard(tmp_path, **overrides))


# ---------------------------------------------------------------------------
# validate_runcard.py — happy path
# ---------------------------------------------------------------------------


def test_minimal_runcard_is_valid(tmp_path):
    code, out = validate(tmp_path)
    assert code == 0, out
    assert "OK (0 warning(s))" in out


def test_absolute_paths_do_not_warn_about_missing_paths_config(tmp_path):
    """Regression guard: the .config/smefit_paths.yaml hint is only for runcards whose
    paths actually need it — on a machine without one (e.g. CI) a runcard using
    absolute paths must still be warning-free."""
    code, out = validate(tmp_path)
    assert code == 0, out
    assert "paths.yaml" not in out


def test_baseline_value_is_a_known_coefficient_key(tmp_path):
    """Regression guard: baseline_value comes from the Coefficient dataclass and
    must not be reported as an unknown sub-key."""
    code, out = validate(
        tmp_path,
        coefficients={
            "OpA": {
                "free": True,
                "prior": {"dist": "uniform", "low": -1, "high": 1},
                "baseline_value": 0.5,
            }
        },
    )
    assert code == 0, out
    assert "unknown sub-key" not in out


def test_fixed_and_expression_coefficients_are_valid(tmp_path):
    code, out = validate(
        tmp_path,
        coefficients={
            "OpA": {"free": True, "prior": {"dist": "uniform", "low": -1, "high": 1}},
            "OpB": {"free": False, "value": 0.1},
            "aux": {"free": False, "vars": ["OpA"], "expr": "2*OpA"},
        },
        actions_=["run_ultranest_fit"],
    )
    assert code == 0, out


# ---------------------------------------------------------------------------
# validate_runcard.py — coefficient invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec, expected",
    [
        ({"free": True, "value": 1.0}, "free=True forbids 'value'"),
        (
            {"free": True, "prior": {"dist": "cauchy", "scale": 1.0}},
            "unknown prior dist",
        ),
        (
            {"free": True, "prior": {"dist": "uniform", "low": -1}},
            "needs exactly",
        ),
        (
            {"free": False, "value": 1.0, "prior": {"dist": "uniform"}},
            "forbids 'prior'",
        ),
        ({"free": False}, "exactly one of 'value' or 'expr'"),
        ({"free": False, "expr": "2*OpA"}, "requires non-empty 'vars'"),
        (
            {"free": False, "vars": ["OpA", "OpA"], "expr": "OpA"},
            "'vars' contains duplicates",
        ),
    ],
)
def test_coefficient_invariants_are_rejected(tmp_path, spec, expected):
    code, out = validate(tmp_path, coefficients={"OpA": spec})
    assert code == 1, out
    assert expected in out


def test_free_coefficient_without_prior_is_valid_for_non_sampler_actions(tmp_path):
    """run_analytic_fit (and run_hessian_fit, gradient-descent fits) never
    resolve reportengine's `prior` node, so a free coefficient without one is
    legitimate — regression guard against over-requiring priors."""
    code, out = validate(tmp_path, coefficients={"OpA": {"free": True}})
    assert code == 0, out


def test_free_coefficient_needs_prior_for_sampler_action(tmp_path):
    code, out = validate(
        tmp_path,
        coefficients={"OpA": {"free": True}},
        actions_=["run_ultranest_fit"],
    )
    assert code == 1, out
    assert "needs a prior" in out


def _previous_fit_dir(tmp_path):
    """The minimal layout parse_bayesian_update insists on."""
    fit_dir = tmp_path / "previous_fit"
    (fit_dir / "input").mkdir(parents=True)
    (fit_dir / "fit_results.json").write_text("{}")
    (fit_dir / "input" / "runcard.yaml").write_text("")
    return fit_dir


@pytest.mark.parametrize(
    "extra_key, extra_value, action",
    [
        ("whitening", {"sigma_prior": 5.0}, "run_ultranest_fit"),
        # replaced by a real fit dir below; bayesian_update needs blackjax,
        # see test_bayesian_update_with_ultranest_errors
        ("bayesian_update", None, "run_blackjax_fit"),
    ],
)
def test_free_coefficient_without_prior_is_valid_for_sampler_with_synthesized_prior(
    tmp_path, extra_key, extra_value, action
):
    """whitening/bayesian_update make reportengine build the `prior`
    node itself, without needing a per-coefficient spec."""
    if extra_key == "bayesian_update":
        fit_dir = _previous_fit_dir(tmp_path)
        extra_value = {"name": fit_dir.name, "path": str(fit_dir.parent)}
    code, out = validate(
        tmp_path,
        coefficients={"OpA": {"free": True}},
        actions_=[action],
        **{extra_key: extra_value},
    )
    assert code == 0, out


@pytest.mark.parametrize("algorithm", ["nested_sampling", "nuts"])
def test_bayesian_update_is_valid_for_either_blackjax_algorithm(tmp_path, algorithm):
    """Both BlackJAX samplers reparametrise the exact-posterior prior, so
    neither combination is an error."""
    fit_dir = _previous_fit_dir(tmp_path)
    code, out = validate(
        tmp_path,
        actions_=["run_blackjax_fit"],
        blackjax_settings={"algorithm": algorithm},
        bayesian_update={"name": fit_dir.name, "path": str(fit_dir.parent)},
    )
    assert code == 0, out


@pytest.mark.parametrize(
    "action", ["run_ultranest_fit", "run_individual_ultranest_fits"]
)
def test_bayesian_update_with_ultranest_errors(tmp_path, action):
    """UltraNest drives the prior through an inverse CDF, which a posterior
    known only through samples cannot supply."""
    fit_dir = _previous_fit_dir(tmp_path)
    code, out = validate(
        tmp_path,
        actions_=[action],
        bayesian_update={"name": fit_dir.name, "path": str(fit_dir.parent)},
    )
    assert code == 1, out
    assert "incompatible with 'bayesian_update'" in out


def test_missing_bayesian_update_errors(tmp_path):
    code, out = validate(
        tmp_path,
        bayesian_update={"name": "no_such_fit", "path": str(tmp_path)},
    )
    assert code == 1, out
    assert "bayesian_update" in out


def test_bayesian_update_without_name_errors(tmp_path):
    code, out = validate(tmp_path, bayesian_update={"path": str(tmp_path)})
    assert code == 1, out
    assert "needs a 'name'" in out


def test_bayesian_update_without_fit_results_errors(tmp_path):
    fit_dir = tmp_path / "previous_fit"
    fit_dir.mkdir()
    code, out = validate(
        tmp_path,
        bayesian_update={"name": fit_dir.name, "path": str(tmp_path)},
    )
    assert code == 1, out
    assert "fit_results.json not found" in out


def test_unknown_coefficient_subkey_warns(tmp_path):
    code, out = validate(
        tmp_path,
        coefficients={
            "OpA": {
                "free": True,
                "prior": {"dist": "uniform", "low": -1, "high": 1},
                "baselinevalue": 0.5,  # typo of baseline_value
            }
        },
    )
    assert code == 0, out
    assert "unknown sub-key 'baselinevalue'" in out


def test_vars_referencing_undefined_coefficient_is_an_error(tmp_path):
    code, out = validate(
        tmp_path,
        coefficients={
            "OpA": {"free": True, "prior": {"dist": "uniform", "low": -1, "high": 1}},
            "OpB": {"free": False, "vars": ["nope"], "expr": "nope**2"},
        },
        actions_=["run_ultranest_fit"],
    )
    assert code == 1, out
    assert "references 'nope'" in out


def test_operator_absent_from_theory_warns(tmp_path):
    code, out = validate(
        tmp_path,
        coefficients={
            "OpNotThere": {
                "free": True,
                "prior": {"dist": "uniform", "low": -1, "high": 1},
            }
        },
    )
    assert code == 0, out
    assert "no selected dataset's theory file contains this operator" in out


def test_operator_cross_check_skipped_with_rge(tmp_path):
    """RGE mixes a high-scale basis into the theory operators, so a coefficient
    absent from every theory file is legitimate there."""
    code, out = validate(
        tmp_path,
        coefficients={
            "OpNotThere": {
                "free": True,
                "prior": {"dist": "uniform", "low": -1, "high": 1},
            }
        },
        rge={"init_scale": 1000.0, "obs_scale": "dynamic"},
        actions_=["run_ultranest_fit"],
    )
    assert code == 0, out
    assert "no selected dataset's theory file" not in out


# ---------------------------------------------------------------------------
# validate_runcard.py — rge.rg_matrix (mirrors smefit.rge.RGEMatrix.locate)
# ---------------------------------------------------------------------------


def _validate_rg_matrix(tmp_path, rg_matrix):
    """Validate with `rge.rg_matrix` set, from a work dir whose
    .config/smefit_paths.yaml points smefit_results at tmp_path/results."""
    results = tmp_path / "results"
    (tmp_path / ".config").mkdir(exist_ok=True)
    (tmp_path / ".config" / "smefit_paths.yaml").write_text(
        yaml.safe_dump({"smefit_results": str(results)})
    )
    runcard = write_runcard(
        tmp_path,
        rge={"init_scale": 1000.0, "rg_matrix": rg_matrix},
        actions_=["run_ultranest_fit"],
    )
    return run_script(VALIDATOR, runcard, cwd=tmp_path)


def _fit_with_rge_matrix(tmp_path, name="my_fit"):
    fit_dir = tmp_path / "results" / "fits" / name
    fit_dir.mkdir(parents=True)
    (fit_dir / "rge_matrix.pkl").write_bytes(b"")
    return fit_dir


@pytest.mark.parametrize(
    "form",
    ["fit_name", "results_dir", "results_file", "absolute_dir", "absolute_file"],
)
def test_rg_matrix_accepts_every_form(tmp_path, form):
    fit_dir = _fit_with_rge_matrix(tmp_path)
    rg_matrix = {
        "fit_name": "my_fit",
        "results_dir": "smefit_results/fits/my_fit",
        "results_file": "smefit_results/fits/my_fit/rge_matrix.pkl",
        "absolute_dir": str(fit_dir),
        "absolute_file": str(fit_dir / "rge_matrix.pkl"),
    }[form]
    code, out = _validate_rg_matrix(tmp_path, rg_matrix)
    assert code == 0, out
    assert "rge.rg_matrix" not in out


def test_rg_matrix_missing_fit_name_warns_about_download(tmp_path):
    code, out = _validate_rg_matrix(tmp_path, "no_such_fit")
    assert code == 0, out
    assert "rge.rg_matrix" in out and "download" in out


def test_rg_matrix_fit_without_pickle_errors(tmp_path):
    (tmp_path / "results" / "fits" / "my_fit").mkdir(parents=True)
    code, out = _validate_rg_matrix(tmp_path, "my_fit")
    assert code == 1, out
    assert "rge_matrix.pkl not found" in out


def test_rg_matrix_missing_local_directory_errors(tmp_path):
    code, out = _validate_rg_matrix(tmp_path, str(tmp_path / "nowhere"))
    assert code == 1, out
    assert "directory not found" in out


# ---------------------------------------------------------------------------
# validate_runcard.py — actions, datasets, structure
# ---------------------------------------------------------------------------


def test_analytic_fit_rejects_quadratic_model(tmp_path):
    code, out = validate(tmp_path, use_quad=True)
    assert code == 1, out
    assert "requires a linear model" in out


def test_analytic_fit_rejects_nonlinear_expression(tmp_path):
    code, out = validate(
        tmp_path,
        coefficients={
            "OpA": {"free": True, "prior": {"dist": "uniform", "low": -1, "high": 1}},
            "OpB": {"free": False, "vars": ["OpA"], "expr": "OpA**2"},
        },
    )
    assert code == 1, out
    assert "nonlinear" in out


def test_analytic_fit_accepts_linear_expression(tmp_path):
    code, out = validate(
        tmp_path,
        coefficients={
            "OpA": {"free": True, "prior": {"dist": "uniform", "low": -1, "high": 1}},
            "OpB": {"free": False, "vars": ["OpA"], "expr": "100*OpA"},
        },
    )
    assert code == 0, out


def test_report_action_needs_a_template(tmp_path):
    code, out = validate(tmp_path, actions_=["report"])
    assert code == 1, out
    assert "requires a 'template_text'" in out


def test_unknown_order_is_rejected(tmp_path):
    code, out = validate(tmp_path, datasets=[{"name": "TESTDATA", "order": "N3LO"}])
    assert code == 1, out
    assert "not in theory file" in out


def test_unknown_dataset_is_rejected(tmp_path):
    code, out = validate(tmp_path, datasets=[{"name": "NOPE", "order": "NLO"}])
    assert code == 1, out
    assert "no commondata file" in out


def test_unknown_theory_cov_is_rejected(tmp_path):
    code, out = validate(
        tmp_path,
        datasets=[{"name": "TESTDATA", "order": "NLO", "theory_cov": "aggressive"}],
    )
    assert code == 1, out
    assert "theory_cov 'aggressive' not in theory file" in out


def test_unc_scale_is_a_known_dataset_key(tmp_path):
    code, out = validate(
        tmp_path,
        datasets=[
            {
                "name": "TESTDATA",
                "order": "NLO",
                "unc_scale": {"stat": 0.5, "syst": 2, "th": 0},
            }
        ],
    )
    assert code == 0, out
    assert "OK (0 warning(s))" in out


@pytest.mark.parametrize(
    "block, message",
    [
        ({"stat": -1}, "unc_scale.stat must be a non-negative number"),
        ({"stats": 2}, "unknown unc_scale key 'stats'"),
        (2.0, "unc_scale must be a mapping"),
    ],
)
def test_invalid_unc_scale_is_rejected(tmp_path, block, message):
    code, out = validate(
        tmp_path,
        datasets=[{"name": "TESTDATA", "order": "NLO", "unc_scale": block}],
    )
    assert code == 1, out
    assert message in out


def test_max_scale_is_a_known_key_in_both_forms(tmp_path):
    """The global key and the dataset-entry key, with the fixture's points
    (all at 100 GeV) kept by the cut."""
    code, out = validate(
        tmp_path,
        max_scale=500.0,
        datasets=[{"name": "TESTDATA", "order": "NLO", "max_scale": 200}],
    )
    assert code == 0, out
    assert "OK (0 warning(s))" in out


def test_max_scale_removing_every_point_is_rejected(tmp_path):
    code, out = validate(tmp_path, max_scale=50.0)
    assert code == 1, out
    assert "removes every data point" in out


def test_null_max_scale_exempts_a_dataset(tmp_path):
    code, out = validate(
        tmp_path,
        max_scale=50.0,
        datasets=[{"name": "TESTDATA", "order": "NLO", "max_scale": None}],
    )
    assert code == 0, out


def test_non_positive_max_scale_is_rejected(tmp_path):
    code, out = validate(
        tmp_path, datasets=[{"name": "TESTDATA", "order": "NLO", "max_scale": -1}]
    )
    assert code == 1, out
    assert "positive number" in out


def test_max_scale_with_write_pseudodata_is_rejected(tmp_path):
    code, out = validate(
        tmp_path,
        max_scale=500.0,
        pseudodata_settings={},
        actions_=["write_pseudodata"],
    )
    assert code == 1, out
    assert "generates the pseudodata uncut" in out


def _external_module(tmp_path, takes_max_scale):
    module = tmp_path / "ext.py"
    extra = ", max_scale=None" if takes_max_scale else ""
    module.write_text(
        f"class Ext:\n    def __init__(self, coefficients, rge_dict{extra}):\n"
        "        self.num_data = 1\n"
    )
    return str(module)


def test_max_scale_on_an_external_chi2_taking_it_is_valid(tmp_path):
    code, out = validate(
        tmp_path,
        max_scale=500.0,
        external_chi2={"Ext": {"path": _external_module(tmp_path, True)}},
    )
    assert code == 0, out


def test_max_scale_on_an_external_chi2_not_taking_it_is_rejected(tmp_path):
    code, out = validate(
        tmp_path,
        max_scale=500.0,
        external_chi2={"Ext": {"path": _external_module(tmp_path, False)}},
    )
    assert code == 1, out
    assert "takes no max_scale argument" in out


def test_null_max_scale_exempts_an_external_chi2(tmp_path):
    path = _external_module(tmp_path, False)
    code, out = validate(
        tmp_path,
        max_scale=500.0,
        external_chi2={"Ext": {"path": path, "max_scale": None}},
    )
    assert code == 0, out


def test_non_positive_external_max_scale_is_rejected(tmp_path):
    path = _external_module(tmp_path, True)
    code, out = validate(
        tmp_path, external_chi2={"Ext": {"path": path, "max_scale": 0}}
    )
    assert code == 1, out
    assert "positive number" in out


def test_runcard_without_any_data_is_rejected(tmp_path):
    code, out = validate(tmp_path, datasets=None, data_path=None, theory_path=None)
    assert code == 1, out
    assert "no data to fit" in out


_FITS_ONLY = dict(
    datasets=None,
    data_path=None,
    theory_path=None,
    use_quad=None,
    coefficients=None,
)


@pytest.mark.parametrize(
    "action",
    [
        "fits::fitcontext global_information_table",
        "fits::fitcontext plot_fisher_diagonals_heatmap(cmap='Reds')",
        "fits::fitcontext pca_spectrum",
    ],
)
def test_actions_under_fitcontext_need_no_setup_of_their_own(tmp_path, action):
    """fitcontext takes the datasets and coefficients from each fit."""
    code, out = validate(
        tmp_path,
        **_FITS_ONLY,
        fits=[{"name": "my_fit", "path": "."}],
        pca_settings={},
        actions_=[action],
    )
    assert code == 0, out


def test_fitcontext_also_takes_a_single_fit(tmp_path):
    code, out = validate(
        tmp_path,
        **_FITS_ONLY,
        fit={"name": "my_fit", "path": "."},
        actions_=["fitcontext global_information_table"],
    )
    assert code == 0, out


def test_single_fit_subkeys_are_checked_like_a_fits_entry(tmp_path):
    """`fit:` is parsed by `parse_fit`, so it shares a `fits` entry's sub-keys."""
    code, out = validate(
        tmp_path,
        **_FITS_ONLY,
        fit={"name": "my_fit", "path": ".", "lable": "typo"},
        actions_=["fitcontext global_information_table"],
    )
    assert code == 0, out
    assert "fit: unknown sub-key 'lable'" in out


def test_single_fit_is_a_parsed_key_not_a_raw_one():
    keys = json.loads(KEYS_JSON.read_text())
    assert "fit" not in keys["raw_keys"]
    assert "fit" in keys["top_level_keys"]
    assert keys["settings_blocks"]["fit"] == keys["settings_blocks"]["fits"]


@pytest.mark.parametrize(
    "action",
    [
        "fits global_information_table",
        "fits pca_spectrum",
    ],
)
def test_a_setup_action_outside_fitcontext_still_needs_setup(tmp_path, action):
    """Without fitcontext the Fisher actions read the runcard's own datasets."""
    code, out = validate(
        tmp_path,
        **_FITS_ONLY,
        fits=[{"name": "my_fit", "path": "."}],
        pca_settings={},
        actions_=[action],
    )
    assert code != 0
    assert "no data to fit" in out


def test_runcard_that_only_reads_fits_needs_no_data_or_coefficients(tmp_path):
    """A post-fit runcard ('fits:' and nothing to fit) reports on fits already
    on disk: the data and coefficients are whatever each of those was run with.
    """
    code, out = validate(
        tmp_path,
        datasets=None,
        data_path=None,
        theory_path=None,
        use_quad=None,
        coefficients=None,
        fits=[{"name": "my_fit", "path": "."}],
        actions_=["fits plot_posterior_correlations"],
    )
    assert code == 0, out


def test_runcard_that_only_describes_its_datasets_needs_no_theory_or_coefficients(
    tmp_path,
):
    """The dataset table reads the commondata files and nothing else, so the
    recipe's runcard (datasets + data_path) is complete."""
    code, out = validate(
        tmp_path,
        theory_path=None,
        use_quad=None,
        coefficients=None,
        fetch_bibtex=False,
        compile_pdf=True,
        actions_=["write_dataset_table"],
    )
    assert code == 0, out


def test_report_next_to_the_dataset_table_needs_no_theory_or_coefficients(
    tmp_path,
):
    """A report beside commondata-only actions reports on them, so it does not
    turn the runcard into one that needs a fit setup."""
    code, out = validate(
        tmp_path,
        theory_path=None,
        use_quad=None,
        coefficients=None,
        template_text="{@dataset_table@}",
        actions_=["write_dataset_table", "report"],
    )
    assert code == 0, out
    assert "'report' alone" not in out


def test_report_alone_still_needs_the_fit_setup(tmp_path):
    """On its own, 'report' says nothing about what its template runs: the
    validator does not read the template, so it keeps the fit requirements,
    and reminds that the report does not write the dataset table."""
    code, out = validate(
        tmp_path,
        theory_path=None,
        coefficients=None,
        template_text="{@dataset_table@}",
        actions_=["report"],
    )
    assert code == 1, out
    assert "'theory_path' is required" in out
    assert "non-empty 'coefficients' mapping" in out
    assert "'report' alone does not write the dataset table" in out
    assert "add 'write_dataset_table'" in out


def test_report_in_a_fit_runcard_gets_no_dataset_table_hint(tmp_path):
    code, out = validate(
        tmp_path, template_text="{@dataset_table@}", actions_=["report"]
    )
    assert code == 0, out
    assert "'report' alone" not in out


def test_dataset_table_next_to_a_fit_still_needs_the_fit_setup(tmp_path):
    code, out = validate(
        tmp_path,
        theory_path=None,
        coefficients=None,
        actions_=["write_dataset_table", "run_analytic_fit"],
    )
    assert code == 1, out
    assert "'theory_path' is required" in out
    assert "non-empty 'coefficients' mapping" in out


def test_runcard_listing_fits_and_fitting_too_still_needs_data(tmp_path):
    """Listing 'fits:' is not a licence to skip the requirements: a runcard
    that also declares coefficients is setting up a fit of its own."""
    code, out = validate(
        tmp_path,
        datasets=None,
        data_path=None,
        theory_path=None,
        fits=[{"name": "my_fit", "path": "."}],
    )
    assert code == 1, out
    assert "no data to fit" in out


def test_runcard_listing_fits_and_running_a_fit_still_needs_data(tmp_path):
    """The exemption is about what the runcard *does*, not what it declares:
    'fits:' next to a fit action means it fits something of its own, and the
    fits it loads say nothing about the data and coefficients that needs."""
    code, out = validate(
        tmp_path,
        datasets=None,
        data_path=None,
        theory_path=None,
        use_quad=None,
        coefficients=None,
        fits=[{"name": "my_fit", "path": "."}],
        actions_=["run_ultranest_fit"],
    )
    assert code == 1, out
    assert "no data to fit" in out
    assert "non-empty 'coefficients' mapping" in out


def test_action_checks_see_through_arguments_and_namespaces(tmp_path):
    """An entry carries a namespace prefix and arguments around the action's
    name — `fits plot_posterior_correlations(cmap="PuOr")` — so a check that
    compares whole strings silently never fires."""
    code, out = validate(
        tmp_path,
        datasets=None,
        data_path=None,
        theory_path=None,
        use_quad=None,
        coefficients=None,
        fits=[{"name": "my_fit", "path": "."}],
        actions_=["report(main=True)"],
    )
    assert code == 1, out
    assert "requires a 'template_text'" in out


def test_more_than_one_fit_action_is_rejected(tmp_path):
    """Each fit action writes fit_results.json, so smefit rejects a second."""
    code, out = validate(
        tmp_path, actions_=["run_analytic_fit", "run_individual_analytic_fits"]
    )
    assert code == 1, out
    assert "runs 2 fits" in out


def test_missing_actions_is_rejected(tmp_path):
    code, out = validate(tmp_path, actions_=None)
    assert code == 1, out
    assert "non-empty 'actions_' list" in out


def test_unknown_settings_subkey_warns_but_passes(tmp_path):
    code, out = validate(
        tmp_path,
        actions_=["run_ultranest_fit"],
        ultranest_settings={"nonsense_key": 1},
    )
    assert code == 0, out
    assert "unknown sub-key 'nonsense_key'" in out


def test_strict_mode_promotes_warnings_to_errors(tmp_path):
    runcard = write_runcard(tmp_path, unknown_top_level_key=1)
    assert run_script(VALIDATOR, runcard)[0] == 0
    code, out = run_script(VALIDATOR, runcard, "--strict")
    assert code == 1, out


def test_invalid_yaml_exits_two(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("coefficients: {unclosed\n")
    code, out = run_script(VALIDATOR, path)
    assert code == 2, out


def test_missing_file_exits_two(tmp_path):
    code, out = run_script(VALIDATOR, tmp_path / "absent.yaml")
    assert code == 2, out


# ---------------------------------------------------------------------------
# validate_runcard.py — the shipped templates must stay valid
# ---------------------------------------------------------------------------


def database_configured():
    """True when a smefit_database clone is reachable (skip marker for templates)."""
    from smefit.paths import resolve_path

    try:
        return Path(resolve_path("smefit_database/commondata")).is_dir()
    except Exception:
        return False


# CI clones the database (.github/workflows/tests.yml), so there a missing
# clone must fail these tests rather than skip them silently.
requires_database = pytest.mark.skipif(
    not database_configured() and not os.environ.get("CI"),
    reason="no smefit_database clone configured in .config/smefit_paths.yaml",
)


@requires_database
@pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: p.name)
def test_template_runcards_validate(template):
    """Templates must be clean, warnings included.

    Warnings are the drift signal: a key added to the code and used in a
    template, but not yet reflected in the generated runcard-keys.json (or in
    the curated `dataset_entry_keys`), shows up here as "unknown key".
    """
    code, out = run_script(VALIDATOR, template)
    assert code == 0, out
    assert "OK (0 warning(s))" in out, out


def test_templates_are_discovered():
    """Guard against the parametrisation above silently collecting nothing."""
    assert TEMPLATES


def test_paths_helper_is_mirrored_between_scripts():
    """find_paths_config() is duplicated on purpose (self-contained skill dirs);
    this keeps the two copies from drifting apart."""

    def extract(path):
        lines = path.read_text().splitlines()
        start = next(i for i, ln in enumerate(lines) if "def find_paths_config" in ln)
        body = []
        for line in lines[start + 1 :]:
            if line.strip() and not line.startswith((" ", "\t")):
                break  # first top-level statement after the function
            body.append(line)
        # Drop the docstring: it names the *other* file, so it differs by design.
        quotes = [i for i, ln in enumerate(body) if ln.strip().startswith('"""')]
        if len(quotes) >= 2:
            body = body[quotes[1] + 1 :]
        return "\n".join(body).strip()

    assert extract(VALIDATOR) == extract(SMEFIT_DB)


# ---------------------------------------------------------------------------
# smefit_db.py
# ---------------------------------------------------------------------------


def test_smefit_db_requires_a_subcommand():
    code, _ = run_script(SMEFIT_DB)
    assert code == 2


def test_smefit_db_clone_only_prints(tmp_path):
    code, out = run_script(SMEFIT_DB, "clone", tmp_path / "dest", cwd=tmp_path)
    assert code == 0, out
    assert "git clone" in out
    assert not (tmp_path / "dest").exists(), "clone must never execute"


def test_smefit_db_locate_is_json_parseable_or_reports_absence(tmp_path):
    code, out = run_script(SMEFIT_DB, "--json", "--offline", "locate", cwd=tmp_path)
    assert code in (0, 3), out
    if code == 0:
        payload = json.loads(out)
        assert Path(payload["resolved_data_path"]).is_dir()
        assert Path(payload["resolved_theory_path"]).is_dir()


@requires_database
@pytest.mark.parametrize(
    "args", [("search", "zzzznomatch"), ("info", "NOPE"), ("operators", "zzzznomatch")]
)
def test_smefit_db_reports_no_match_with_exit_one(args):
    code, _ = run_script(SMEFIT_DB, "--offline", *args)
    assert code == 1
