"""Unit tests for smefit/app.py."""

import importlib
import inspect
import pathlib
from unittest.mock import patch

import pytest
from reportengine.app import App
from reportengine.configparser import ExplicitNode

from smefit.app import smefit_providers, smefitApp
from smefit.config import smefitConfig


@pytest.fixture
def app():
    return smefitApp()


def test_float32_short_flag(app):
    args = app.argparser.parse_args(["-f32", "run.yaml"])
    assert args.float32 is True


def test_float32_long_flag(app):
    args = app.argparser.parse_args(["--float32", "run.yaml"])
    assert args.float32 is True


def test_float32_absent_defaults_false(app):
    args = app.argparser.parse_args(["run.yaml"])
    assert args.float32 is False


def test_output_short_flag(app):
    args = app.argparser.parse_args(["-o", "some/dir", "run.yaml"])
    assert args.output == "some/dir"


def test_output_long_flag(app):
    args = app.argparser.parse_args(["--output", "some/dir", "run.yaml"])
    assert args.output == "some/dir"


def test_output_absent_defaults_none(app):
    args = app.argparser.parse_args(["run.yaml"])
    assert args.output is None


def test_get_commandline_arguments_derives_output_from_stem(app):
    """When output is None, get_commandline_arguments should derive it from config_yml stem."""
    fake_args = {"config_yml": "path/to/my_run.yaml", "output": None}
    with patch.object(App, "get_commandline_arguments", return_value=fake_args):
        result = app.get_commandline_arguments()
    assert result["output"] == "my_run"


def test_get_commandline_arguments_keeps_explicit_output(app):
    """When output is already set, get_commandline_arguments should not override it."""
    fake_args = {"config_yml": "path/to/my_run.yaml", "output": "custom_dir"}
    with patch.object(App, "get_commandline_arguments", return_value=fake_args):
        result = app.get_commandline_arguments()
    assert result["output"] == "custom_dir"


def test_get_commandline_arguments_stem_no_parent(app):
    """Stem extraction works when config_yml has no parent directory."""
    fake_args = {"config_yml": "run.yaml", "output": None}
    with patch.object(App, "get_commandline_arguments", return_value=fake_args):
        result = app.get_commandline_arguments()
    assert result["output"] == "run"


# ---------------------------------------------------------------------------
# Annotations under reportengine's runtime type checks
# ---------------------------------------------------------------------------
# reportengine runs isinstance(value, annotation) on the input of every parse_
# (configparser._parse_func) and, while building the graph, on every provider
# parameter whose value the config has already produced
# (resourcebuilder.check_types). Calling these functions directly in a unit
# test bypasses both, so an annotation isinstance rejects only shows up when a
# runcard is run. These tests scan the annotations statically.


def _provider_functions():
    """Public functions of the smefit provider modules: the possible graph nodes."""
    for module_name in smefit_providers:
        if not module_name.startswith("smefit."):
            continue
        module = importlib.import_module(module_name)
        for name, func in vars(module).items():
            if (
                not name.startswith("_")
                and inspect.isfunction(func)
                and func.__module__ == module_name
            ):
                yield f"{module_name}.{name}", func


def _isinstance_rejects(annotation):
    try:
        isinstance(None, annotation)
    except TypeError:
        return True
    return False


def _explicit_node_resources():
    """Resource names produced as an ExplicitNode by smefitConfig.

    Includes both ``@explicit_node`` producers (e.g. ``whitening_transformation``)
    and namespace entries constructed with ``ExplicitNode(...)`` (``fit`` and
    ``aggregate_fisher_information_matrices`` under ``pcabasis``).
    """
    resources = {
        name.removeprefix("produce_")
        for name, method in inspect.getmembers(smefitConfig, inspect.isfunction)
        if name.startswith("produce_")
        and method.__code__.co_qualname.startswith("explicit_node.")
    }
    resources.update({"fit", "aggregate_fisher_information_matrices"})
    return resources


def _explicit_node_workers():
    """Private worker functions handed to reportengine via ExplicitNode."""
    from smefit.fisher import _fisher_in_pca_basis
    from smefit.fit_result import _fit_in_pca_basis
    from smefit.whitening import (
        _whitening_baseline_shift,
        _whitening_gradient_descent_shift,
    )

    return [
        ("smefit.whitening._whitening_baseline_shift", _whitening_baseline_shift),
        (
            "smefit.whitening._whitening_gradient_descent_shift",
            _whitening_gradient_descent_shift,
        ),
        ("smefit.fit_result._fit_in_pca_basis", _fit_in_pca_basis),
        ("smefit.fisher._fisher_in_pca_basis", _fisher_in_pca_basis),
    ]


def test_provider_annotations_accepted_by_isinstance():
    """No parametrised generics (Mapping[str, Any], list[str], ...) on providers."""
    bad = [
        f"{qualname}({param.name}: {param.annotation})"
        for qualname, func in list(_provider_functions()) + _explicit_node_workers()
        for param in inspect.signature(func).parameters.values()
        if param.annotation is not param.empty and _isinstance_rejects(param.annotation)
    ]
    assert not bad, f"annotations isinstance cannot take: {bad}"


def test_parse_input_annotations_accepted_by_isinstance():
    """The checked argument of every parse_ is the first one after self."""
    bad = []
    for name, method in inspect.getmembers(smefitConfig, inspect.isfunction):
        if not name.startswith("parse_"):
            continue
        params = list(inspect.signature(method).parameters.values())[1:2]
        bad += [
            f"{name}({p.name}: {p.annotation})"
            for p in params
            if p.annotation is not p.empty and _isinstance_rejects(p.annotation)
        ]
    assert not bad, f"annotations isinstance cannot take: {bad}"


def test_explicit_node_parameters_accept_explicit_node():
    """While the graph is built, an @explicit_node resource is its ExplicitNode.

    So a provider parameter it fills must admit ExplicitNode in its annotation
    (see smefit.whitening.WhitenTransformNode), or carry none.
    """
    resources = _explicit_node_resources()
    assert "whitening_transformation" in resources
    node = ExplicitNode(lambda: None)
    bad = [
        f"{qualname}({param.name}: {param.annotation})"
        for qualname, func in _provider_functions()
        for param in inspect.signature(func).parameters.values()
        if param.name in resources
        and param.annotation is not param.empty
        and not isinstance(node, param.annotation)
    ]
    assert not bad, f"annotations rejecting the ExplicitNode: {bad}"


def test_rejected_actions_leave_existing_output_untouched(tmp_path):
    """A runcard rejected for its actions_ must fail before the output folder
    is initialised: otherwise it overwrites input/runcard.yaml of the fit
    already there, which would no longer match that fit's results."""
    output = tmp_path / "existing_fit"
    (output / "input").mkdir(parents=True)
    original = "actions_:\n- run_analytic_fit\n"
    (output / "input" / "runcard.yaml").write_text(original)

    runcard = tmp_path / "two_fits.yaml"
    runcard.write_text("actions_:\n- run_analytic_fit\n- run_hessian_fit\n")

    # App.init would also set the global log level, excepthook and plot style,
    # leaking into later tests: set up only what App.run needs.
    app = smefitApp()
    app.args = app.get_commandline_arguments([str(runcard), "-o", str(output)])
    app.environment = app.make_environment(app.args)
    app.init_providers(app.args)
    with pytest.raises(SystemExit) as exc:
        app.run()

    assert exc.value.code == 1
    assert (output / "input" / "runcard.yaml").read_text() == original
    assert not (output / "figures").exists()


def test_get_config_leaves_a_missing_actions_to_app_run(tmp_path):
    """Without actions_ there is nothing to reject early: get_config returns
    the config and lets App.run report the missing key."""
    runcard = tmp_path / "no_actions.yaml"
    runcard.write_text("use_quad: True\n")

    app = smefitApp()
    app.args = app.get_commandline_arguments(
        [str(runcard), "-o", str(tmp_path / "out")]
    )
    app.environment = app.make_environment(app.args)
    app.init_providers(app.args)
    config = app.get_config()

    assert "actions_" not in config
    assert not (tmp_path / "out").exists()
