"""Unit tests for smefit/paths.py — resolve_path and the user paths config."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

import smefit.paths as paths_mod
from smefit.paths import load_user_paths, resolve_path

if TYPE_CHECKING:
    from pathlib import Path

_SMEFIT = "/Users/alice/smefit"
_USER_PATHS = {
    "new_smefit": f"{_SMEFIT}/new_smefit",
    "smefit_database": f"{_SMEFIT}/smefit_database",
    "smefit_results": f"{_SMEFIT}/smefit_results",
}


def test_resolve_smefit_database_prefix():
    with patch("smefit.paths.load_user_paths", return_value=_USER_PATHS):
        assert (
            resolve_path("smefit_database/commondata")
            == f"{_SMEFIT}/smefit_database/commondata"
        )


def test_resolve_new_smefit_prefix():
    with patch("smefit.paths.load_user_paths", return_value=_USER_PATHS):
        assert (
            resolve_path("new_smefit/external_chi2/foo.py")
            == f"{_SMEFIT}/new_smefit/external_chi2/foo.py"
        )


def test_resolve_smefit_results_prefix():
    with patch("smefit.paths.load_user_paths", return_value=_USER_PATHS):
        assert resolve_path("smefit_results/myfit") == f"{_SMEFIT}/smefit_results/myfit"


def test_resolve_prefix_only_no_slash():
    with patch("smefit.paths.load_user_paths", return_value=_USER_PATHS):
        assert resolve_path("smefit_database") == f"{_SMEFIT}/smefit_database"


def test_resolve_missing_key_raises():
    with patch("smefit.paths.load_user_paths", return_value={}):
        with pytest.raises(ValueError, match="smefit_setup_local"):
            resolve_path("smefit_database/commondata")


def test_resolve_absolute_path_unchanged():
    assert resolve_path("/absolute/path/to/data") == "/absolute/path/to/data"


def test_resolve_unknown_prefix_unchanged():
    assert resolve_path("some_other_dir/foo") == "some_other_dir/foo"


def test_resolve_trailing_slash_stripped_from_base():
    with patch(
        "smefit.paths.load_user_paths",
        return_value={"smefit_database": f"{_SMEFIT}/smefit_database/"},
    ):
        assert (
            resolve_path("smefit_database/commondata")
            == f"{_SMEFIT}/smefit_database/commondata"
        )


@pytest.fixture
def config_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Point the current and legacy config names into tmp_path/.config."""
    current = tmp_path / ".config" / "smefit_paths.yaml"
    legacy = current.with_name("paths.yaml")
    current.parent.mkdir()
    monkeypatch.setattr(paths_mod, "USER_PATHS_CONFIG", current)
    monkeypatch.setattr(paths_mod, "_LEGACY_PATHS_CONFIG", legacy)
    return current, legacy


def test_user_paths_config_named_after_package() -> None:
    # In a non-editable install .config/ sits in site-packages, so the file
    # name itself has to say it belongs to smefit.
    assert paths_mod.USER_PATHS_CONFIG.name == "smefit_paths.yaml"
    assert paths_mod._LEGACY_PATHS_CONFIG.parent == paths_mod.USER_PATHS_CONFIG.parent


def test_load_user_paths_migrates_legacy_config(
    config_files: tuple[Path, Path],
) -> None:
    current, legacy = config_files
    legacy.write_text("smefit_database: /data/db\n")

    assert load_user_paths() == {"smefit_database": "/data/db"}
    assert current.read_text() == "smefit_database: /data/db\n"
    assert not legacy.exists()


def test_load_user_paths_prefers_current_over_legacy(
    config_files: tuple[Path, Path],
) -> None:
    current, legacy = config_files
    current.write_text("smefit_database: /new\n")
    legacy.write_text("smefit_database: /old\n")

    assert load_user_paths() == {"smefit_database": "/new"}
    assert legacy.exists()


def test_load_user_paths_without_config(config_files: tuple[Path, Path]) -> None:
    current, legacy = config_files
    assert load_user_paths() == {}
    assert not current.exists() and not legacy.exists()
