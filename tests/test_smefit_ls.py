"""Tests for the ``smefit_ls`` CLI.

The Comment column is shown only on request, a bare ``--project`` lets the
user choose the project from a list, ``--user`` and ``--grep`` filter by
uploader and name, and ``--last`` lists the most recent resources first.
"""

from __future__ import annotations

import importlib
import json
import logging
import pathlib
import types
from collections.abc import Iterator

import pytest

from smefit import paths, server_utils

COMMENT = "a comment only -c shows"

REGISTRY = {
    "fits": {
        "fit_a": {
            "created_at": "2026-01-01T00:00:00",
            "comment": COMMENT,
            "project": "alpha",
            "has_rge": True,
            "uploaded_by": "Alice",
        },
        "fit_b": {
            "created_at": "2026-01-02T00:00:00",
            "project": "beta",
            "uploaded_by": "Bob",
        },
    },
    "reports": {"rep_a": {"created_at": "2026-01-01T00:00:00", "comment": COMMENT}},
    "projects": ["beta", "alpha"],
}
MISC_REGISTRY = {
    "file.pkl": {"uploaded_at": "2026-01-01", "comment": COMMENT, "uploaded_by": "Bob"},
    "later.pkl": {"uploaded_at": "2026-02-01"},
}
BIN_REGISTRY = {
    "fit/old": {
        "resource_type": "fit",
        "resource_name": "old",
        "deleted_at": "2026-01-01T00:00:00",
        "deleted_by": "Alice",
        "comment": COMMENT,
    }
}


class FakeDownloader:
    """Stands in for ``server_utils.Downloader``, serving the registries above.

    Records the server each instance was asked for in ``servers``.
    """

    servers: list[str | None] = []

    def __init__(self, server: str | None = None) -> None:
        self.servers.append(server)

    def get_registry(self) -> dict:
        return json.loads(json.dumps(REGISTRY))

    def get_misc_registry(self) -> dict:
        return dict(MISC_REGISTRY)

    def get_bin_registry(self) -> dict:
        return dict(BIN_REGISTRY)

    def list_resources(self, resource_type: str) -> list[str]:
        # fit_x is on the server but missing from the registry.
        return {"fit": ["fit_a", "fit_b", "fit_x"], "misc": ["file.pkl", "later.pkl"]}[
            resource_type
        ]


@pytest.fixture
def smefit_ls(monkeypatch: pytest.MonkeyPatch) -> Iterator[types.ModuleType]:
    """The script module, with the server faked and the root logger restored.

    Colours are switched off: the module decides on them at import, from whether
    stdout is a terminal, which it is under ``pytest -s``.
    """
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    monkeypatch.setattr(server_utils, "Downloader", FakeDownloader)
    monkeypatch.setattr(FakeDownloader, "servers", [])
    module = importlib.import_module("smefit.scripts.smefit_ls")
    monkeypatch.setattr(module, "_USE_COLOR", False)
    yield module
    root.handlers[:] = handlers
    root.setLevel(level)


def run(
    module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *args: str,
) -> str:
    monkeypatch.setattr("sys.argv", ["smefit_ls", *args])
    module.main()
    return capsys.readouterr().out


@pytest.mark.parametrize("resource_type", ["registry", "fit", "report", "misc", "bin"])
def test_comments_hidden_by_default(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    resource_type: str,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, resource_type)
    assert "Comment" not in out
    assert COMMENT not in out


@pytest.mark.parametrize("flag", ["-c", "--comments"])
@pytest.mark.parametrize("resource_type", ["registry", "fit", "report", "misc", "bin"])
def test_comments_shown_on_request(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    resource_type: str,
    flag: str,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, resource_type, flag)
    assert "Comment" in out
    assert COMMENT in out


@pytest.mark.parametrize("resource_type", ["registry", "fit", "report"])
def test_local_registry_follows_the_flag(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
    resource_type: str,
) -> None:
    (tmp_path / server_utils.LOCAL_RESULTS_REGISTRY).write_text(json.dumps(REGISTRY))
    monkeypatch.setattr(paths, "get_local_results_dir", lambda: tmp_path)

    hidden = run(smefit_ls, monkeypatch, capsys, resource_type, "--local")
    shown = run(smefit_ls, monkeypatch, capsys, resource_type, "--local", "-c")
    assert COMMENT not in hidden
    assert COMMENT in shown


def test_flag_without_any_comment_adds_no_column(
    smefit_ls: types.ModuleType,
) -> None:
    headers, plain, _ = smefit_ls._fit_rows(
        {"fit_b": REGISTRY["fits"]["fit_b"]}, show_comments=True
    )
    assert "Comment" not in headers
    assert all(len(row) == len(headers) for row in plain)


# ---------------------------------------------------------------------------
# Bare --project: choose the project from a list
# ---------------------------------------------------------------------------


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replies to the project prompt, in order; an unexpected prompt fails."""
    replies: list[str] = []

    def reply(prompt: str = "") -> str:
        assert replies, f"unexpected prompt: {prompt!r}"
        return replies.pop(0)

    monkeypatch.setattr("builtins.input", reply)
    return replies


@pytest.fixture
def local_registry(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    (tmp_path / server_utils.LOCAL_RESULTS_REGISTRY).write_text(json.dumps(REGISTRY))
    monkeypatch.setattr(paths, "get_local_results_dir", lambda: tmp_path)


@pytest.mark.parametrize("local", [False, True])
def test_bare_project_picks_from_the_list(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: list[str],
    local_registry: None,
    local: bool,
) -> None:
    answers.append("1")  # projects are listed sorted: 1. alpha, 2. beta
    out = run(smefit_ls, monkeypatch, capsys, "fit", "--project", *["--local"] * local)
    assert "1. alpha" in out
    assert "[alpha]" in out
    assert "fit_a" in out
    assert "fit_b" not in out
    assert answers == []


@pytest.mark.parametrize("local", [False, True])
def test_bare_project_cancelled_prints_no_table(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: list[str],
    local_registry: None,
    local: bool,
) -> None:
    answers.append("")
    with pytest.raises(SystemExit) as exc:
        run(smefit_ls, monkeypatch, capsys, "fit", "--project", *["--local"] * local)
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "fit_a" not in out
    assert "fit_b" not in out


@pytest.mark.parametrize("local", [False, True])
def test_interrupting_the_project_list_exits_cleanly(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    local_registry: None,
    local: bool,
) -> None:
    """Ctrl-C at the prompt ends the command, without a traceback."""

    def interrupt(prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupt)
    with pytest.raises(SystemExit) as exc:
        run(smefit_ls, monkeypatch, capsys, "fit", "-p", *["-l"] * local)
    assert exc.value.code == 1
    assert "Interrupted by user." in capsys.readouterr().err


@pytest.mark.parametrize("resource_type", ["misc", "bin"])
@pytest.mark.parametrize("project", [[], ["alpha"]])
def test_project_is_rejected_without_projects(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: list[str],
    resource_type: str,
    project: list[str],
) -> None:
    """misc and bin have no projects: -p is an error, not a prompt."""
    with pytest.raises(SystemExit) as exc:
        run(smefit_ls, monkeypatch, capsys, resource_type, "-p", *project)
    assert exc.value.code == 2
    assert "does not apply" in capsys.readouterr().err
    assert FakeDownloader.servers == []


def test_named_project_needs_no_prompt(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: list[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", "--project", "beta")
    assert "fit_b" in out
    assert "fit_a" not in out


# ---------------------------------------------------------------------------
# Short options
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["-s", "--server"])
def test_server_option(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    run(smefit_ls, monkeypatch, capsys, "fit", flag, "public")
    assert FakeDownloader.servers == ["public"]


@pytest.mark.parametrize("flag", ["-p", "--project"])
def test_project_option(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", flag, "beta")
    assert "fit_b" in out
    assert "fit_a" not in out


@pytest.mark.parametrize("flag", ["-t", "--type"])
def test_type_option(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    assert "Bin (1 entries) [fit]" in run(
        smefit_ls, monkeypatch, capsys, "bin", flag, "fit"
    )
    assert "Bin (0 entries) [report]" in run(
        smefit_ls, monkeypatch, capsys, "bin", flag, "report"
    )


@pytest.mark.parametrize("flag", ["-l", "--local"])
def test_local_option(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    local_registry: None,
    flag: str,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", flag)
    assert "Local fits (2)" in out
    assert FakeDownloader.servers == []


# ---------------------------------------------------------------------------
# -g/--grep: filter by name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["-g", "--grep"])
def test_grep_filters_fits_case_insensitively(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", flag, "_A")
    assert "Fits (1) [~_A]" in out
    assert "fit_a" in out
    assert "fit_b" not in out
    assert "fit_x" not in out


def test_grep_filters_unregistered_fits(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", "-g", "x")
    assert "Fits (0) [~x]" in out
    assert "fit_x" in out
    assert "(not in registry)" in out


def test_grep_filters_the_registry(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "registry", "-g", "rep")
    assert "Fits (0) [~rep]" in out
    assert "Reports (1) [~rep]" in out
    assert "rep_a" in out


def test_grep_combines_with_project(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", "-p", "alpha", "-g", "b")
    assert "Fits (0) [alpha] [~b]" in out


@pytest.mark.parametrize(("pattern", "count"), [("FILE", 1), ("nope", 0)])
def test_grep_filters_misc(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pattern: str,
    count: int,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "misc", "-g", pattern)
    assert f"misc/ ({count} entries) [~{pattern}]" in out


@pytest.mark.parametrize(("pattern", "count"), [("OLD", 1), ("fit", 0)])
def test_grep_filters_bin_by_resource_name(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pattern: str,
    count: int,
) -> None:
    """The bin key is ``<type>/<name>``; only the name is matched."""
    out = run(smefit_ls, monkeypatch, capsys, "bin", "-g", pattern)
    assert f"Bin ({count} entries) [~{pattern}]" in out


def test_grep_filters_local_listings(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    local_registry: None,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", "-l", "-g", "b")
    assert "Local fits (1) [~b]" in out
    assert "fit_b" in out
    assert "fit_a" not in out


# ---------------------------------------------------------------------------
# -n/--last: the most recent resources, newest first
# ---------------------------------------------------------------------------


def test_listings_are_by_name_by_default(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit")
    assert out.index("fit_a") < out.index("fit_b")
    assert "fit_x" in out


@pytest.mark.parametrize("flag", ["-n", "--last"])
def test_last_lists_newest_first(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", flag, "2")
    assert "Fits (2) [newest 2]" in out
    assert out.index("fit_b") < out.index("fit_a")


def test_last_keeps_the_most_recent(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", "-n", "1")
    assert "Fits (1) [newest 1]" in out
    assert "fit_b" in out
    assert "fit_a" not in out
    # A fit missing from the registry has no date, so it is not among the newest.
    assert "fit_x" not in out


def test_last_applies_per_table(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "registry", "-n", "1")
    assert "Fits (1) [newest 1]" in out
    assert "Reports (1) [newest 1]" in out


@pytest.mark.parametrize("local", [False, True])
def test_last_picks_among_rge_fits(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    local_registry: None,
    local: bool,
) -> None:
    """The newest fit (fit_b) has no RGE matrix: the newest RGE fit is fit_a."""
    out = run(smefit_ls, monkeypatch, capsys, "rge", "-n", "1", *["-l"] * local)
    assert "fit_a" in out
    assert "fit_b" not in out


def test_last_orders_misc_by_upload_date(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "misc", "-n", "1")
    assert "misc/ (1 entries) [newest 1]" in out
    assert "later.pkl" in out
    assert "file.pkl" not in out


def test_last_applies_to_the_bin(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "bin", "-n", "1")
    assert "Bin (1 entries) [newest 1]" in out


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_last_rejects_non_positive_counts(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    with pytest.raises(SystemExit) as exc:
        run(smefit_ls, monkeypatch, capsys, "fit", "-n", value)
    assert exc.value.code == 2


def test_select_puts_undated_entries_last_and_breaks_ties_by_name(
    smefit_ls: types.ModuleType,
) -> None:
    entries = {
        "undated": {},
        "b_same_day": {"created_at": "2026-01-02"},
        "a_same_day": {"created_at": "2026-01-02"},
        "older": {"created_at": "2026-01-01"},
    }
    assert list(smefit_ls._select(entries, None, "created_at")) == sorted(entries)
    assert list(smefit_ls._select(entries, 10, "created_at")) == [
        "a_same_day",
        "b_same_day",
        "older",
        "undated",
    ]


# ---------------------------------------------------------------------------
# -u/--user: filter by uploader
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["-u", "--user"])
def test_user_filters_fits_ignoring_case(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", flag, "bob")
    assert "Fits (1) [by bob]" in out
    assert "fit_b" in out
    assert "fit_a" not in out
    # A fit missing from the registry has no uploader.
    assert "fit_x" not in out


def test_user_is_an_exact_match(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "Fits (0) [by Bo]" in run(smefit_ls, monkeypatch, capsys, "fit", "-u", "Bo")


def test_user_filters_the_registry(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "registry", "-u", "Alice")
    assert "Fits (1) [by Alice]" in out
    assert "Reports (0) [by Alice]" in out


def test_user_combines_with_the_other_filters(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(
        smefit_ls, monkeypatch, capsys, "fit", "-p", "beta", "-u", "Bob", "-g", "b"
    )
    assert "Fits (1) [beta] [by Bob] [~b]" in out


def test_user_filters_misc(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "misc", "-u", "Bob")
    assert "misc/ (1 entries) [by Bob]" in out
    assert "file.pkl" in out
    assert "later.pkl" not in out


@pytest.mark.parametrize(("user", "count"), [("alice", 1), ("Bob", 0)])
def test_user_filters_the_bin_by_deleter(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    user: str,
    count: int,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "bin", "-u", user)
    assert f"Bin ({count} entries) [by {user}]" in out


def test_user_filters_local_listings(
    smefit_ls: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    local_registry: None,
) -> None:
    out = run(smefit_ls, monkeypatch, capsys, "fit", "-l", "-u", "alice")
    assert "Local fits (1) [by alice]" in out
    assert "fit_a" in out
    assert "fit_b" not in out
