"""Tests for the option conventions shared by the server CLI scripts.

Every script spells an option the same way, with the same short letter, so
that what works in ``smefit_ls`` works everywhere. The convention is read off
the scripts' source rather than their parsers, which are built inside
``main()``.
"""

from __future__ import annotations

import ast
import importlib
import logging
import pathlib
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from smefit import server_utils

SCRIPTS_DIR = pathlib.Path(__file__).parents[1] / "smefit" / "scripts"

# The one short letter of each option, in every script that has the option.
SHORT_OPTIONS = {
    "--server": "-s",
    "--project": "-p",
    "--local": "-l",
    "--comment": "-c",
    "--comments": "-c",
    "--force": "-f",
    "--view": "-v",
    "--user": "-u",
    "--grep": "-g",
    "--last": "-n",
    "--type": "-t",
}
# Run once to write the credentials file: deliberately long options only.
NO_SHORT_OPTIONS = {"smefit_setup_server"}


def declared_options(path: pathlib.Path) -> list[list[str]]:
    """The option strings of every ``add_argument`` call declaring an option."""
    options = []
    for node in ast.walk(ast.parse(path.read_text())):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", "") == "add_argument"
        ):
            names = [
                a.value
                for a in node.args
                if isinstance(a, ast.Constant) and str(a.value).startswith("-")
            ]
            if names:
                options.append(names)
    return options


SCRIPTS = sorted(p for p in SCRIPTS_DIR.glob("*.py") if p.stem != "__init__")


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_options_follow_the_shared_convention(script: pathlib.Path) -> None:
    for names in declared_options(script):
        longs = [n for n in names if n.startswith("--")]
        shorts = [n for n in names if not n.startswith("--")]
        if script.stem in NO_SHORT_OPTIONS:
            assert not shorts, f"{script.stem} takes no short options: {names}"
            continue
        for short in shorts:
            assert any(SHORT_OPTIONS.get(n) == short for n in longs), (
                f"{script.stem}: {short} is reserved for "
                f"{[k for k, v in SHORT_OPTIONS.items() if v == short] or 'nothing'}, "
                f"not {longs}"
            )
        for long in longs:
            if long in SHORT_OPTIONS:
                assert (
                    SHORT_OPTIONS[long] in shorts
                ), f"{script.stem}: {long} needs its short form {SHORT_OPTIONS[long]}"


def test_the_convention_covers_every_script() -> None:
    """Guards the glob: the scripts tested above are the server scripts."""
    stems = {p.stem for p in SCRIPTS}
    assert {
        "smefit_ls",
        "smefit_upload",
        "smefit_rm",
        "smefit_mv",
        "smefit_get",
    } <= stems


# ---------------------------------------------------------------------------
# -c/--comment reaches the server functions; -m/--message is gone
# ---------------------------------------------------------------------------


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str, Any]]]:
    """Fake the server functions the scripts call, recording each call.

    Also restores the root logger, to which the scripts add a handler.
    """
    recorded: list[tuple[str, Any]] = []

    class FakeUploader:
        def __init__(self, server: str | None = None) -> None:
            recorded.append(("Uploader", server))

        def upload(self, *args: Any) -> None:
            recorded.append(("upload", args))

    def trash(*args: Any, **kwargs: Any) -> None:
        recorded.append(("trash", (args, kwargs)))

    monkeypatch.setattr(server_utils, "Uploader", FakeUploader)
    monkeypatch.setattr(server_utils, "list_projects", lambda server=None: ["proj"])
    monkeypatch.setattr(server_utils, "trash", trash)
    monkeypatch.setattr(
        "builtins.input", lambda prompt="": pytest.fail(f"unexpected prompt {prompt!r}")
    )

    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield recorded
    root.handlers[:] = handlers
    root.setLevel(level)


def run(monkeypatch: pytest.MonkeyPatch, script: str, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", [script, *args])
    importlib.import_module(f"smefit.scripts.{script}").main()


@pytest.mark.parametrize("flag", ["-c", "--comment"])
def test_upload_takes_the_comment_and_short_options(
    calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    run(
        monkeypatch,
        "smefit_upload",
        "fit", "my_fit", "/some/path", "-s", "public", "-f", flag, "note", "-p", "proj",
    )  # fmt: skip
    assert calls == [
        ("Uploader", "public"),
        ("upload", ("fit", "my_fit", "/some/path", True, "note", "proj")),
    ]


@pytest.mark.parametrize("flag", ["-c", "--comment"])
def test_rm_takes_the_comment(
    calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    run(monkeypatch, "smefit_rm", "fit", "a", "b", "-f", "-s", "public", flag, "old")
    assert calls == [
        ("trash", (("fit", name), {"server": "public", "message": "old"}))
        for name in ("a", "b")
    ]


@pytest.mark.parametrize("script", ["smefit_upload", "smefit_rm"])
@pytest.mark.parametrize("flag", ["-m", "--message"])
def test_message_option_is_gone(
    calls: list[tuple[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    script: str,
    flag: str,
) -> None:
    with pytest.raises(SystemExit) as exc:
        run(monkeypatch, script, "fit", "a", "-f", flag, "note")
    assert exc.value.code == 2
    assert calls == []
