"""``FakeWebDAV``: a directory-backed stand-in for ``webdav3.client.Client``.

Shared by the server tests (``test_server_utils.py``, ``test_report_site.py``);
the ``fake_server`` and ``config_path`` fixtures that install it live in
``conftest.py``. It reproduces the SURFdrive restrictions the server code is
written around: a PUT onto an existing file, a MOVE onto an existing path, and a
MKCOL/PUT/MOVE under a missing parent all fail.
"""

from __future__ import annotations

import datetime
import json
import pathlib
import shutil
import tarfile
import types
from typing import Any

from webdav3.exceptions import (
    RemoteParentNotFound,
    RemoteResourceNotFound,
    ResponseErrorCode,
)


class FakeWebDAV:
    """Directory-backed stand-in for ``webdav3.client.Client``.

    Installed in place of the ``Client`` class: calling the instance records the
    options a client was built with and returns the instance itself, so every
    client the module creates talks to the same fake server.
    """

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.root.mkdir(parents=True)
        self.options: list[dict[str, str]] = []

    def __call__(self, options: dict[str, str]) -> FakeWebDAV:
        self.options.append(dict(options))
        return self

    def path(self, remote_path: str) -> pathlib.Path:
        return self.root / remote_path.strip("/")

    def check(self, remote_path: str = "/") -> bool:
        return self.path(remote_path).exists()

    def mkdir(self, remote_path: str) -> None:
        target = self.path(remote_path)
        if not target.parent.exists():
            raise RemoteParentNotFound(remote_path)
        target.mkdir(exist_ok=True)

    def list(self, remote_path: str = "/") -> list[str]:
        target = self.path(remote_path)
        if not target.is_dir():
            raise RemoteResourceNotFound(remote_path)
        return sorted(c.name + ("/" if c.is_dir() else "") for c in target.iterdir())

    def upload_sync(self, remote_path: str, local_path: str) -> None:
        target = self.path(remote_path)
        if not target.parent.exists():
            raise RemoteParentNotFound(remote_path)
        if target.exists():
            raise ResponseErrorCode(remote_path, 403, "overwrite rejected")
        shutil.copyfile(local_path, target)

    def download_sync(self, remote_path: str, local_path: str) -> None:
        source = self.path(remote_path)
        if not source.is_file():
            raise RemoteResourceNotFound(remote_path)
        shutil.copyfile(source, local_path)

    def move(
        self, remote_path_from: str, remote_path_to: str, overwrite: bool = False
    ) -> None:
        source = self.path(remote_path_from)
        target = self.path(remote_path_to)
        if not source.exists():
            raise RemoteResourceNotFound(remote_path_from)
        if not target.parent.exists():
            raise RemoteParentNotFound(remote_path_to)
        if target.exists() and not overwrite:
            raise ResponseErrorCode(remote_path_to, 412, "destination exists")
        source.rename(target)

    def clean(self, remote_path: str) -> None:
        target = self.path(remote_path)
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()

    def free(self) -> int:
        return 123_456

    # -- test helpers, not part of the webdav3 API --------------------------

    def read_json(self, remote_path: str) -> Any:
        return json.loads(self.path(remote_path).read_text())

    def put_json(self, remote_path: str, payload: Any) -> None:
        target = self.path(remote_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload))

    def put_archive(self, remote_path: str, source: pathlib.Path) -> None:
        """Place a tarball of *source* on the server, bypassing the module."""
        target = self.path(remote_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(target, "w:gz") as tar:
            tar.add(source, arcname=source.name)


def ticking_datetime() -> types.SimpleNamespace:
    """A ``datetime`` module whose clock advances one second per ``now()`` call.

    The module names registry backups by a second-resolution timestamp, so two
    registry writes in the same second would collide on the backup path.
    """
    current = [datetime.datetime(2026, 1, 1, 12, 0, 0)]

    class TickingDatetime(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
            current[0] += datetime.timedelta(seconds=1)
            return current[0]

    return types.SimpleNamespace(datetime=TickingDatetime)
