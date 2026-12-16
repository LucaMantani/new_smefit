"""Tests for smefit.report_site, against the ``FakeWebDAV`` server (tests/fake_webdav.py)."""

from __future__ import annotations

import io
import pathlib
import subprocess
import sys
import tarfile
from typing import TYPE_CHECKING, Any

import pytest
from webdav3.exceptions import ResponseErrorCode

from smefit import report_site, server_utils
from smefit.scripts import smefit_report_website
from smefit.server_utils import ServerError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from tests.fake_webdav import FakeWebDAV


META_OLD = {"created_at": "2026-01-01T10:00:00", "uploaded_by": "Alice"}
META_NEW = {
    "created_at": "2026-05-29T11:57:49",
    "uploaded_by": "Bob",
    "comment": "linear <fit>",
    "project": "linear_fits",
}


def make_tarball(
    members: Mapping[str, bytes], links: Mapping[str, str] | None = None
) -> bytes:
    """A gzipped tarball with the given file members and symlinks."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tar.addfile(info)
    return buffer.getvalue()


def report_tarball(name: str) -> bytes:
    """A report as smefit_upload packs it: everything under ``<name>/``."""
    return make_tarball(
        {
            f"{name}/index.html": b"<html><img src='fig.png'></html>",
            f"{name}/report.css": b"body {}",
            f"{name}/fig.png": b"PNG",
            f"{name}/fig.pdf": b"PDF",
            f"{name}/table.tex": b"TEX",
            f"{name}/data.pkl": b"PKL",
            f"{name}/table.csv": b"a,b",
            f"{name}/runcard.yaml": b"x: 1",
        }
    )


def serve(
    server: FakeWebDAV,
    reports: Mapping[str, Mapping[str, Any]],
    tarballs: Mapping[str, bytes],
) -> None:
    """Put a registry listing *reports* and the given tarballs on the fake server."""
    server.put_json(server_utils.REGISTRY_PATH, {"fits": {}, "reports": reports})
    for name, blob in tarballs.items():
        target = server.path(server_utils._remote_path("report", name))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)


def build(tmp_path: pathlib.Path) -> dict[str, report_site.Report]:
    reports = report_site.build_site(tmp_path / "site", server="public")
    return {r.name: r for r in reports}


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------


def test_fingerprint_ignores_key_order() -> None:
    a = {"r1": {"created_at": "x", "uploaded_by": "y"}, "r2": {}}
    b = {"r2": {}, "r1": {"uploaded_by": "y", "created_at": "x"}}
    assert report_site.fingerprint(a) == report_site.fingerprint(b)


def test_fingerprint_changes_on_new_or_overwritten_report() -> None:
    base = {"r1": dict(META_OLD)}
    added = {**base, "r2": dict(META_NEW)}
    overwritten = {"r1": {**META_OLD, "created_at": "2026-02-02T00:00:00"}}
    digests = {report_site.fingerprint(x) for x in (base, added, overwritten)}
    assert len(digests) == 3


def test_registry_fingerprint_reads_only_the_registry(
    fake_server: FakeWebDAV,
) -> None:
    reports = {"rep": META_OLD}
    serve(fake_server, reports, {})  # no tarball: it must not be needed
    assert report_site.registry_fingerprint("public") == report_site.fingerprint(
        reports
    )


# ---------------------------------------------------------------------------
# Server selection
# ---------------------------------------------------------------------------


def test_public_build_uses_bundled_credentials(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    serve(fake_server, {"rep": META_OLD}, {"rep": report_tarball("rep")})
    build(tmp_path)
    assert fake_server.options == [server_utils._BUNDLED_PUBLIC_SERVER]


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def test_kept_and_stripped_files(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    serve(fake_server, {"rep": META_OLD}, {"rep": report_tarball("rep")})
    build(tmp_path)
    kept = {p.name for p in (tmp_path / "site" / "rep").rglob("*") if p.is_file()}
    assert kept == {"index.html", "report.css", "fig.png", "fig.pdf", "table.csv"}


def test_archive_with_directory_entries(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    """smefit_upload packs a folder, so its archives also list the directories."""
    source = tmp_path / "rep"
    (source / "figures").mkdir(parents=True)
    (source / "index.html").write_text("<html></html>")
    (source / "figures" / "fig.png").write_bytes(b"PNG")
    serve(fake_server, {"rep": META_OLD}, {})
    fake_server.put_archive(server_utils._remote_path("report", "rep"), source)
    assert build(tmp_path)["rep"].available
    assert (tmp_path / "site" / "rep" / "figures" / "fig.png").read_bytes() == b"PNG"


def test_nested_index_gets_redirect(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    blob = make_tarball(
        {"rep/output/index.html": b"<html></html>", "rep/output/fig.png": b"PNG"}
    )
    serve(fake_server, {"rep": META_OLD}, {"rep": blob})
    assert build(tmp_path)["rep"].available
    top = (tmp_path / "site" / "rep" / "index.html").read_text()
    assert 'url=output/index.html"' in top


def test_report_without_index_is_unavailable(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    serve(fake_server, {"rep": META_OLD}, {"rep": make_tarball({"rep/fig.png": b"P"})})
    assert not build(tmp_path)["rep"].available
    assert not (tmp_path / "site" / "rep").exists()


@pytest.mark.parametrize(
    "blob",
    [
        pytest.param(
            make_tarball({"rep/index.html": b"x", "../evil.html": b"x"}), id="dotdot"
        ),
        pytest.param(
            make_tarball({"rep/index.html": b"x", "/tmp/evil.html": b"x"}),
            id="absolute",
        ),
        pytest.param(
            make_tarball(
                {"rep/index.html": b"x"}, links={"rep/link.html": "/etc/passwd"}
            ),
            id="symlink",
        ),
        pytest.param(
            make_tarball({"rep/index.html": b"x", "other/index.html": b"x"}),
            id="two-top-folders",
        ),
        pytest.param(
            make_tarball({"rep/index.html": b"x", "loose.html": b"x"}),
            id="file-outside-folder",
        ),
        pytest.param(make_tarball({"index.html": b"x"}), id="no-top-folder"),
    ],
)
def test_malicious_archive_is_rejected(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path, blob: bytes
) -> None:
    serve(fake_server, {"rep": META_OLD}, {"rep": blob})
    assert not build(tmp_path)["rep"].available
    assert not (tmp_path / "site" / "rep").exists()
    assert not (tmp_path / "evil.html").exists()


def test_renamed_report_is_published_under_its_new_name(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    """smefit_mv renames the archive, not the folder inside it."""
    serve(fake_server, {"new_name": META_OLD}, {"new_name": report_tarball("old_name")})
    assert build(tmp_path)["new_name"].available
    site = tmp_path / "site"
    assert (site / "new_name" / "index.html").exists()
    assert (site / "new_name" / "fig.png").exists()
    assert not (site / "old_name").exists()
    assert 'href="new_name/"' in (site / "index.html").read_text()


@pytest.mark.parametrize("name", ["../up", ".hidden", "a/b", ""])
def test_unsafe_report_name_is_rejected(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path, name: str
) -> None:
    serve(fake_server, {name: META_OLD}, {})
    report = build(tmp_path)[name]
    assert not report.available
    assert "unsafe report name" in (report.error or "")


@pytest.mark.parametrize(
    "name",
    [
        "index.html",
        "Index.html",
        "404.html",
        "robots.txt",
        "registry.sha256",
        "_worker.js",
    ],
)
def test_reserved_report_name_is_rejected(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path, name: str
) -> None:
    """Such a report is unavailable; the site's own files and the others are intact."""
    serve(
        fake_server,
        {name: META_OLD, "good": META_NEW},
        {name: report_tarball(name), "good": report_tarball("good")},
    )
    reports = build(tmp_path)
    assert not reports[name].available
    assert "reserved report name" in (reports[name].error or "")
    assert reports["good"].available
    site = tmp_path / "site"
    assert {p.name for p in site.iterdir() if p.is_dir()} == {"good"}
    assert {p.name for p in site.iterdir() if p.is_file()} == report_site.RESERVED_NAMES


def test_broken_report_does_not_stop_the_others(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    serve(
        fake_server,
        {"good": META_OLD, "corrupt": META_NEW, "missing": META_OLD},
        {"good": report_tarball("good"), "corrupt": b"not a tarball"},
    )
    reports = build(tmp_path)
    assert reports["good"].available
    assert not reports["corrupt"].available
    assert not reports["missing"].available
    index = (tmp_path / "site" / "index.html").read_text()
    assert index.count("(unavailable)") == 2


def test_failed_download_fails_the_build(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server error must not deploy a site of "unavailable" reports."""
    serve(fake_server, {"rep": META_OLD}, {"rep": report_tarball("rep")})

    def refuse(remote_path: str, local_path: str) -> None:
        raise ResponseErrorCode(remote_path, 503, "unavailable")

    monkeypatch.setattr(fake_server, "download_sync", refuse)
    with pytest.raises(ResponseErrorCode):
        build(tmp_path)
    assert not (tmp_path / "site" / "index.html").exists()


# ---------------------------------------------------------------------------
# Site pages
# ---------------------------------------------------------------------------


def test_index_lists_reports_newest_first(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    serve(
        fake_server,
        {"old_rep": META_OLD, "new_rep": META_NEW},
        {"old_rep": report_tarball("old_rep"), "new_rep": report_tarball("new_rep")},
    )
    build(tmp_path)
    index = (tmp_path / "site" / "index.html").read_text()
    assert index.index('href="new_rep/"') < index.index('href="old_rep/"')
    assert "linear &lt;fit&gt;" in index  # comments are escaped
    assert '<option value="linear_fits">' in index
    assert 'data-project="linear_fits"' in index


def test_site_files_and_fingerprint(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    reports = {"rep": META_OLD}
    serve(fake_server, reports, {"rep": report_tarball("rep")})
    build(tmp_path)
    site = tmp_path / "site"
    assert (site / "robots.txt").read_text() == "User-agent: *\nDisallow: /\n"
    assert (site / "registry.sha256").read_text().strip() == report_site.fingerprint(
        reports
    )
    assert 'name="robots" content="noindex' in (site / "index.html").read_text()


def test_not_found_page_links_to_the_index(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    """Served at any unknown address, so a relative link would be dead too."""
    serve(fake_server, {}, {})
    build(tmp_path)
    page = (tmp_path / "site" / "404.html").read_text()
    assert "Report not found" in page
    assert 'href="/"' in page


def test_refuses_non_empty_output(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    serve(fake_server, {}, {})
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "stale.html").write_text("x")
    with pytest.raises(ServerError, match="not empty"):
        build(tmp_path)


def test_missing_registry_fails_the_build(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    """The registry is briefly absent while it is rewritten: not an empty site."""
    with pytest.raises(ServerError, match="registry.json not found"):
        build(tmp_path)
    assert not (tmp_path / "site").exists()
    with pytest.raises(ServerError, match="registry.json not found"):
        report_site.registry_fingerprint("public")


def test_empty_registry_builds_an_empty_site(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    serve(fake_server, {}, {})
    assert build(tmp_path) == {}
    assert "0 report(s)" in (tmp_path / "site" / "index.html").read_text()


def test_malformed_reports_section_fails_the_build(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    fake_server.put_json(server_utils.REGISTRY_PATH, {"fits": {}, "reports": ["rep"]})
    with pytest.raises(ServerError, match="not a mapping"):
        build(tmp_path)
    assert not (tmp_path / "site").exists()


# ---------------------------------------------------------------------------
# smefit_report_website CLI
# ---------------------------------------------------------------------------


def test_cli_builds_the_site(fake_server: FakeWebDAV, tmp_path: pathlib.Path) -> None:
    serve(fake_server, {"rep": META_OLD}, {"rep": report_tarball("rep")})
    smefit_report_website.main(["--out", str(tmp_path / "site"), "--server", "public"])
    assert (tmp_path / "site" / "rep" / "index.html").exists()
    assert (tmp_path / "site" / "index.html").exists()


def test_cli_fingerprint_prints_only_the_hash(
    fake_server: FakeWebDAV, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = {"rep": META_OLD}
    serve(fake_server, reports, {})
    smefit_report_website.main(["--fingerprint", "--server", "public"])
    assert capsys.readouterr().out == report_site.fingerprint(reports) + "\n"


@pytest.mark.parametrize(
    "argv", [[], ["--fingerprint", "--out", "site"]], ids=["neither", "both"]
)
def test_cli_needs_exactly_one_action(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        smefit_report_website.main(argv)
    assert exc.value.code == 2


def test_cli_server_error_exits_1(
    fake_server: FakeWebDAV, tmp_path: pathlib.Path
) -> None:
    serve(fake_server, {}, {})
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "stale.html").write_text("x")
    with pytest.raises(SystemExit) as exc:
        smefit_report_website.main(
            ["--out", str(tmp_path / "site"), "--server", "public"]
        )
    assert exc.value.code == 1


def test_runs_without_reportengine_or_jax() -> None:
    """Deploy jobs install smefit with --no-deps: only yaml and webdav3 are there."""
    code = (
        "import sys\n"
        "sys.modules['reportengine'] = None\n"
        "sys.modules['jax'] = None\n"
        "import smefit.report_site, smefit.scripts.smefit_report_website\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
