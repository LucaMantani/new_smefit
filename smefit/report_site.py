"""Build a static site mirroring the HTML reports stored on a smefit server.

Reports are uploaded to the WebDAV server as tarballs (``smefit_upload report``),
which a browser cannot open in place. ``build_site`` downloads every report in
the server registry and writes a folder that any static host can serve, so a
report can be shared as a link instead of downloaded:

- ``<name>/``: the report's browser-relevant files (``KEPT_SUFFIXES``);
- ``index.html``: every report in the registry, newest first, with a project
  filter. A report that cannot be published is listed as unavailable rather than
  failing the build;
- ``registry.sha256``: the ``fingerprint`` of the registry's reports, so a
  deploy can be skipped when nothing changed;
- ``404.html``: what the host serves for an unknown address, such as the link of
  a report since renamed or removed;
- ``robots.txt``: keeps search engines away. This is not access control.

The site is rebuilt from scratch every time and the server stays the source of
truth. Where it is deployed is not this module's concern: the deploy workflows
live outside new_smefit, since a private site must not deploy from a public
repository.

Tarballs come from anyone with write access, so extraction accepts only plain
files and directories under a single top-level folder: links, absolute paths,
``..`` and files outside that folder reject the whole report. The folder's name
may differ from the report's, since ``smefit_mv`` renames the archive but not
its contents.

This module is not a reportengine node and imports nothing beyond
``server_utils``, so it runs from a ``--no-deps`` install of smefit.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import pathlib
import shutil
import tarfile
import tempfile
import urllib.parse
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from smefit.server_utils import (
    _RESOURCE_MARKERS,
    ServerError,
    _get_client,
    _read_registry,
    _remote_path,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

log = logging.getLogger(__name__)

FINGERPRINT_FILE = "registry.sha256"
INDEX_FILE = _RESOURCE_MARKERS["report"]
NOT_FOUND_FILE = "404.html"
ROBOTS_FILE = "robots.txt"

# The site's own files: a report's folder cannot take one of these names.
RESERVED_NAMES = frozenset({FINGERPRINT_FILE, INDEX_FILE, NOT_FOUND_FILE, ROBOTS_FILE})

# Only what a browser needs to render a report and follow its links (reports
# link every figure to its PDF); everything else (tex, pkl, yaml, md,
# template, ...) is dropped to keep the site small.
KEPT_SUFFIXES = frozenset(
    {
        ".html",
        ".htm",
        ".css",
        ".js",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".csv",
        ".pdf",
    }
)


class ReportError(Exception):
    """A single report could not be published; the others carry on."""


@dataclass(frozen=True)
class Report:
    """One registry entry and whether it made it onto the site."""

    name: str
    meta: Mapping[str, Any]
    available: bool
    error: str | None = None

    @property
    def created_at(self) -> str:
        return str(self.meta.get("created_at") or "")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def fingerprint(reports: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON of a registry's ``reports`` section.

    Independent of key order; changes when a report is added, removed or
    overwritten (an overwrite rewrites ``created_at``).
    """
    canonical = json.dumps(reports, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _registry_reports(client: Any) -> dict[str, Any]:
    # _write_registry moves the old file away before uploading the new one, so the
    # registry can be briefly absent: fail rather than publish an empty site.
    reports = _read_registry(client, required=True)["reports"]
    if not isinstance(reports, dict):
        raise ServerError("The registry's 'reports' section is not a mapping.")
    return reports


def registry_fingerprint(server: str | None = None) -> str:
    """The ``fingerprint`` of *server*'s reports, without downloading any report."""
    return fingerprint(_registry_reports(_get_client(server, need_write=False)))


# ---------------------------------------------------------------------------
# One report
# ---------------------------------------------------------------------------


def _check_name(name: str) -> None:
    """A report name becomes a folder and a URL segment: keep it to one plain segment."""
    if (
        not name
        or name.startswith(".")
        or "/" in name
        or "\\" in name
        or "\x00" in name
    ):
        raise ReportError(f"unsafe report name {name!r}")
    # Cloudflare Pages gives some top-level names starting with "_" a meaning
    # (it runs _worker.js in place of the private site's password check).
    if name.startswith("_") or name.lower() in RESERVED_NAMES:
        raise ReportError(f"reserved report name {name!r}")


def _safe_member_path(member: tarfile.TarInfo) -> pathlib.PurePosixPath:
    """Validate a tar member and return its relative path.

    Only plain files and directories are accepted; links, devices, absolute
    paths and ``..`` are rejected.
    """
    if not (member.isfile() or member.isdir()):
        raise ReportError(f"refusing non-regular tar member {member.name!r}")
    path = pathlib.PurePosixPath(member.name)
    if path.is_absolute() or ".." in path.parts or member.name.startswith("\\"):
        raise ReportError(f"refusing unsafe tar member path {member.name!r}")
    return path


def extract_report(archive: pathlib.Path, dest: pathlib.Path) -> None:
    """Extract the browser-relevant files of a report archive into *dest*.

    Everything must sit under a single top-level folder, which is stripped, so
    ``<root>/a/b.png`` lands at ``dest/a/b.png``. The folder's name is not
    checked: it is the name the report was uploaded under, which a server-side
    rename (``smefit_mv``) leaves unchanged, while *dest* is named after the
    report's current name. The whole archive is validated before anything is
    written.
    """
    try:
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            paths = [_safe_member_path(m) for m in members]
            roots = {path.parts[0] for path in paths if path.parts}
            if len(roots) != 1:
                raise ReportError(
                    f"expected one top-level folder, found {sorted(roots)}"
                )
            files: list[tuple[tarfile.TarInfo, pathlib.PurePosixPath]] = []
            for member, path in zip(members, paths):
                if not member.isfile():
                    continue
                if len(path.parts) < 2:
                    raise ReportError(
                        f"tar member {member.name!r} is not inside a folder"
                    )
                rel = pathlib.PurePosixPath(*path.parts[1:])
                if rel.suffix.lower() in KEPT_SUFFIXES:
                    files.append((member, rel))
            dest.mkdir(parents=True)
            for member, rel in files:
                target = dest.joinpath(*rel.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                fileobj = tar.extractfile(member)
                if fileobj is None:  # pragma: no cover - isfile() guarantees one
                    raise ReportError(f"cannot read tar member {member.name!r}")
                with fileobj, open(target, "wb") as out:
                    shutil.copyfileobj(fileobj, out)
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise ReportError(f"cannot read archive: {exc}") from exc


def ensure_top_index(report_dir: pathlib.Path) -> None:
    """Make ``report_dir/index.html`` exist, redirecting to a nested one if needed.

    An upload only requires an ``index.html`` somewhere in the report.
    """
    top = report_dir / INDEX_FILE
    if top.exists():
        return
    candidates = sorted(
        report_dir.rglob(INDEX_FILE),
        key=lambda p: (len(p.relative_to(report_dir).parts), str(p)),
    )
    if not candidates:
        raise ReportError(f"no {INDEX_FILE} in the report")
    target = urllib.parse.quote(candidates[0].relative_to(report_dir).as_posix())
    top.write_text(
        '<!DOCTYPE html>\n<html><head><meta charset="utf-8">'
        f'<meta http-equiv="refresh" content="0; url={target}">'
        '<meta name="robots" content="noindex">'
        f'</head><body><a href="{target}">Open the report</a></body></html>\n'
    )


def _publish_report(client: Any, name: str, out: pathlib.Path) -> None:
    """Download report *name* and write its browsable copy to ``out/<name>``."""
    _check_name(name)
    remote = _remote_path("report", name)
    if not client.check(remote):
        raise ReportError(f"{remote} not found on the server")
    dest = out / name
    with tempfile.TemporaryDirectory(prefix="smefit_report_site_") as tmpdir:
        archive = pathlib.Path(tmpdir) / f"{name}.tar.gz"
        # A failed download is not a ReportError: it fails the whole build, so
        # a server outage cannot deploy a site of "unavailable" reports.
        client.download_sync(remote_path=remote, local_path=str(archive))
        try:
            extract_report(archive, dest)
            ensure_top_index(dest)
        except ReportError:
            shutil.rmtree(dest, ignore_errors=True)
            raise


# ---------------------------------------------------------------------------
# Site pages
# ---------------------------------------------------------------------------

_INDEX_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>SMEFiT reports</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 70rem;
         padding: 0 1rem; color: #222; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ text-align: left; padding: .4rem .6rem; border-bottom: 1px solid #ddd;
           vertical-align: top; }}
  th {{ background: #f4f4f4; }}
  .unavailable {{ color: #999; }}
  .note {{ color: #666; font-size: .9rem; }}
</style>
</head>
<body>
<h1>SMEFiT reports</h1>
<p class="note">{count} report(s). Mirror of the server registry; last built
from fingerprint <code>{fingerprint}</code>.</p>
<p><label>Project:
<select id="project-filter">
<option value="">All</option>
{project_options}
</select></label></p>
<table>
<thead><tr><th>Report</th><th>Date</th><th>Uploaded by</th><th>Project</th>
<th>Comment</th></tr></thead>
<tbody>
{rows}
</tbody>
</table>
<script>
document.getElementById("project-filter").addEventListener("change", function (e) {{
  var wanted = e.target.value;
  document.querySelectorAll("tbody tr").forEach(function (row) {{
    row.hidden = wanted !== "" && row.dataset.project !== wanted;
  }});
}});
</script>
</body>
</html>
"""


# The link is absolute: this page is served at whatever address was asked for.
_NOT_FOUND_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Report not found - SMEFiT reports</title>
</head>
<body style="font-family: system-ui, sans-serif; margin: 2rem">
<h1>Report not found</h1>
<p>It may have been renamed or removed, or not be published yet.</p>
<p><a href="/">See all reports</a></p>
</body>
</html>
"""


def _cell(value: Any) -> str:
    return html.escape(str(value)) if value not in (None, "") else ""


def render_index(reports: list[Report], digest: str) -> str:
    """The landing page: every registry entry, newest first."""
    ordered = sorted(reports, key=lambda r: (r.created_at, r.name), reverse=True)
    rows = []
    for report in ordered:
        if report.available:
            href = urllib.parse.quote(report.name) + "/"
            name_cell = f'<a href="{href}">{html.escape(report.name)}</a>'
            row_class = ""
        else:
            name_cell = (
                f"{html.escape(report.name)} "
                f'<span title="{_cell(report.error)}">(unavailable)</span>'
            )
            row_class = ' class="unavailable"'
        project = report.meta.get("project") or ""
        rows.append(
            f'<tr{row_class} data-project="{html.escape(str(project), quote=True)}">'
            f"<td>{name_cell}</td>"
            f"<td>{_cell(report.created_at[:10])}</td>"
            f"<td>{_cell(report.meta.get('uploaded_by'))}</td>"
            f"<td>{_cell(project)}</td>"
            f"<td>{_cell(report.meta.get('comment'))}</td></tr>"
        )
    projects = sorted(
        {str(r.meta["project"]) for r in reports if r.meta.get("project")}
    )
    options = "\n".join(
        f'<option value="{html.escape(p, quote=True)}">{html.escape(p)}</option>'
        for p in projects
    )
    return _INDEX_TEMPLATE.format(
        count=len(reports),
        fingerprint=digest[:12],
        project_options=options,
        rows="\n".join(rows),
    )


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build_site(out: pathlib.Path, server: str | None = None) -> list[Report]:
    """Build the site for *server*'s reports into *out*, which must be empty or absent.

    *server* is chosen as for every other server command: ``"public"``,
    ``"private"``, or ``None`` for the best available. Only read access is used.
    Returns every registry entry, with whether it was published.
    """
    out = pathlib.Path(out)
    if out.exists() and any(out.iterdir()):
        raise ServerError(f"Output directory {out} is not empty.")

    client = _get_client(server, need_write=False)
    entries = _registry_reports(client)
    digest = fingerprint(entries)
    out.mkdir(parents=True, exist_ok=True)

    reports: list[Report] = []
    for name, meta in entries.items():
        meta = meta if isinstance(meta, dict) else {}
        log.info("Publishing report %s ...", name)
        try:
            _publish_report(client, name, out)
        except ReportError as exc:
            log.warning("Skipping report %r: %s", name, exc)
            reports.append(Report(name, meta, available=False, error=str(exc)))
        else:
            reports.append(Report(name, meta, available=True))

    (out / INDEX_FILE).write_text(render_index(reports, digest))
    (out / NOT_FOUND_FILE).write_text(_NOT_FOUND_PAGE)
    (out / ROBOTS_FILE).write_text("User-agent: *\nDisallow: /\n")
    (out / FINGERPRINT_FILE).write_text(digest + "\n")
    published = sum(r.available for r in reports)
    log.info(
        "Site built in %s: %d/%d report(s) published.", out, published, len(reports)
    )
    return reports
