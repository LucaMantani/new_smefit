"""
Tools to upload/download resources to/from the Nikhef SURFdrive server via WebDAV.

Two server profiles are supported:
  public  – read-only credentials are bundled with the package (no setup needed).
             Team members with write access store their credentials under the
             'public' key in ~/.config/smefit/server.yaml.
  private – requires a 'private' key in ~/.config/smefit/server.yaml.

Config file format (~/.config/smefit/server.yaml):
    name: <shown in the registry next to what you upload>   # optional, else "anonymous"
    public:
      webdav_hostname: https://surfdrive.surf.nl/public.php/webdav/
      webdav_login:    <write-token>
      webdav_password: <password>
    private:
      webdav_hostname: https://surfdrive.surf.nl/public.php/webdav/
      webdav_login:    <private-token>
      webdav_password: <password>

Run 'smefit_setup_server' to create this file interactively or from a YAML template.

Resource types and their remote directories:
    fit     -> fits/
    report  -> reports/

RGE matrices (rge_matrix.pkl) are stored inside fit directories, not as
standalone resources. Use download_rge() to fetch one; the registry's has_rge flag
records which fits have one.
"""

import datetime
import json
import logging
import pathlib
import tarfile
import tempfile
from typing import Any

import yaml

log = logging.getLogger(__name__)

RESOURCE_TYPES = ["fit", "report", "misc"]
_ARCHIVABLE_TYPES = ["fit", "report"]  # resource types stored as tarballs
# Required marker files — upload is rejected if none is found anywhere in the directory
_RESOURCE_MARKERS = {
    "fit": "fit_results.json",
    "report": "index.html",
}
REGISTRY_PATH = "registry.json"
LOCAL_RESULTS_REGISTRY = "registry.json"
MISC_REGISTRY_PATH = "misc/registry_misc.json"
BIN_DIR = "bin"
BIN_REGISTRY_PATH = "bin/registry_bin.json"
BIN_REGISTRY_BACKUPS_DIR = "bin/registry_backups"
SERVERS = ["public", "private"]
RGE_FILENAME = "rge_matrix.pkl"
RUNCARD_FILENAME = "runcard.yaml"
# Standard relative path of the runcard inside a fit directory
RUNCARD_RELATIVE_PATH = pathlib.Path("input") / "runcard.yaml"
# Remote subdirectories for separately-stored fit components
RGE_MATRICES_REMOTE_DIR = "fits/rge_matrices"
RUNCARDS_REMOTE_DIR = "fits/runcards"

_REMOTE_DIRS = {
    "fit": "fits",
    "report": "reports",
    "misc": "misc",
}

CONFIG_PATH = pathlib.Path.home() / ".config" / "smefit" / "server.yaml"

# Read-only credentials for the public server — safe to bundle since they grant read access only.
_BUNDLED_PUBLIC_SERVER = {
    "webdav_hostname": "https://surfdrive.surf.nl/public.php/webdav/",
    "webdav_login": "qC9REqbfMaeTwS7",
    "webdav_password": "VHH4Po-XLE3P2MTKW*YC",
}


class ServerError(Exception):
    pass


def _load_config() -> dict:
    """Load ~/.config/smefit/server.yaml, returning an empty dict if absent."""
    if not CONFIG_PATH.exists():
        return {}
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f) or {}


def _configured_name(config: dict) -> str | None:
    """Return the user name set in the credentials file, or None.

    The top-level ``name`` is the one to set. A ``name`` under a profile is the
    older format, still honoured so that an existing file keeps its name: the
    private profile first, then the public one.
    """
    candidates = [config.get("name")]
    for server in ("private", "public"):
        profile = config.get(server)
        if isinstance(profile, dict):
            candidates.append(profile.get("name"))
    for candidate in candidates:
        if candidate and str(candidate).strip():
            return str(candidate).strip()
    return None


ANONYMOUS = "anonymous"


def user_name(config: dict | None = None) -> str:
    """Return the name recorded next to what the user uploads or deletes.

    There is one per user: the same on either server and for local uploads. It
    is the name set in the credentials file, else ``ANONYMOUS``: a name is never
    guessed, so nothing personal reaches a registry unless the user put it in
    the file. It never raises for want of a name, only if the credentials file
    cannot be read.
    """
    if config is None:
        config = _load_config()
    name = _configured_name(config)
    return name if name is not None else ANONYMOUS


def _auto_server(config: dict, need_write: bool) -> str:
    """Pick the best available server automatically.

    Private is preferred when credentials are configured. For read operations,
    falls back to the bundled public credentials so external users need no setup.
    """
    if "private" in config:
        return "private"
    if need_write:
        if "public" in config:
            return "public"
        raise ServerError(
            f"No server credentials found in {CONFIG_PATH}.\n"
            "Run 'smefit_setup_server' to configure your credentials."
        )
    return "public"


def _get_client(server: str | None, need_write: bool = False) -> Any:
    """Return an authenticated WebDAV client for *server*.

    When *server* is None the best available server is chosen automatically:
    private if credentials are configured, otherwise the bundled public
    read-only credentials (no config file required).
    """
    from webdav3.client import Client

    config = _load_config()

    if server is None:
        server = _auto_server(config, need_write)

    if server == "public" and not need_write:
        return Client(_BUNDLED_PUBLIC_SERVER)

    hint = "Run 'smefit_setup_server' to configure your credentials."

    if server == "public":
        if "public" not in config:
            raise ServerError(
                f"Write access to the public server requires a 'public:' section in {CONFIG_PATH}.\n{hint}"
            )
    elif server == "private":
        if "private" not in config:
            raise ServerError(
                f"Private server credentials not found in {CONFIG_PATH}.\n{hint}"
            )
    else:
        raise ServerError(
            f"Unknown server '{server}'. Choose from: {', '.join(SERVERS)}"
        )

    profile = config[server]
    for key in ("webdav_hostname", "webdav_login", "webdav_password"):
        if key not in profile:
            raise ServerError(f"Missing key '{key}' under '{server}:' in {CONFIG_PATH}")
    return Client(profile)


def _remote_path(resource_type: str, resource_name: str) -> str:
    """Return the remote WebDAV path for a given resource."""
    if resource_type == "misc":
        return f"misc/{resource_name}"
    return f"{_REMOTE_DIRS[resource_type]}/{resource_name}.tar.gz"


def _check_archivable_name(resource_type: str, resource_name: str) -> None:
    """Refuse a fit or report name containing ``/``; misc names are paths."""
    if resource_type in _ARCHIVABLE_TYPES and "/" in resource_name:
        raise ServerError(
            f"Invalid {resource_type} name '{resource_name}': "
            "fit and report names cannot contain '/'."
        )


def _compress(
    source: pathlib.Path,
    archive_path: pathlib.Path,
    arcname: str | None = None,
    strip_paths: set | None = None,
) -> None:
    """Compress *source* into *archive_path*, optionally stripping files by relative path."""
    log.info("Compressing %s ...", source)
    _strip = {pathlib.PurePosixPath(p) for p in (strip_paths or [])}

    def _filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        p = pathlib.PurePosixPath(tarinfo.name)
        if _strip and len(p.parts) > 1:
            rel = pathlib.PurePosixPath(*p.parts[1:])
            if rel in _strip:
                return None
        return tarinfo

    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(source, arcname=arcname or source.name, filter=_filter)


def _extract(
    archive_path: pathlib.Path,
    dest: pathlib.Path,
    root_name: str | None = None,
) -> None:
    """Extract *archive_path* into *dest*.

    An archive's top-level directory carries the name the resource was uploaded
    under, which a server-side rename (``smefit_mv``) does not change. Passing
    *root_name* extracts that directory under *root_name* instead, so the local
    copy always matches the name the resource has on the server.
    """
    log.info("Extracting to %s ...", dest)

    def _filter(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo | None:
        if root_name is not None:
            parts = pathlib.PurePosixPath(member.name).parts
            member = member.replace(
                name=str(pathlib.PurePosixPath(root_name, *parts[1:])), deep=False
            )
        return tarfile.data_filter(member, path)

    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(dest, filter=_filter)


def _ensure_remote_path(client: Any, path: str) -> None:
    """Create every directory component of *path* on the server if missing."""
    parts = pathlib.PurePosixPath(path).parts
    for i in range(1, len(parts) + 1):
        segment = str(pathlib.PurePosixPath(*parts[:i]))
        if not client.check(segment):
            client.mkdir(segment)


def _detect_has_rge(local_path: pathlib.Path) -> bool:
    """Return True if rge_matrix.pkl exists anywhere under local_path."""
    return any(local_path.rglob(RGE_FILENAME))


def _registry_backup_path(filename: str) -> str:
    """Return a unique timestamped path inside bin/registry_backups/ for *filename*."""
    ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    return f"{BIN_REGISTRY_BACKUPS_DIR}/{filename}.{ts}.bak"


def _empty_registry() -> dict:
    return {"fits": {}, "reports": {}, "projects": []}


def _read_registry(client: Any, required: bool = False) -> dict:
    """Download and parse the registry; return an empty registry if absent.

    With *required*, an absent registry raises ServerError instead.

    Migrates the old flat format {name: meta} to {"fits": {name: meta}, "reports": {}}.
    """
    if not client.check(REGISTRY_PATH):
        if required:
            raise ServerError(f"{REGISTRY_PATH} not found on the server.")
        return _empty_registry()
    with tempfile.TemporaryDirectory(prefix="smefit_registry_") as tmpdir:
        tmp = pathlib.Path(tmpdir) / "registry.json"
        client.download_sync(remote_path=REGISTRY_PATH, local_path=str(tmp))
        data = json.loads(tmp.read_text())
    if "fits" not in data and "reports" not in data:
        return {"fits": data, "reports": {}, "projects": []}
    return {**_empty_registry(), **data}


def _write_registry(client: Any, registry: dict) -> None:
    """Serialize and upload the fit registry."""
    with tempfile.TemporaryDirectory(prefix="smefit_registry_") as tmpdir:
        tmp = pathlib.Path(tmpdir) / "registry.json"
        tmp.write_text(json.dumps(registry, indent=2, sort_keys=True))
        # SURFdrive WebDAV rejects PUT-to-overwrite and DELETE on existing files.
        # Move the old file to bin/registry_backups/ (MOVE works) so the PUT
        # lands on an empty path. Timestamped name avoids overwriting the backup.
        if client.check(REGISTRY_PATH):
            _ensure_remote_path(client, BIN_REGISTRY_BACKUPS_DIR)
            client.move(
                remote_path_from=REGISTRY_PATH,
                remote_path_to=_registry_backup_path("registry.json"),
            )
        client.upload_sync(remote_path=REGISTRY_PATH, local_path=str(tmp))


def _read_local_registry(local_results_dir: pathlib.Path) -> dict:
    """Read the local registry from *local_results_dir*/registry.json."""
    path = local_results_dir / LOCAL_RESULTS_REGISTRY
    if not path.exists():
        return _empty_registry()
    data = json.loads(path.read_text())
    return {**_empty_registry(), **data}


def _write_local_registry(local_results_dir: pathlib.Path, registry: dict) -> None:
    """Write the local registry to *local_results_dir*/registry.json."""
    local_results_dir.mkdir(parents=True, exist_ok=True)
    path = local_results_dir / LOCAL_RESULTS_REGISTRY
    path.write_text(json.dumps(registry, indent=2, sort_keys=True))


def _read_misc_registry(client: Any) -> dict:
    """Download and parse misc/registry_misc.json; return {} if absent."""
    if not client.check(MISC_REGISTRY_PATH):
        return {}
    with tempfile.TemporaryDirectory(prefix="smefit_misc_reg_") as tmpdir:
        tmp = pathlib.Path(tmpdir) / "registry_misc.json"
        client.download_sync(remote_path=MISC_REGISTRY_PATH, local_path=str(tmp))
        return json.loads(tmp.read_text())


def _write_misc_registry(client: Any, registry: dict) -> None:
    """Serialize and upload misc/registry_misc.json."""
    with tempfile.TemporaryDirectory(prefix="smefit_misc_reg_") as tmpdir:
        tmp = pathlib.Path(tmpdir) / "registry_misc.json"
        tmp.write_text(json.dumps(registry, indent=2, sort_keys=True))
        if client.check(MISC_REGISTRY_PATH):
            _ensure_remote_path(client, BIN_REGISTRY_BACKUPS_DIR)
            client.move(
                remote_path_from=MISC_REGISTRY_PATH,
                remote_path_to=_registry_backup_path("registry_misc.json"),
            )
        client.upload_sync(remote_path=MISC_REGISTRY_PATH, local_path=str(tmp))


def _read_bin_registry(client: Any) -> dict:
    """Download and parse bin/registry_bin.json; return {} if absent."""
    if not client.check(BIN_REGISTRY_PATH):
        return {}
    with tempfile.TemporaryDirectory(prefix="smefit_bin_reg_") as tmpdir:
        tmp = pathlib.Path(tmpdir) / "registry_bin.json"
        client.download_sync(remote_path=BIN_REGISTRY_PATH, local_path=str(tmp))
        return json.loads(tmp.read_text())


def _write_bin_registry(client: Any, registry: dict) -> None:
    """Serialize and upload bin/registry_bin.json."""
    _ensure_remote_path(client, BIN_DIR)
    with tempfile.TemporaryDirectory(prefix="smefit_bin_reg_") as tmpdir:
        tmp = pathlib.Path(tmpdir) / "registry_bin.json"
        tmp.write_text(json.dumps(registry, indent=2, sort_keys=True))
        if client.check(BIN_REGISTRY_PATH):
            _ensure_remote_path(client, BIN_REGISTRY_BACKUPS_DIR)
            client.move(
                remote_path_from=BIN_REGISTRY_PATH,
                remote_path_to=_registry_backup_path("registry_bin.json"),
            )
        client.upload_sync(remote_path=BIN_REGISTRY_PATH, local_path=str(tmp))


def _list_resource_names(client: Any, resource_type: str) -> list[str]:
    """Return all resource names of *resource_type* from the remote directory."""
    remote_dir = _REMOTE_DIRS[resource_type]
    if not client.check(remote_dir):
        return []
    names = []
    for e in client.list(remote_dir):
        e = e.rstrip("/")
        if e in (remote_dir, ""):
            continue
        if resource_type in _ARCHIVABLE_TYPES:
            # Only include actual archives; subdirectories (e.g. rge_matrices/) are skipped
            if not e.endswith(".tar.gz"):
                continue
            e = e[: -len(".tar.gz")]
        elif resource_type == "misc" and e == "registry_misc.json":
            continue
        names.append(e)
    return names


def download_rge(
    fit_name: str,
    local_path: pathlib.Path | None = None,
    server: str | None = None,
) -> pathlib.Path:
    """Download rge_matrix.pkl from *fit_name* on the server.

    Tries the dedicated rge_matrices/ directory first (fast). Falls back to
    extracting from the fit archive for fits uploaded before this structure existed.
    Returns the path to the saved file.
    """
    client = _get_client(server, need_write=False)

    if local_path is None:
        local_path = pathlib.Path.cwd()
    local_path = pathlib.Path(local_path)
    local_path.mkdir(parents=True, exist_ok=True)
    dest = local_path / RGE_FILENAME

    # Fast path: dedicated subdir
    rge_remote = f"{RGE_MATRICES_REMOTE_DIR}/{fit_name}.pkl"
    if client.check(rge_remote):
        log.info("Downloading rge_matrix for '%s' ...", fit_name)
        client.download_sync(remote_path=rge_remote, local_path=str(dest))
        log.info("Download complete: %s", dest)
        return dest

    # Fallback: extract from fit archive (legacy fits)
    archive_remote = _remote_path("fit", fit_name)
    if not client.check(archive_remote):
        raise ServerError(f"Fit '{fit_name}' not found on server.")
    log.info("Downloading fit archive for '%s' (legacy) ...", fit_name)
    with tempfile.TemporaryDirectory(prefix="smefit_rge_dl_") as tmpdir:
        archive = pathlib.Path(tmpdir) / f"{fit_name}.tar.gz"
        client.download_sync(remote_path=archive_remote, local_path=str(archive))
        with tarfile.open(archive, "r:gz") as tar:
            rge_member = next(
                (
                    m
                    for m in tar.getmembers()
                    if pathlib.Path(m.name).name == RGE_FILENAME
                ),
                None,
            )
            if rge_member is None:
                raise ServerError(
                    f"Fit '{fit_name}' does not contain a {RGE_FILENAME} file."
                )
            extracted = tar.extractfile(rge_member)
            assert extracted is not None
            dest.write_bytes(extracted.read())
    log.info("Download complete: %s", dest)
    return dest


def rename(
    resource_type: str,
    old_name: str,
    new_name: str | None = None,
    server: str | None = None,
    comment: str | None = None,
) -> None:
    """Rename a resource and/or update its comment on the server."""
    if resource_type not in RESOURCE_TYPES:
        raise ServerError(
            f"Unknown resource type '{resource_type}'. "
            f"Choose from: {', '.join(RESOURCE_TYPES)}"
        )
    if new_name is None and comment is None:
        raise ServerError("Provide a new name, a --comment, or both.")
    if new_name is not None:
        _check_archivable_name(resource_type, new_name)
    client = _get_client(server, need_write=True)
    if new_name is not None and new_name != old_name:
        old_remote = _remote_path(resource_type, old_name)
        new_remote = _remote_path(resource_type, new_name)
        if not client.check(old_remote):
            raise ServerError(f"Resource '{old_name}' not found on server.")
        if client.check(new_remote):
            raise ServerError(
                f"'{new_name}' already exists on server. Choose a different name."
            )
        if resource_type == "misc":
            _ensure_remote_path(client, str(pathlib.PurePosixPath(new_remote).parent))
        client.move(remote_path_from=old_remote, remote_path_to=new_remote)
        log.info("Renamed '%s' -> '%s'.", old_name, new_name)
        if resource_type == "fit":
            for old_sub, new_sub in [
                (
                    f"{RGE_MATRICES_REMOTE_DIR}/{old_name}.pkl",
                    f"{RGE_MATRICES_REMOTE_DIR}/{new_name}.pkl",
                ),
                (
                    f"{RUNCARDS_REMOTE_DIR}/{old_name}.yaml",
                    f"{RUNCARDS_REMOTE_DIR}/{new_name}.yaml",
                ),
            ]:
                if client.check(old_sub):
                    client.move(remote_path_from=old_sub, remote_path_to=new_sub)
    else:
        new_name = old_name
        old_remote = _remote_path(resource_type, old_name)
        if not client.check(old_remote):
            raise ServerError(f"Resource '{old_name}' not found on server.")

    if resource_type in _ARCHIVABLE_TYPES:
        registry = _read_registry(client)
        section = registry[f"{resource_type}s"]
        if old_name in section:
            entry = section.pop(old_name)
            if comment is not None:
                entry["comment"] = comment
                log.info("Updated comment for '%s'.", new_name)
            section[new_name] = entry
            _write_registry(client, registry)
    elif resource_type == "misc":
        misc_reg = _read_misc_registry(client)
        if old_name in misc_reg:
            entry = misc_reg.pop(old_name)
            if comment is not None:
                entry["comment"] = comment
                log.info("Updated comment for '%s'.", new_name)
            misc_reg[new_name] = entry
            _write_misc_registry(client, misc_reg)


def delete(
    resource_type: str,
    resource_name: str,
    server: str | None = None,
) -> None:
    """Delete a resource from the server."""
    if resource_type not in RESOURCE_TYPES:
        raise ServerError(
            f"Unknown resource type '{resource_type}'. "
            f"Choose from: {', '.join(RESOURCE_TYPES)}"
        )
    client = _get_client(server, need_write=True)
    remote = _remote_path(resource_type, resource_name)
    if not client.check(remote):
        raise ServerError(f"Resource '{resource_name}' not found on server.")
    client.clean(remote)
    log.info("Deleted '%s'.", resource_name)
    if resource_type == "fit":
        for sub in [
            f"{RGE_MATRICES_REMOTE_DIR}/{resource_name}.pkl",
            f"{RUNCARDS_REMOTE_DIR}/{resource_name}.yaml",
        ]:
            if client.check(sub):
                client.clean(sub)
    if resource_type in _ARCHIVABLE_TYPES:
        registry = _read_registry(client)
        section = registry[f"{resource_type}s"]
        if resource_name in section:
            del section[resource_name]
            _write_registry(client, registry)
    elif resource_type == "misc":
        misc_reg = _read_misc_registry(client)
        if resource_name in misc_reg:
            del misc_reg[resource_name]
            _write_misc_registry(client, misc_reg)


def trash(
    resource_type: str,
    resource_name: str,
    server: str | None = None,
    message: str | None = None,
) -> None:
    """Move a resource into bin/ on the server instead of permanently deleting it.

    Records the deletion in bin/registry_bin.json with the timestamp, deleter
    name, optional comment, and a snapshot of the original registry entry.
    """
    if resource_type not in RESOURCE_TYPES:
        raise ServerError(
            f"Unknown resource type '{resource_type}'. "
            f"Choose from: {', '.join(RESOURCE_TYPES)}"
        )
    deleter_name = user_name()
    client = _get_client(server, need_write=True)

    remote = _remote_path(resource_type, resource_name)
    if not client.check(remote):
        raise ServerError(f"Resource '{resource_name}' not found on server.")

    # Snapshot original registry entry before removing it.
    registry: dict = {}
    misc_reg: dict = {}
    original_meta: dict = {}
    if resource_type in _ARCHIVABLE_TYPES:
        registry = _read_registry(client)
        original_meta = registry.get(f"{resource_type}s", {}).get(resource_name, {})
    elif resource_type == "misc":
        misc_reg = _read_misc_registry(client)
        original_meta = misc_reg.get(resource_name, {})

    bin_remote = f"{BIN_DIR}/{remote}"
    _ensure_remote_path(client, str(pathlib.PurePosixPath(bin_remote).parent))
    client.move(remote_path_from=remote, remote_path_to=bin_remote)
    log.info("Moved '%s' to bin.", resource_name)

    if resource_type == "fit":
        for sub in [
            f"{RGE_MATRICES_REMOTE_DIR}/{resource_name}.pkl",
            f"{RUNCARDS_REMOTE_DIR}/{resource_name}.yaml",
        ]:
            if client.check(sub):
                bin_sub = f"{BIN_DIR}/{sub}"
                _ensure_remote_path(client, str(pathlib.PurePosixPath(bin_sub).parent))
                client.move(remote_path_from=sub, remote_path_to=bin_sub)

    # Remove from main registry.
    if resource_type in _ARCHIVABLE_TYPES:
        section = registry.get(f"{resource_type}s", {})
        if resource_name in section:
            del section[resource_name]
            _write_registry(client, registry)
    elif resource_type == "misc":
        if resource_name in misc_reg:
            del misc_reg[resource_name]
            _write_misc_registry(client, misc_reg)

    # Write bin registry entry.
    bin_reg = _read_bin_registry(client)
    entry: dict = {
        "deleted_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "deleted_by": deleter_name,
        "resource_type": resource_type,
        "resource_name": resource_name,
        "original_meta": original_meta,
    }
    if message:
        entry["comment"] = message
    bin_reg[f"{resource_type}/{resource_name}"] = entry
    _write_bin_registry(client, bin_reg)


def restore(
    resource_type: str,
    resource_name: str,
    server: str | None = None,
) -> None:
    """Move a resource from bin/ back to its original location.

    Restores the original registry entry and removes the bin registry record.
    Raises ServerError if the resource is not in the bin or if the original
    location is already occupied.
    """
    if resource_type not in RESOURCE_TYPES:
        raise ServerError(
            f"Unknown resource type '{resource_type}'. "
            f"Choose from: {', '.join(RESOURCE_TYPES)}"
        )
    client = _get_client(server, need_write=True)

    key = f"{resource_type}/{resource_name}"
    bin_reg = _read_bin_registry(client)
    if key not in bin_reg:
        raise ServerError(
            f"'{resource_name}' (type: {resource_type}) is not in the bin."
        )
    entry = bin_reg[key]

    remote = _remote_path(resource_type, resource_name)
    bin_remote = f"{BIN_DIR}/{remote}"

    if not client.check(bin_remote):
        raise ServerError(
            f"Binned file not found at '{bin_remote}'. "
            "The bin registry may be out of sync — run 'smefit_server sync'."
        )
    if client.check(remote):
        raise ServerError(
            f"'{resource_name}' already exists at its original location. "
            "Rename or remove it before restoring."
        )

    _ensure_remote_path(client, str(pathlib.PurePosixPath(remote).parent))
    client.move(remote_path_from=bin_remote, remote_path_to=remote)
    log.info("Restored '%s' to %s.", resource_name, remote)

    if resource_type == "fit":
        for bin_sub, sub in [
            (
                f"{BIN_DIR}/{RGE_MATRICES_REMOTE_DIR}/{resource_name}.pkl",
                f"{RGE_MATRICES_REMOTE_DIR}/{resource_name}.pkl",
            ),
            (
                f"{BIN_DIR}/{RUNCARDS_REMOTE_DIR}/{resource_name}.yaml",
                f"{RUNCARDS_REMOTE_DIR}/{resource_name}.yaml",
            ),
        ]:
            if client.check(bin_sub):
                _ensure_remote_path(client, str(pathlib.PurePosixPath(sub).parent))
                client.move(remote_path_from=bin_sub, remote_path_to=sub)

    original_meta = entry.get("original_meta", {})
    if resource_type in _ARCHIVABLE_TYPES:
        registry = _read_registry(client)
        registry[f"{resource_type}s"][resource_name] = original_meta
        _write_registry(client, registry)
    elif resource_type == "misc":
        misc_reg = _read_misc_registry(client)
        misc_reg[resource_name] = original_meta
        _write_misc_registry(client, misc_reg)

    del bin_reg[key]
    _write_bin_registry(client, bin_reg)
    log.info("Registry restored.")


class Uploader:
    """Upload resources to a server. Requires write credentials in the config file."""

    def __init__(self, server: str | None = None):
        if server is not None and server not in SERVERS:
            raise ServerError(
                f"Unknown server '{server}'. Choose from: {', '.join(SERVERS)}"
            )
        config = _load_config()
        resolved_server = (
            server if server is not None else _auto_server(config, need_write=True)
        )
        self._client = _get_client(server, need_write=True)
        self._server = resolved_server
        self._uploader_name = user_name(config)

    def _ensure_remote_dir(self, resource_type: str) -> None:
        remote_dir = _REMOTE_DIRS[resource_type]
        if not self._client.check(remote_dir):
            self._client.mkdir(remote_dir)

    def _ensure_dir(self, path: str) -> None:
        if not self._client.check(path):
            self._client.mkdir(path)

    def _check_remote_exists(self, resource_type: str, resource_name: str) -> bool:
        return self._client.check(_remote_path(resource_type, resource_name))

    def _move_aside(self, remote: str) -> None:
        """Move an existing remote file into bin/ before a force re-upload.

        SURFdrive WebDAV rejects PUT-to-overwrite; MOVE is the only way to vacate
        an existing path. Timestamped name avoids colliding with a previous backup.
        """
        if self._client.check(remote):
            ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
            bak = f"{BIN_DIR}/{remote}.{ts}.bak"
            _ensure_remote_path(self._client, str(pathlib.PurePosixPath(bak).parent))
            self._client.move(remote_path_from=remote, remote_path_to=bak)

    def upload(
        self,
        resource_type: str,
        resource_name: str,
        local_path: pathlib.Path | None = None,
        force: bool = False,
        message: str | None = None,
        project: str | None = None,
    ) -> None:
        """Upload *resource_name* of *resource_type* from *local_path*.

        For fits, rge_matrix.pkl and input/runcard.yaml are extracted from the
        archive and stored separately under fits/rge_matrices/ and fits/runcards/.
        They are transparently re-injected on download.

        For misc, *resource_name* is the full path inside misc/ on the server
        (e.g. 'results/run1/output.pkl'). Intermediate directories are created
        automatically. *local_path* defaults to the basename of *resource_name*.
        """
        resource_name = resource_name.rstrip("/\\")

        if resource_type not in RESOURCE_TYPES:
            raise ServerError(
                f"Unknown resource type '{resource_type}'. "
                f"Choose from: {', '.join(RESOURCE_TYPES)}"
            )

        if resource_type == "misc":
            if local_path is None:
                local_path = pathlib.Path(pathlib.Path(resource_name).name)
            else:
                local_path = pathlib.Path(local_path)
            if not local_path.exists():
                raise ServerError(f"Local path does not exist: {local_path}")
            remote = _remote_path("misc", resource_name)
            if not force and self._client.check(remote):
                raise ServerError(
                    f"'misc/{resource_name}' already exists on the {self._server} server. "
                    "Use --force to overwrite."
                )
            _ensure_remote_path(self._client, str(pathlib.PurePosixPath(remote).parent))
            if force:
                self._move_aside(remote)
            log.info("Uploading %s -> %s ...", local_path, remote)
            self._client.upload_sync(remote_path=remote, local_path=str(local_path))
            log.info("Upload complete.")
            misc_reg = _read_misc_registry(self._client)
            entry: dict[str, Any] = {
                "uploaded_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "uploaded_by": self._uploader_name,
            }
            if message:
                entry["comment"] = message
            if project:
                entry["project"] = project
            misc_reg[resource_name] = entry
            _write_misc_registry(self._client, misc_reg)
            log.info("To download: smefit_get misc %s", resource_name)
            return

        if local_path is None:
            local_path = pathlib.Path.cwd() / resource_name
            resource_name = pathlib.Path(resource_name).name
        local_path = pathlib.Path(local_path)
        _check_archivable_name(resource_type, resource_name)

        if not local_path.exists():
            raise ServerError(f"Local path does not exist: {local_path}")

        if resource_type in _RESOURCE_MARKERS:
            marker = _RESOURCE_MARKERS[resource_type]
            if not any(local_path.rglob(marker)):
                raise ServerError(
                    f"'{local_path.name}' does not look like a valid {resource_type}: "
                    f"no {marker} found."
                )

        self._ensure_remote_dir(resource_type)

        remote = _remote_path(resource_type, resource_name)
        if not force and self._check_remote_exists(resource_type, resource_name):
            raise ServerError(
                f"'{resource_name}' already exists on the {self._server} server. "
                "Use --force to overwrite."
            )

        # For fits: locate files to store separately and strip from archive
        strip_paths = set()
        rge_local = None
        rge_rel = None
        runcard_local = None
        if resource_type == "fit":
            rge_found = next(local_path.rglob(RGE_FILENAME), None)
            if rge_found:
                rge_local = rge_found
                rge_rel = rge_found.relative_to(local_path)
                strip_paths.add(pathlib.PurePosixPath(rge_rel))
            runcard_candidate = local_path / RUNCARD_RELATIVE_PATH
            if runcard_candidate.exists():
                runcard_local = runcard_candidate
                strip_paths.add(pathlib.PurePosixPath(RUNCARD_RELATIVE_PATH))

        with tempfile.TemporaryDirectory(prefix="smefit_upload_") as tmpdir:
            archive = pathlib.Path(tmpdir) / f"{resource_name}.tar.gz"
            _compress(
                local_path, archive, arcname=resource_name, strip_paths=strip_paths
            )
            if force:
                self._move_aside(remote)
            log.info("Uploading %s -> %s ...", archive.name, remote)
            self._client.upload_sync(remote_path=remote, local_path=str(archive))
        log.info("Upload complete.")

        if rge_local:
            self._ensure_dir(RGE_MATRICES_REMOTE_DIR)
            rge_remote = f"{RGE_MATRICES_REMOTE_DIR}/{resource_name}.pkl"
            if force:
                self._move_aside(rge_remote)
            log.info("Uploading rge_matrix -> %s ...", rge_remote)
            self._client.upload_sync(remote_path=rge_remote, local_path=str(rge_local))

        if runcard_local:
            self._ensure_dir(RUNCARDS_REMOTE_DIR)
            runcard_remote = f"{RUNCARDS_REMOTE_DIR}/{resource_name}.yaml"
            if force:
                self._move_aside(runcard_remote)
            log.info("Uploading runcard -> %s ...", runcard_remote)
            self._client.upload_sync(
                remote_path=runcard_remote, local_path=str(runcard_local)
            )

        registry = _read_registry(self._client)
        entry = {
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "uploaded_by": self._uploader_name,
        }
        if resource_type == "fit":
            entry["has_rge"] = rge_local is not None
            entry["rge_path"] = str(rge_rel) if rge_rel else None
            entry["runcard_path"] = (
                str(RUNCARD_RELATIVE_PATH) if runcard_local else None
            )
        if message:
            entry["comment"] = message
        if project:
            entry["project"] = project
        registry[f"{resource_type}s"][resource_name] = entry
        _write_registry(self._client, registry)
        log.info("Registry updated.")
        log.info("To download: smefit_get %s %s", resource_type, resource_name)
        if resource_type == "report":
            log.info("To view locally: view_report %s", resource_name)


class Downloader:
    """Download resources from a server. Uses bundled credentials for the public server."""

    def __init__(self, server: str | None = None):
        if server is not None and server not in SERVERS:
            raise ServerError(
                f"Unknown server '{server}'. Choose from: {', '.join(SERVERS)}"
            )
        self._client = _get_client(server, need_write=False)
        self._server = server or "auto"

    def get_registry(self) -> dict:
        """Return the fit/report registry from the server, or {} if absent."""
        return _read_registry(self._client)

    def get_misc_registry(self) -> dict:
        """Return the misc registry from the server, or {} if absent."""
        return _read_misc_registry(self._client)

    def get_bin_registry(self) -> dict:
        """Return the bin registry from the server, or {} if absent."""
        return _read_bin_registry(self._client)

    def list_resources(self, resource_type: str) -> list[str]:
        """Return names of available resources of *resource_type* on the server."""
        if resource_type not in RESOURCE_TYPES:
            raise ServerError(
                f"Unknown resource type '{resource_type}'. "
                f"Choose from: {', '.join(RESOURCE_TYPES)}"
            )
        remote_dir = _REMOTE_DIRS[resource_type]
        if not self._client.check(remote_dir):
            return []
        names = []
        for e in self._client.list(remote_dir):
            e = e.rstrip("/")
            if e in (remote_dir, ""):
                continue
            if resource_type in _ARCHIVABLE_TYPES:
                if not e.endswith(".tar.gz"):
                    continue
                e = e[: -len(".tar.gz")]
            elif resource_type == "misc" and e == "registry_misc.json":
                continue
            names.append(e)
        return names

    def update_local_registry(
        self,
        resource_type: str,
        resource_name: str,
        local_results_dir: pathlib.Path,
    ) -> None:
        """Mirror the server registry entry for *resource_name* into the local registry.

        Only operates on archivable types (fit, report); silently skips others.
        """
        if resource_type not in _ARCHIVABLE_TYPES:
            return
        registry = _read_registry(self._client)
        meta = registry.get(f"{resource_type}s", {}).get(resource_name, {})
        local_reg = _read_local_registry(local_results_dir)
        local_reg.setdefault(f"{resource_type}s", {})[resource_name] = meta
        _write_local_registry(local_results_dir, local_reg)
        log.info(
            "Local registry updated: %s",
            local_results_dir / LOCAL_RESULTS_REGISTRY,
        )

    def download(
        self,
        resource_type: str,
        resource_name: str,
        local_path: pathlib.Path | None = None,
    ) -> pathlib.Path:
        """Download *resource_name* of *resource_type* to *local_path*.

        For misc, *resource_name* is the full path inside misc/ on the server.
        The file is saved under its basename in *local_path*.
        Returns the path to the downloaded resource.
        """
        if resource_type not in RESOURCE_TYPES:
            raise ServerError(
                f"Unknown resource type '{resource_type}'. "
                f"Choose from: {', '.join(RESOURCE_TYPES)}"
            )

        if resource_type == "misc":
            remote = _remote_path("misc", resource_name)
            if not self._client.check(remote):
                raise ServerError(
                    f"misc/{resource_name} not found on the {self._server} server."
                )
            if local_path is None:
                local_path = pathlib.Path.cwd()
            local_path = pathlib.Path(local_path)
            local_path.mkdir(parents=True, exist_ok=True)
            dest = local_path / pathlib.Path(resource_name).name
            log.info("Downloading %s ...", remote)
            self._client.download_sync(remote_path=remote, local_path=str(dest))
            log.info("Download complete: %s", dest)
            return dest

        if local_path is None:
            local_path = pathlib.Path.cwd()
        local_path = pathlib.Path(local_path)
        local_path.mkdir(parents=True, exist_ok=True)

        remote = _remote_path(resource_type, resource_name)
        if not self._client.check(remote):
            raise ServerError(
                f"Resource '{resource_name}' (type: {resource_type}) "
                f"not found on the {self._server} server."
            )

        with tempfile.TemporaryDirectory(prefix="smefit_download_") as tmpdir:
            archive = pathlib.Path(tmpdir) / f"{resource_name}.tar.gz"
            log.info("Downloading %s ...", remote)
            self._client.download_sync(remote_path=remote, local_path=str(archive))
            _extract(archive, local_path, root_name=resource_name)

        if resource_type == "fit":
            self._inject_fit_files(resource_name, local_path)

        dest = local_path / resource_name
        log.info("Download complete: %s", dest)
        return dest

    def _inject_fit_files(self, fit_name: str, local_path: pathlib.Path) -> None:
        """Re-inject rge_matrix and runcard into the extracted fit directory."""
        registry = _read_registry(self._client)
        fit_meta = registry.get("fits", {}).get(fit_name, {})
        fit_dir = local_path / fit_name

        rge_remote = f"{RGE_MATRICES_REMOTE_DIR}/{fit_name}.pkl"
        if self._client.check(rge_remote):
            rge_rel = fit_meta.get("rge_path") or RGE_FILENAME
            dest = fit_dir / rge_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            log.info("Downloading rge_matrix ...")
            self._client.download_sync(remote_path=rge_remote, local_path=str(dest))

        runcard_remote = f"{RUNCARDS_REMOTE_DIR}/{fit_name}.yaml"
        if self._client.check(runcard_remote):
            runcard_rel = fit_meta.get("runcard_path") or str(RUNCARD_RELATIVE_PATH)
            dest = fit_dir / runcard_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            log.info("Downloading runcard ...")
            self._client.download_sync(remote_path=runcard_remote, local_path=str(dest))


def mkdir_misc(path: str, server: str | None = None) -> None:
    """Create a directory (and all parents) under misc/ on the server."""
    client = _get_client(server, need_write=True)
    full_path = f"misc/{path.strip('/')}"
    _ensure_remote_path(client, full_path)
    log.info("Created misc/%s.", path.strip("/"))


def download_and_view_report(
    report_name: str,
    local_path: pathlib.Path | None = None,
    server: str | None = None,
) -> None:
    """Download *report_name* if not already present, then open index.html in the browser."""
    import webbrowser

    if local_path is None:
        local_path = pathlib.Path.cwd()
    local_path = pathlib.Path(local_path)
    report_dir = local_path / report_name
    index = report_dir / "index.html"

    if not report_dir.exists():
        downloader = Downloader(server=server)
        downloader.download("report", report_name, local_path)
    else:
        log.info("Report already present at %s, skipping download.", report_dir)

    if not index.exists():
        raise ServerError(f"No index.html found in {report_dir}.")

    url = index.resolve().as_uri()
    log.info("Opening %s in browser.", url)
    webbrowser.open(url)


def sync_registry(server: str | None = None) -> dict:
    """Rebuild the registry by inspecting all resources on the server.

    For fits, archives are downloaded to re-detect has_rge.
    For reports, only names are listed (no archive inspection needed).
    Every entry starts from its old registry entry, so its metadata (comment,
    project, ...) survives; only has_rge is re-derived. The project list is
    kept. Resources no longer on the server are dropped.
    Returns the new registry dict.
    """
    client = _get_client(server, need_write=True)
    old_registry = _read_registry(client)
    now = datetime.datetime.now().isoformat(timespec="seconds")
    registry = _empty_registry()
    registry["projects"] = old_registry["projects"]

    for fit_name in _list_resource_names(client, "fit"):
        try:
            rge_remote = f"{RGE_MATRICES_REMOTE_DIR}/{fit_name}.pkl"
            if client.check(rge_remote):
                log.info("Checking %s (new structure) ...", fit_name)
                has_rge = True
            else:
                log.info("Inspecting archive for %s (legacy) ...", fit_name)
                with tempfile.TemporaryDirectory(prefix="smefit_sync_") as tmpdir:
                    archive = pathlib.Path(tmpdir) / f"{fit_name}.tar.gz"
                    client.download_sync(
                        remote_path=_remote_path("fit", fit_name),
                        local_path=str(archive),
                    )
                    with tarfile.open(archive, "r:gz") as tar:
                        has_rge = any(
                            pathlib.Path(m.name).name == RGE_FILENAME
                            for m in tar.getmembers()
                        )
            old = old_registry["fits"].get(fit_name, {})
            registry["fits"][fit_name] = {
                "created_at": now,
                "rge_path": None,
                "runcard_path": None,
                "uploaded_by": None,
                **old,
                "has_rge": has_rge,
            }
        except Exception as exc:
            log.warning("Skipping fit '%s': %s", fit_name, exc)

    for report_name in _list_resource_names(client, "report"):
        try:
            log.info("Registering report %s ...", report_name)
            old = old_registry["reports"].get(report_name, {})
            registry["reports"][report_name] = {
                "created_at": now,
                "uploaded_by": None,
                **old,
            }
        except Exception as exc:
            log.warning("Skipping report '%s': %s", report_name, exc)

    _write_registry(client, registry)
    log.info(
        "Registry synced: %d fit(s), %d report(s).",
        len(registry["fits"]),
        len(registry["reports"]),
    )
    return registry


# ---------------------------------------------------------------------------
# Project management
# ---------------------------------------------------------------------------


def list_projects(server: str | None = None) -> list:
    """Return the list of project names from the registry."""
    client = _get_client(server, need_write=False)
    registry = _read_registry(client)
    return sorted(registry.get("projects", []))


def add_project(project_name: str, server: str | None = None) -> None:
    """Add *project_name* to the project list in the registry."""
    client = _get_client(server, need_write=True)
    registry = _read_registry(client)
    projects = registry.setdefault("projects", [])
    if project_name in projects:
        raise ServerError(f"Project '{project_name}' already exists.")
    projects.append(project_name)
    registry["projects"] = sorted(projects)
    _write_registry(client, registry)
    log.info("Added project '%s'.", project_name)


def rename_project(old_name: str, new_name: str, server: str | None = None) -> None:
    """Rename a project in the registry and update all resources that reference it."""
    client = _get_client(server, need_write=True)
    registry = _read_registry(client)
    projects = registry.setdefault("projects", [])
    if old_name not in projects:
        raise ServerError(f"Project '{old_name}' not found.")
    if new_name in projects:
        raise ServerError(f"Project '{new_name}' already exists.")
    projects[projects.index(old_name)] = new_name
    registry["projects"] = sorted(projects)
    for section in ("fits", "reports"):
        for meta in registry.get(section, {}).values():
            if meta.get("project") == old_name:
                meta["project"] = new_name
    _write_registry(client, registry)
    log.info("Renamed project '%s' -> '%s'.", old_name, new_name)


def remove_project(project_name: str, server: str | None = None) -> None:
    """Remove *project_name* from the project list.

    Resources that referenced the removed project retain their metadata but the
    project label will no longer appear in the valid project list.
    """
    client = _get_client(server, need_write=True)
    registry = _read_registry(client)
    projects = registry.setdefault("projects", [])
    if project_name not in projects:
        raise ServerError(f"Project '{project_name}' not found.")
    projects.remove(project_name)
    registry["projects"] = sorted(projects)
    _write_registry(client, registry)
    log.info("Removed project '%s'.", project_name)


def get_free_space(server: str | None = None) -> int:
    """Return the free space on *server* in bytes."""
    client = _get_client(server, need_write=False)
    return client.free()


# ---------------------------------------------------------------------------
# Local project management
# ---------------------------------------------------------------------------


def list_local_projects(local_results_dir: pathlib.Path) -> list:
    """Return the sorted project list from the local registry."""
    return sorted(_read_local_registry(local_results_dir).get("projects", []))


def add_local_project(project_name: str, local_results_dir: pathlib.Path) -> None:
    """Add *project_name* to the local registry's project list."""
    reg = _read_local_registry(local_results_dir)
    projects = reg.setdefault("projects", [])
    if project_name in projects:
        raise ServerError(f"Project '{project_name}' already exists.")
    projects.append(project_name)
    reg["projects"] = sorted(projects)
    _write_local_registry(local_results_dir, reg)
    log.info("Added project '%s'.", project_name)


def rename_local_project(
    old_name: str, new_name: str, local_results_dir: pathlib.Path
) -> None:
    """Rename a project in the local registry and update all resources that reference it."""
    reg = _read_local_registry(local_results_dir)
    projects = reg.setdefault("projects", [])
    if old_name not in projects:
        raise ServerError(f"Project '{old_name}' not found.")
    if new_name in projects:
        raise ServerError(f"Project '{new_name}' already exists.")
    projects[projects.index(old_name)] = new_name
    reg["projects"] = sorted(projects)
    for section in ("fits", "reports"):
        for meta in reg.get(section, {}).values():
            if meta.get("project") == old_name:
                meta["project"] = new_name
    _write_local_registry(local_results_dir, reg)
    log.info("Renamed project '%s' -> '%s'.", old_name, new_name)


def remove_local_project(project_name: str, local_results_dir: pathlib.Path) -> None:
    """Remove *project_name* from the local registry's project list."""
    reg = _read_local_registry(local_results_dir)
    projects = reg.setdefault("projects", [])
    if project_name not in projects:
        raise ServerError(f"Project '{project_name}' not found.")
    projects.remove(project_name)
    reg["projects"] = sorted(projects)
    _write_local_registry(local_results_dir, reg)
    log.info("Removed project '%s'.", project_name)
