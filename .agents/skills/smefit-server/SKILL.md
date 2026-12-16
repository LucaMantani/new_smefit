---
name: smefit-server
description: Use this skill when working on the SMEFiT server infrastructure — adding new CLI commands, new metadata fields, new resource types, changing how the bin/trash/delete flow works, or extending the registry. Also use when debugging upload/download/rename/move operations or WebDAV client interactions.
---

# SMEFiT Server Implementation Guide

## Key files

- `smefit/server_utils.py` — all server logic: WebDAV client, registry read/write, upload/download/rename/trash
- `smefit/scripts/smefit_rm.py` — calls `trash()` (moves to `bin/`, removes from registry)
- `smefit/scripts/smefit_mv.py` — calls `rename()`
- `smefit/scripts/smefit_upload.py` — calls `Uploader.upload()`
- `smefit/scripts/smefit_get.py` — calls `Downloader.download()`
- `smefit/scripts/smefit_ls.py` — displays registry via `_fit_rows` / `_report_rows`
- `smefit/scripts/smefit_server.py` — server admin: credentials setup, storage check, sync registry, tutorial
- `smefit/scripts/smefit_manage_project.py` — project list CRUD via `add_project` / `rename_project` / `remove_project`
- `smefit/report_site.py` — builds the static report website (`build_site`, `registry_fingerprint`); see "Report website" below
- `smefit/scripts/smefit_report_website.py` — CLI for `report_site.py`
- `SERVER.md` — user-facing documentation

## CLI commands (entry points in `pyproject.toml`)

| Command | Description |
|---|---|
| `smefit_ls` | List fits/reports/rge/misc from the registry |
| `smefit_upload` | Upload a resource; prompts for comment then project |
| `smefit_get` | Download a resource |
| `smefit_mv` | Rename a resource |
| `smefit_rm` | Move a resource to `bin/` on the server (soft delete) |
| `smefit_restore` | Restore a resource from `bin/` back to its original location |
| `smefit_manage_project` | Manage the project list (add/rename/remove/list) |
| `smefit_server` | Server management: setup credentials, check storage, sync registry, tutorial |
| `smefit_setup_local` | Interactive local setup: writes `.config/paths.yaml`, offers to clone `smefit_database` |
| `smefit_setup_server` | Configure server credentials (`~/.config/smefit/server.yaml`), from a shared YAML or interactively |
| `smefit_sync_registry` | Rebuild `registry.json` from scratch (preserving `projects`) |
| `smefit_mkdir` | Create a directory under `misc/` |
| `view_report` | Download + open a report in the browser |
| `smefit_report_website` | Build the static report website (`--out SITE_DIR`), or print the registry fingerprint (`--fingerprint`) |

## Remote layout

```
fits/
  <name>.tar.gz
  rge_matrices/<name>.pkl      # extracted from fit archive on upload
  runcards/<name>.yaml          # extracted from fit archive on upload
reports/
  <name>.tar.gz
misc/
  registry_misc.json
  <any path>/...
bin/
  fits/<name>.tar.gz            # trashed fits
  fits/rge_matrices/<name>.pkl
  fits/runcards/<name>.yaml
  reports/<name>.tar.gz
  misc/<any path>/...
  registry_bin.json             # deletion log
registry.json                   # fits + reports + projects
```

## Registry structure (registry.json)

```json
{
  "fits": {
    "<name>": {
      "created_at": "ISO-8601",
      "uploaded_by": "name",
      "has_rge": true,
      "rge_path": "rel/path/to/rge_matrix.pkl",
      "runcard_path": "rel/path",
      "comment": "optional",
      "project": "optional"
    }
  },
  "reports": {
    "<name>": { "created_at", "uploaded_by", "comment", "project" }
  },
  "projects": ["project_a", "project_b"]
}
```

Misc resources have a separate `misc/registry_misc.json` with `{path: {uploaded_at, uploaded_by, comment, project}}`.

## Constants to know

```python
RESOURCE_TYPES = ["fit", "report", "misc"]
_ARCHIVABLE_TYPES = ["fit", "report"]
BIN_DIR = "bin"
BIN_REGISTRY_PATH = "bin/registry_bin.json"
REGISTRY_PATH = "registry.json"
MISC_REGISTRY_PATH = "misc/registry_misc.json"
RGE_MATRICES_REMOTE_DIR = "fits/rge_matrices"
RUNCARDS_REMOTE_DIR = "fits/runcards"
```

## Bin registry structure (bin/registry_bin.json)

```json
{
  "fit/my_fit": {
    "deleted_at": "ISO-8601",
    "deleted_by": "name",
    "comment": "optional",
    "resource_type": "fit",
    "resource_name": "my_fit",
    "original_meta": { ... original registry entry ... }
  }
}
```

Key is `"<resource_type>/<resource_name>"`. `_read_bin_registry` / `_write_bin_registry` are the helpers; `Downloader.get_bin_registry()` exposes it for read-only use. `smefit_ls bin` displays it via `_bin_rows()`.

## Design rules

1. **Two servers**: `public` (bundled read-only creds; team members can have write creds) and `private`. Pass `server=None` to auto-detect.
2. **Registry is atomic**: always `_read_registry` → mutate → `_write_registry` in one function (they download/upload the JSON via a temp file). Never partial writes.
3. **`_ensure_remote_path`**: call before any `client.move()` or `client.upload_sync()` to a new path.
4. **`_empty_registry()`** always includes `"projects": []`. Migration from old flat format happens in `_read_registry`.
5. **`trash()` not `delete()`**: `smefit_rm` moves to `bin/` to avoid data loss.
6. **Fit sub-files**: rge and runcard are stored separately and must be moved/deleted/trashed alongside the main archive.
7. **`sync_registry` rebuilds from the resources on the server** but must not lose metadata: each entry starts from its old registry entry (only `has_rge` is re-derived), and the managed lists are copied over explicitly — `projects` today. Any new managed list needs the same treatment.
8. **`Uploader.upload()` takes an optional `project` kwarg**, stored in the registry entry.
9. **One name per user**: `uploaded_by` / `deleted_by` always come from `user_name()` — the top-level `name` of `~/.config/smefit/server.yaml` (a legacy per-profile `name` is still read as a fallback), else `server_utils.ANONYMOUS` — on either server and for `smefit_upload --local`. Never guess a name (e.g. `getpass.getuser()`) or read one off a profile yourself; setup writes no `name` rather than `"anonymous"`.
10. **One setup implementation**: `smefit_setup_server.py` owns it (`add_arguments` / `run`); `smefit_server setup` calls the same two functions.
11. **Same option, same name, same letter in every script**: `-s/--server`, `-p/--project`, `-l/--local`, `-c/--comment` (comment text; `-c/--comments` in `smefit_ls`), `-f/--force`, `-v/--view`, plus `smefit_ls`'s `-u/--user`, `-g/--grep`, `-n/--last`, `-t/--type`. A comment is always `--comment`, never `--message`. `SHORT_OPTIONS` in `tests/test_server_scripts.py` is the reference and the test enforces it on every script (the setup script takes no short options); a new option with a short form is added there first.

## Report website

`smefit/report_site.py` mirrors one server's reports into a static folder that
any static host can serve: `<name>/` per report, an `index.html` listing the
registry, `registry.sha256` (`fingerprint` of the registry's `reports`
section), `404.html` (served for unknown addresses) and `robots.txt`. Both servers' sites are deployed to Cloudflare Pages
by the workflows in the private repo `ElieHammou/smefit_report_websites`
(`deploy-public.yml` → <https://smefit-reports.pages.dev>, `deploy-private.yml`
→ <https://smefit-reports-private.pages.dev>, behind a shared password checked
by a Pages Function in that repo). Each installs smefit with `--no-deps` and
runs `smefit_report_website`; access control is the deploy's business, not
`report_site.py`'s.

- **Deployment stays outside this repo.** new_smefit is public: a private site
  deployed from here would leak report names in the Actions logs and need the
  private tokens as secrets. new_smefit's own GitHub Pages stays free for
  the docs.
- **No reportengine or JAX.** `report_site.py` imports only `server_utils`, and
  `smefit_report_website.py` uses plain logging, not `reportengine.colors` like
  the other scripts. `test_runs_without_reportengine_or_jax` enforces it, since
  the deploy job has neither installed.
- **Read-only.** It only reads, through `_get_client(server, need_write=False)`:
  the same server choice as every other command.
- **Tarballs are untrusted.** Extraction validates the whole archive first and
  accepts only plain files and directories under a single top-level folder.
  Links, absolute paths, `..`, files outside that folder and several top-level
  folders reject the report. A rejected, corrupt or missing report is listed as
  unavailable; the build goes on.
- **The top-level folder's name is not checked.** It is the name the report was
  uploaded under, and `rename` (`smefit_mv`) moves the tarball without
  repacking it, so it can differ from the report's current name. The folder is
  stripped and the report published as `<current name>/`.
- **Reserved names.** A report named like one of the site's own files
  (`RESERVED_NAMES`) or starting with `_` (special to Cloudflare Pages, e.g.
  `_worker.js`) is listed as unavailable. A new top-level site file goes in
  `RESERVED_NAMES`.
- **A missing `registry.json` fails the build**, unlike elsewhere: it is briefly
  absent while `_write_registry` replaces it, and must not empty the site.
- **A failed download fails the build.** It is deliberately not caught per
  report, so a server outage cannot deploy a site of "unavailable" reports.
- **What is kept**: `KEPT_SUFFIXES` (html, css, js, images, csv, pdf). Reports
  link every figure to its PDF, so PDFs stay.
- **It depends on the upload layout**: `_remote_path("report", name)`, a
  tarball with one top-level folder (`_compress(..., arcname=resource_name)`)
  and `_RESOURCE_MARKERS["report"]`. Change any of them and `test_report_site.py`
  should fail.

Tests: `tests/test_report_site.py`, on the shared `FakeWebDAV`
(`tests/fake_webdav.py`, fixtures in `tests/conftest.py`).

## How to add a new metadata field

1. Add to the `entry` dict in `Uploader.upload()`.
2. Add to `sync_registry()` if it should survive a resync (preserve from old registry).
3. Update `_fit_rows` / `_report_rows` in `smefit_ls.py` — show column only when at least one resource has it set. The Comment column is the exception: it is also gated on `-c/--comments` (the `show_comments` argument of every `_*_rows` builder), so long comments don't widen the table by default.
4. Document in `SERVER.md`.

## How to add a new CLI command

1. Create `smefit/scripts/smefit_<name>.py` with a `main()` entry point.
2. Register in `pyproject.toml` under `[project.scripts]`.
3. Import server functions from `smefit.server_utils`.
4. Add to the CLI command table above and to `SERVER.md`.
   Reuse the shared options (design rule 11) rather than inventing new spellings.
5. **Update `_COMMANDS` in `smefit/scripts/smefit_server.py`** — the tutorial must stay in sync with the actual command set and descriptions. Keep descriptions accurate (e.g. "Move to bin" not "Delete"). Continuation lines in multi-line descriptions use a plain `\n` with no extra leading spaces; `_print_tutorial` handles alignment automatically via `cmd_w + 10`.

## WebDAV client cheatsheet

```python
client.check(path)  # exists?
client.list(path)  # list dir (returns name strings including dir itself)
client.mkdir(path)  # create dir
client.move(remote_path_from, remote_path_to)
client.clean(path)  # delete
client.upload_sync(remote_path, local_path)
client.download_sync(remote_path, local_path)
client.free()  # free bytes
```

Note: `client.list()` returns bare names (not full paths). Entries include the directory itself and may have trailing `/`. Always strip and filter.

## Common gotchas

- `client.move()` requires the destination *parent* directory to exist — always call `_ensure_remote_path` first.
- `_list_resource_names` skips the directory entry itself and `registry_misc.json`; for archivable types it strips `.tar.gz`.
- `smefit_rm` used to call `delete()` (permanent). It now calls `trash()` (moves to `bin/`). If you need permanent delete, call `delete()` directly from Python.
- Misc resources use a flat path inside `misc/`; their registry key is that full path (e.g. `results/run1/output.pkl`).
