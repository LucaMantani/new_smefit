# Command-line interface

## `smefit`

```text
smefit [-o OUTPUT] [-f32] [-q | -d] [--dry] [--formats FMT ...] [--parallel] runcard.yaml
```

Runs every action listed under `actions_:` in the runcard.

| Option | Effect |
|---|---|
| `-o`, `--output DIR` | output folder. The default is the runcard's file name without `.yaml`. |
| `-f32`, `--float32` | run JAX in single precision. Faster and lighter on memory; check the results against a float64 run. |
| `--dry` | check the runcard and build the dependency graph without running anything |
| `-q`, `--quiet` / `-d`, `--debug` | fewer or more log messages |
| `--formats pdf png …` | formats in which figures are saved |
| `--style FILE` | a matplotlib style file to use instead of the built-in one |
| `--parallel` | run independent actions in parallel |
| `-x MODULE` | load actions from an additional provider module |

`smefit --help <action>` documents an action and the runcard resources it
depends on. `smefit --help config` lists every key the runcard parser
recognises. [](runcard_keys.md) lists the same information.

## Local setup

`smefit_setup_local`
: interactive: record where `new_smefit`, `smefit_database` and
  `smefit_results` live, in `.config/paths.yaml`. Optionally clones the
  database. See [](../getting_started/local_setup.md).

## Server

These commands share fits and reports through the collaboration's WebDAV
server. See [](../sharing/server.md).

| Command | Purpose |
|---|---|
| `smefit_ls` | list fits, reports, RGE matrices, the registry, `misc/` or the bin |
| `smefit_get` | download a fit, a report, an RGE matrix or a file |
| `view_report` | download a report if needed and open it in the browser |
| `smefit_upload` | upload a fit, a report or a file |
| `smefit_mv` | rename a resource or update its comment |
| `smefit_rm` | move resources to the bin |
| `smefit_restore` | restore a resource from the bin |
| `smefit_mkdir` | create a folder under `misc/` |
| `smefit_manage_project` | add, rename, remove or list projects |
| `smefit_server` | `setup` credentials, check `storage`, `sync` the registry, list all commands (`tutorial`) |

Every command takes `--help`.
