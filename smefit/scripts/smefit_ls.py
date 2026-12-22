"""
List resources available on the SMEFiT server.

    smefit_ls [RESOURCE_TYPE] [-s public|private] [-p [NAME]] [-u NAME] [-g PATTERN]
              [-n N] [-t TYPE] [-c] [-l]

RESOURCE_TYPE must be one of: fit, report, rge, registry, misc, bin (default: registry).
  fit/report  – lists available resources of that type.
  rge         – lists fits that have an rge_matrix.pkl, read from the registry.
  registry    – displays the full registry with all tracked metadata.
  misc        – lists contents of misc/ with metadata from registry_misc.json.
  bin         – lists trashed resources with deletion metadata from bin/registry_bin.json.
                Use -t/--type {fit,report,misc} to filter by resource type.

Use -p/--project NAME to restrict the output to resources belonging to that project.
Use -p alone, or a name that does not match any known project, to choose
one from an interactive list instead. Not available for misc and bin, which
have no projects.

Use -u/--user NAME to show only resources uploaded by NAME (in the bin: deleted
by NAME), ignoring case.

Use -g/--grep PATTERN to show only resources whose name contains PATTERN
(case-insensitive).

Resources are listed by name. Use -n/--last N to list the N most recent instead,
newest first (N per table when several are shown).

Comments are hidden by default; use -c/--comments to show them.

The server is auto-detected: private if credentials are configured, else public.
"""

import argparse
import logging
import sys

from reportengine import colors

log = logging.getLogger()
log.setLevel(logging.INFO)
log.addHandler(colors.ColorHandler())

# ---------------------------------------------------------------------------
# Color helpers (disabled when stdout is not a TTY)
# ---------------------------------------------------------------------------
_USE_COLOR = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _c(text, *codes):
    return ("".join(codes) + str(text) + "\033[0m") if _USE_COLOR else str(text)


_BOLD = "\033[1m"
_DIM = "\033[2m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"


def _header(s):
    return _c(s, _BOLD, _CYAN)


def _bold(s):
    return _c(s, _BOLD)


def _dim(s):
    return _c(s, _DIM)


def _green(s):
    return _c(s, _GREEN)


def _rge(val):
    return _green("yes") if val else _dim("no")


def _cmt(s):
    return _dim(f'"{s[:50]}{"..." if len(s) > 50 else ""}"')


# ---------------------------------------------------------------------------
# Table renderer
# ---------------------------------------------------------------------------


def _table(title: str, headers: list, plain_rows: list, colored_rows: list) -> None:
    """Print a box-drawing table.

    *plain_rows* and *colored_rows* must be parallel lists of equal-length rows.
    Column widths are computed from *plain_rows* so ANSI codes don't affect layout.
    """
    print(f"\n  {_header(title)}")
    if not plain_rows:
        print(_dim("  (none)"))
        return

    widths = [len(h) for h in headers]
    for row in plain_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _hline(l, m, r):
        return "  " + l + m.join("─" * (w + 2) for w in widths) + r

    def _row_line(plain_cells, colored_cells):
        parts = []
        for plain, colored, w in zip(plain_cells, colored_cells, widths):
            parts.append(f" {colored}{' ' * (w - len(plain))} ")
        return "  │" + "│".join(parts) + "│"

    print(_hline("┌", "┬", "┐"))
    print(_row_line(headers, [_bold(h) for h in headers]))
    print(_hline("├", "┼", "┤"))
    for p_row, c_row in zip(plain_rows, colored_rows):
        print(_row_line(p_row, c_row))
    print(_hline("└", "┴", "┘"))


# ---------------------------------------------------------------------------
# Row builders
# ---------------------------------------------------------------------------


def _fit_rows(fits: dict, show_comments: bool = False):
    has_comment = show_comments and any(m.get("comment") for m in fits.values())
    has_project = any(m.get("project") for m in fits.values())
    headers = ["Name", "Date", "RGE", "Uploaded by"]
    if has_project:
        headers.append("Project")
    if has_comment:
        headers.append("Comment")

    plain, colored = [], []
    for name, meta in fits.items():
        date = meta.get("created_at", "")[:10]
        rge_val = meta.get("has_rge", False)
        rge_str = "yes" if rge_val else "no"
        uploader = meta.get("uploaded_by") or ""
        p = [name, date, rge_str, uploader]
        c = [_bold(name), _dim(date), _rge(rge_val), uploader]
        if has_project:
            proj = meta.get("project") or ""
            p.append(proj)
            c.append(_green(proj) if proj else "")
        if has_comment:
            cmt = meta.get("comment") or ""
            cmt_plain = f'"{cmt[:50]}{"..." if len(cmt) > 50 else ""}"' if cmt else ""
            p.append(cmt_plain)
            c.append(_cmt(cmt) if cmt else "")
        plain.append(p)
        colored.append(c)
    return headers, plain, colored


def _report_rows(reports: dict, show_comments: bool = False):
    has_comment = show_comments and any(m.get("comment") for m in reports.values())
    has_project = any(m.get("project") for m in reports.values())
    headers = ["Name", "Date", "Uploaded by"]
    if has_project:
        headers.append("Project")
    if has_comment:
        headers.append("Comment")

    plain, colored = [], []
    for name, meta in reports.items():
        date = meta.get("created_at", "")[:10]
        uploader = meta.get("uploaded_by") or ""
        p = [name, date, uploader]
        c = [_bold(name), _dim(date), uploader]
        if has_project:
            proj = meta.get("project") or ""
            p.append(proj)
            c.append(_green(proj) if proj else "")
        if has_comment:
            cmt = meta.get("comment") or ""
            cmt_plain = f'"{cmt[:50]}{"..." if len(cmt) > 50 else ""}"' if cmt else ""
            p.append(cmt_plain)
            c.append(_cmt(cmt) if cmt else "")
        plain.append(p)
        colored.append(c)
    return headers, plain, colored


def _misc_rows(entries: list, misc_reg: dict, show_comments: bool = False):
    has_comment = show_comments and any(
        misc_reg.get(e, {}).get("comment") for e in entries
    )
    headers = ["Path", "Date", "Uploaded by"]
    if has_comment:
        headers.append("Comment")

    plain, colored = [], []
    for name in entries:
        meta = misc_reg.get(name, {})
        date = meta.get("uploaded_at", "")[:10]
        uploader = meta.get("uploaded_by") or ""
        p = [name, date if date else "—", uploader if uploader else "—"]
        c = [
            _bold(name),
            _dim(date) if date else _dim("—"),
            uploader if uploader else _dim("—"),
        ]
        if has_comment:
            cmt = meta.get("comment") or ""
            cmt_plain = f'"{cmt[:50]}{"..." if len(cmt) > 50 else ""}"' if cmt else ""
            p.append(cmt_plain)
            c.append(_cmt(cmt) if cmt else "")
        plain.append(p)
        colored.append(c)
    return headers, plain, colored


def _bin_rows(bin_reg: dict, show_comments: bool = False):
    has_comment = show_comments and any(e.get("comment") for e in bin_reg.values())
    headers = ["Type", "Name", "Deleted at", "Deleted by"]
    if has_comment:
        headers.append("Comment")

    plain, colored = [], []
    for key, meta in bin_reg.items():
        rtype = meta.get("resource_type", "")
        rname = meta.get("resource_name", key)
        date = meta.get("deleted_at", "")[:10]
        deleter = meta.get("deleted_by") or ""
        p = [rtype, rname, date if date else "—", deleter if deleter else "—"]
        c = [
            _dim(rtype),
            _bold(rname),
            _dim(date) if date else _dim("—"),
            deleter if deleter else _dim("—"),
        ]
        if has_comment:
            cmt = meta.get("comment") or ""
            cmt_plain = f'"{cmt[:50]}{"..." if len(cmt) > 50 else ""}"' if cmt else ""
            p.append(cmt_plain)
            c.append(_cmt(cmt) if cmt else "")
        plain.append(p)
        colored.append(c)
    return headers, plain, colored


def _matches(name: str, pattern: str | None) -> bool:
    """True if *pattern* is None or occurs in *name*, ignoring case (-g/--grep)."""
    return pattern is None or pattern.lower() in name.lower()


def _by_user(meta: dict, user: str | None, key: str = "uploaded_by") -> bool:
    """True if *user* is None or is the *key* of *meta*, ignoring case (-u/--user)."""
    return user is None or (meta.get(key) or "").lower() == user.lower()


def _select(entries: dict, last: int | None, date_key: str) -> dict:
    """Order *entries* for display: by name, or with *last* the newest *last* first.

    The row builders keep the order they are given, so this is the one place
    listings are ordered. Entries without a *date_key* count as the oldest.
    """
    by_name = sorted(entries.items())
    if last is None:
        return dict(by_name)
    newest = sorted(by_name, key=lambda item: item[1].get(date_key) or "", reverse=True)
    return dict(newest[:last])


def _filter_suffix(
    project: str | None,
    pattern: str | None,
    last: int | None = None,
    user: str | None = None,
) -> str:
    """Table-title suffix naming the active project, user, name and recency filters."""
    suffix = f" [{project}]" if project else ""
    if user is not None:
        suffix += f" [by {user}]"
    if pattern is not None:
        suffix += f" [~{pattern}]"
    if last is not None:
        suffix += f" [newest {last}]"
    return suffix


def _positive_int(value: str) -> int:
    """argparse type for -n/--last."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number


# ---------------------------------------------------------------------------
# Interactive project picker
# ---------------------------------------------------------------------------

# Value of --project when given without a name: choose from a list.
_PICK_PROJECT = ""


def _pick_project(projects: list) -> str | None:
    """Print a numbered project list and return the user's choice, or None."""
    if not projects:
        print(
            _dim(
                "  No projects defined. Use 'smefit_manage_project add <name>' to create one."
            )
        )
        return None
    print(f"\n  {_header(f'Projects ({len(projects)})')}")
    for i, p in enumerate(projects, 1):
        print(f"    {i}. {_green(p)}")
    try:
        raw = input("\nProject number (press Enter to cancel): ").strip()
    except EOFError:
        return None
    if not raw:
        return None
    try:
        idx = int(raw) - 1
        if 0 <= idx < len(projects):
            return projects[idx]
        print("Invalid number.", file=sys.stderr)
    except ValueError:
        print("Invalid input.", file=sys.stderr)
    return None


def _resolve_project(downloader, requested: str) -> str | None:
    """Validate *requested* against the registry's project list.

    Returns the validated project name, or a user-chosen one if *requested* was
    not found or is _PICK_PROJECT (bare --project). Returns None if the user
    cancels the interactive picker.
    """
    registry = downloader.get_registry()
    projects = sorted(registry.get("projects", []))
    if requested == _PICK_PROJECT:
        return _pick_project(projects)
    if requested in projects:
        return requested
    print(
        f"  Project '{requested}' does not exist. "
        "Use 'smefit_manage_project add <name>' to create a new project.",
        file=sys.stderr,
    )
    return _pick_project(projects)


# ---------------------------------------------------------------------------
# Local registry display
# ---------------------------------------------------------------------------


def _main_local(args) -> None:
    """Display resources from the local smefit_results/registry.json."""
    import pathlib
    import sys

    from smefit.paths import get_local_results_dir
    from smefit.server_utils import _read_local_registry

    local_results_dir = get_local_results_dir()
    if local_results_dir is None:
        log.error(
            "smefit_results is not configured. Run 'smefit_setup_local' to set it up."
        )
        sys.exit(1)
    registry = _read_local_registry(local_results_dir)

    resource_type = args.resource_type
    project_filter = args.project if hasattr(args, "project") else None
    if project_filter == _PICK_PROJECT:
        project_filter = _pick_project(sorted(registry.get("projects", [])))
        if project_filter is None:
            sys.exit(0)

    def _filter_fits(fits):
        selected = {
            k: v
            for k, v in fits.items()
            if _matches(k, args.grep)
            and _by_user(v, args.user)
            and (project_filter is None or v.get("project") == project_filter)
        }
        return _select(selected, args.last, "created_at")

    def _filter_reports(reports):
        selected = {
            k: v
            for k, v in reports.items()
            if _matches(k, args.grep)
            and _by_user(v, args.user)
            and (project_filter is None or v.get("project") == project_filter)
        }
        return _select(selected, args.last, "created_at")

    title_suffix = _filter_suffix(project_filter, args.grep, args.last, args.user)
    print(f"\n  {_dim(str(local_results_dir / 'registry.json'))}")

    if resource_type in ("registry", "fit", "report", "rge"):
        fits = _filter_fits(registry.get("fits", {}))
        reports = _filter_reports(registry.get("reports", {}))

        if resource_type == "rge":
            rge_fits = _filter_fits(
                {k: v for k, v in registry.get("fits", {}).items() if v.get("has_rge")}
            )
            _table(
                f"Local fits with rge_matrix.pkl ({len(rge_fits)}){title_suffix}",
                *_fit_rows(rge_fits, args.comments),
            )
        elif resource_type == "fit":
            _table(
                f"Local fits ({len(fits)}){title_suffix}",
                *_fit_rows(fits, args.comments),
            )
        elif resource_type == "report":
            _table(
                f"Local reports ({len(reports)}){title_suffix}",
                *_report_rows(reports, args.comments),
            )
        else:
            _table(
                f"Local fits ({len(fits)}){title_suffix}",
                *_fit_rows(fits, args.comments),
            )
            _table(
                f"Local reports ({len(reports)}){title_suffix}",
                *_report_rows(reports, args.comments),
            )
            if not project_filter:
                projects = sorted(registry.get("projects", []))
                print(f"\n  {_header(f'Local projects ({len(projects)})')}")
                if projects:
                    for p in projects:
                        print(f"    {_green(p)}")
                else:
                    print(_dim("  (none)"))
    else:
        log.error("--local does not support resource type '%s'.", resource_type)
        sys.exit(1)

    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "resource_type",
        choices=["fit", "report", "rge", "registry", "misc", "bin"],
        nargs="?",
        default="registry",
        help="Type of resource to list (default: registry).",
    )
    parser.add_argument(
        "-s",
        "--server",
        choices=["public", "private"],
        default=None,
        help=(
            "Server to query. Auto-detects by default: private if credentials "
            "are configured, otherwise public."
        ),
    )
    parser.add_argument(
        "-p",
        "--project",
        nargs="?",
        const=_PICK_PROJECT,
        default=None,
        metavar="NAME",
        help=(
            "Restrict output to resources belonging to this project. "
            "Without NAME, choose the project from a list."
        ),
    )
    parser.add_argument(
        "-u",
        "--user",
        default=None,
        metavar="NAME",
        help=(
            "Show only resources uploaded by NAME (in the bin: deleted by NAME), "
            "ignoring case."
        ),
    )
    parser.add_argument(
        "-g",
        "--grep",
        default=None,
        metavar="PATTERN",
        help="Show only resources whose name contains PATTERN (case-insensitive).",
    )
    parser.add_argument(
        "-n",
        "--last",
        type=_positive_int,
        default=None,
        metavar="N",
        help="List the N most recent resources, newest first (N per table).",
    )
    parser.add_argument(
        "-c",
        "--comments",
        action="store_true",
        help="Show the Comment column (hidden by default).",
    )
    parser.add_argument(
        "-t",
        "--type",
        choices=["fit", "report", "misc"],
        default=None,
        dest="bin_type",
        metavar="TYPE",
        help="Filter bin output by resource type: fit, report, or misc (only with 'bin').",
    )
    parser.add_argument(
        "-l",
        "--local",
        action="store_true",
        help=(
            "List locally downloaded resources from the local registry "
            "(smefit_results/registry.json) instead of querying the server."
        ),
    )
    args = parser.parse_args()
    if args.project is not None and args.resource_type in ("misc", "bin"):
        parser.error(f"-p/--project does not apply to '{args.resource_type}'.")

    if args.local:
        try:
            _main_local(args)
        except KeyboardInterrupt:
            print("\nInterrupted by user.", file=sys.stderr)
            sys.exit(1)
        return

    from smefit.server_utils import Downloader, ServerError

    try:
        downloader = Downloader(server=args.server)

        # Resolve project filter once — validates the name or offers interactive pick.
        project_filter = None
        if args.project is not None:
            project_filter = _resolve_project(downloader, args.project)
            if project_filter is None:
                sys.exit(0)

        def _filter_fits(fits):
            selected = {
                k: v
                for k, v in fits.items()
                if _matches(k, args.grep)
                and _by_user(v, args.user)
                and (project_filter is None or v.get("project") == project_filter)
            }
            return _select(selected, args.last, "created_at")

        def _filter_reports(reports):
            selected = {
                k: v
                for k, v in reports.items()
                if _matches(k, args.grep)
                and _by_user(v, args.user)
                and (project_filter is None or v.get("project") == project_filter)
            }
            return _select(selected, args.last, "created_at")

        title_suffix = _filter_suffix(project_filter, args.grep, args.last, args.user)

        if args.resource_type == "registry":
            registry = downloader.get_registry()
            fits = _filter_fits(registry.get("fits", {}))
            reports = _filter_reports(registry.get("reports", {}))
            _table(f"Fits ({len(fits)}){title_suffix}", *_fit_rows(fits, args.comments))
            _table(
                f"Reports ({len(reports)}){title_suffix}",
                *_report_rows(reports, args.comments),
            )
            if not project_filter:
                projects = sorted(registry.get("projects", []))
                print(f"\n  {_header(f'Projects ({len(projects)})')}")
                if projects:
                    for p in projects:
                        print(f"    {_green(p)}")
                else:
                    print(_dim("  (none)"))
            print()

        elif args.resource_type == "rge":
            registry = downloader.get_registry()
            rge_fits = _filter_fits(
                {k: v for k, v in registry.get("fits", {}).items() if v.get("has_rge")}
            )
            _table(
                f"Fits with rge_matrix.pkl ({len(rge_fits)}){title_suffix}",
                *_fit_rows(rge_fits, args.comments),
            )
            print()

        elif args.resource_type == "fit":
            resources = downloader.list_resources("fit")
            registry = downloader.get_registry()
            fits = _filter_fits(
                {r: registry["fits"][r] for r in resources if r in registry["fits"]}
            )
            _table(f"Fits ({len(fits)}){title_suffix}", *_fit_rows(fits, args.comments))
            if not project_filter and args.last is None and args.user is None:
                for r in sorted(resources):
                    if r not in registry["fits"] and _matches(r, args.grep):
                        print(f"  {_bold(r)}  {_dim('(not in registry)')}")
            print()

        elif args.resource_type == "report":
            registry = downloader.get_registry()
            reports = _filter_reports(registry.get("reports", {}))
            _table(
                f"Reports ({len(reports)}){title_suffix}",
                *_report_rows(reports, args.comments),
            )
            print()

        elif args.resource_type == "misc":
            misc_reg = downloader.get_misc_registry()
            entries = list(
                _select(
                    {
                        e: misc_reg.get(e, {})
                        for e in downloader.list_resources("misc")
                        if _matches(e, args.grep)
                        and _by_user(misc_reg.get(e, {}), args.user)
                    },
                    args.last,
                    "uploaded_at",
                )
            )
            suffix = _filter_suffix(None, args.grep, args.last, args.user)
            _table(
                f"misc/ ({len(entries)} entries){suffix}",
                *_misc_rows(entries, misc_reg, args.comments),
            )
            print()

        elif args.resource_type == "bin":
            bin_reg = downloader.get_bin_registry()
            if args.bin_type:
                bin_reg = {
                    k: v
                    for k, v in bin_reg.items()
                    if v.get("resource_type") == args.bin_type
                }
            bin_reg = _select(
                {
                    k: v
                    for k, v in bin_reg.items()
                    if _matches(v.get("resource_name", k), args.grep)
                    and _by_user(v, args.user, "deleted_by")
                },
                args.last,
                "deleted_at",
            )
            type_suffix = f" [{args.bin_type}]" if args.bin_type else ""
            type_suffix += _filter_suffix(None, args.grep, args.last, args.user)
            _table(
                f"Bin ({len(bin_reg)} entries){type_suffix}",
                *_bin_rows(bin_reg, args.comments),
            )
            print()

    except ServerError as e:
        log.error("%s", e)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
