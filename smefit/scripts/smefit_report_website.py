"""
Build a static website mirroring the HTML reports stored on the SMEFiT server.

    smefit_report_website --out SITE_DIR [-s public|private]
    smefit_report_website --fingerprint [-s public|private]

--out builds the site into SITE_DIR, which must be empty or absent: one folder
per report (html, css, js, images, csv and pdf only) plus an index page listing
every report. Serve it with any static host, or locally with
'python -m http.server -d SITE_DIR'.

--fingerprint prints only a hash of the server's report registry, without
downloading any report; a deploy job compares it with the live site's
registry.sha256 to skip unchanged runs.

The site is public wherever it is deployed: anyone with a link can open a report.
Deployment itself lives outside smefit (see SERVER.md).
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

# No reportengine import (unlike the other scripts): deploy jobs run this from a
# light '--no-deps' install of smefit. Logs go to stderr, so that --fingerprint
# leaves stdout to the hash.
log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--out",
        type=pathlib.Path,
        metavar="SITE_DIR",
        help="Directory to build the site in. Must be empty or absent.",
    )
    action.add_argument(
        "--fingerprint",
        action="store_true",
        help="Print the fingerprint of the server's report registry and exit.",
    )
    parser.add_argument(
        "-s",
        "--server",
        choices=["public", "private"],
        default=None,
        help=(
            "Server to mirror. Defaults to private if credentials are configured, "
            "otherwise the public server (no setup required)."
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="[%(levelname)s]: %(message)s", stream=sys.stderr
    )

    from smefit.report_site import build_site, registry_fingerprint
    from smefit.server_utils import ServerError

    try:
        if args.fingerprint:
            print(registry_fingerprint(args.server))
        else:
            build_site(args.out, server=args.server)
    except ServerError as e:
        log.error("%s", e)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
