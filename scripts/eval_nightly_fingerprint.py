"""Print what the deployed dfo-dev service and its data are, for the nightly eval's skip.

``.github/workflows/eval-nightly.yml`` compares these readings with the ones the last
judged nightly saved, and skips a scheduled run when nothing has changed. It prints one
JSON object:

- ``deployed``: the commit the service at ``URL`` runs, from the ``x-dfo-commit`` header
  on ``GET /api/search/capabilities``. The request carries the eval reader's Cloud Run ID
  token (``dfo_apis.search.eval.run.apis_auth``).
- ``release``: the release id of the graph release pointer at ``GRAPH_RELEASE_URI``, for the
  release format this tree reads.
- ``catalogue``: the build id of the origin catalogue pointer under ``ORIGIN_CATALOGUE_URI``,
  for the catalogue root this tree reads.

A reading it cannot take is ``null``, which the workflow counts as a change, so the run
goes ahead. The script exits 0 either way.

Usage:
    uv run python -m scripts.eval_nightly_fingerprint https://dfo-dev-apis.example.run.app
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence

import httpx

from dfo_apis.search.eval.run.apis_auth import apis_auth
from dfo_data_tools.indexes.origin_catalogue.tables.schema import FORMAT_ROOT
from dfo_data_tools.platform.publication import POINTER_FILE
from dfo_data_tools.platform.publication.uri import join_uri, read_uri_bytes
from dfo_data_tools.platform.web.app import COMMIT_HEADER
from dfo_data_tools.release.format import read_pointer

RELEASE_ENV = "GRAPH_RELEASE_URI"
CATALOGUE_ENV = "ORIGIN_CATALOGUE_URI"
# What the image reports when it was built without a commit.
_UNKNOWN_COMMIT = "unknown"


def deployed_commit(url: str, *, client: httpx.Client | None = None) -> str | None:
    """The commit the service at ``url`` reports in ``x-dfo-commit``, or None when it
    reports none or ``unknown``."""
    owned = client is None
    client = client or httpx.Client(auth=apis_auth(), timeout=30)
    try:
        response = client.get(f"{url.rstrip('/')}/api/search/capabilities")
        response.raise_for_status()
    finally:
        if owned:
            client.close()
    commit = response.headers.get(COMMIT_HEADER, "").strip()
    return commit if commit and commit != _UNKNOWN_COMMIT else None


def release_id(release_uri: str) -> str | None:
    """The release id the graph release pointer under ``release_uri`` names."""
    pointer = read_pointer(release_uri)
    return pointer.release_id if pointer is not None else None


def catalogue_build_id(catalogue_uri: str) -> str | None:
    """The build id the origin catalogue pointer under ``catalogue_uri`` names."""
    pointer = json.loads(read_uri_bytes(join_uri(catalogue_uri, FORMAT_ROOT, POINTER_FILE)))
    return str(pointer["build_id"])


def _reading(name: str, read: Callable[[], str | None]) -> str | None:
    """``read()``, or None with a message on stderr when it raises."""
    # Any failure leaves the reading unknown, which only makes the nightly run.
    try:
        return read()
    except Exception as exc:
        print(f"could not read the {name}: {exc!r}", file=sys.stderr)
        return None


def fingerprint(url: str, *, release_uri: str, catalogue_uri: str) -> dict[str, str | None]:
    """Every reading the nightly's skip compares; see the module docstring."""
    return {
        "deployed": _reading("deployed commit", lambda: deployed_commit(url)),
        "release": _reading(
            "graph release id", lambda: release_id(release_uri) if release_uri else None
        ),
        "catalogue": _reading(
            "origin catalogue build id",
            lambda: catalogue_build_id(catalogue_uri) if catalogue_uri else None,
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("url", help="the deployed apis service's origin")
    args = parser.parse_args(argv)
    readings = fingerprint(
        args.url,
        release_uri=os.environ.get(RELEASE_ENV, ""),
        catalogue_uri=os.environ.get(CATALOGUE_ENV, ""),
    )
    print(json.dumps(readings, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
