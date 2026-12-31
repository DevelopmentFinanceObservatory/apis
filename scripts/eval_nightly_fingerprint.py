"""Print what the deployed dfo-dev service and its data are, for the nightly eval's skip.

``.github/workflows/eval-nightly.yml`` compares these readings with the ones the last
judged nightly saved, and skips a scheduled run when nothing has changed. It prints one
JSON object:

- ``deployed``: the commit the service at ``URL`` runs, from the ``x-dfo-commit`` header
  on ``GET /v2``, or on ``GET /api/search/capabilities`` with ``--api-version 1``. The request carries the eval
  reader's Cloud Run ID token (``search.eval.apis_auth``).
- ``release``: the release id of the graph release pointer at ``GRAPH_RELEASE_URI``, for the
  release format this tree reads.
- ``catalogue``: the build id of the origin catalogue pointer under ``ORIGIN_CATALOGUE_URI``,
  for the catalogue root this tree reads.
- ``served_release`` and ``served_catalogue``: distinct graph release and origin catalogue
  build IDs. ``GET /v2`` reports the served graph release and leaves the served catalogue
  unknown. Version 1 reads both from ``data_builds`` on ``GET /api/graph/capabilities``, which
  needs a service that serves ``/api``.
  The probe samples ``SERVED_READS`` times. A failed read leaves the others.

A reading it cannot take is ``null``. The v1 skip can carry forward the last judged build
when a served ID is unknown. A v2 run needs proof of the served origin catalogue to skip.
The script exits 0 even when it cannot read the fingerprint.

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

from dfo_data_tools.indexes.origin_catalogue.tables.schema import FORMAT_ROOT
from dfo_data_tools.platform.publication import POINTER_FILE
from dfo_data_tools.platform.publication.uri import join_uri, read_uri_bytes
from dfo_data_tools.platform.web.app import COMMIT_HEADER
from dfo_data_tools.release.format import read_pointer
from search.eval.apis_auth import apis_auth

RELEASE_ENV = "GRAPH_RELEASE_URI"
CATALOGUE_ENV = "ORIGIN_CATALOGUE_URI"
# What the image reports when it was built without a commit.
_UNKNOWN_COMMIT = "unknown"
# Reads of the served builds. Back-to-back reads often reach one warm instance, so
# they sample the fleet; they do not prove every instance has swapped.
SERVED_READS = 3


def deployed_commit(
    url: str, *, api_version: int = 1, client: httpx.Client | None = None
) -> str | None:
    """The commit the service at ``url`` reports in ``x-dfo-commit``, or None when it
    reports none or ``unknown``."""
    owned = client is None
    client = client or httpx.Client(auth=apis_auth(), timeout=30)
    path = "/v2" if api_version == 2 else "/api/search/capabilities"
    try:
        response = client.get(f"{url.rstrip('/')}{path}", follow_redirects=False)
        response.raise_for_status()
    finally:
        if owned:
            client.close()
    commit = response.headers.get(COMMIT_HEADER, "").strip()
    return commit if commit and commit != _UNKNOWN_COMMIT else None


def served_builds(
    url: str, *, api_version: int = 1, client: httpx.Client | None = None
) -> dict[str, list[str]]:
    """The distinct served build IDs, in first-seen order."""
    owned = client is None
    client = client or httpx.Client(auth=apis_auth(), timeout=30)
    served: dict[str, list[str]] = {"release": [], "catalogue": []}
    path = "/v2" if api_version == 2 else "/api/graph/capabilities"
    failures: list[Exception] = []
    try:
        for _ in range(SERVED_READS):
            # One failed read leaves the others; only when every read fails is the
            # reading lost.
            try:
                response = client.get(f"{url.rstrip('/')}{path}", follow_redirects=False)
                response.raise_for_status()
                document = response.json()
                if api_version == 2:
                    values = {"release": document.get("release")}
                else:
                    builds = document.get("data_builds") or {}
                    values = {
                        "release": builds.get("coverage_index"),
                        "catalogue": builds.get("origin_catalogue"),
                    }
            except (httpx.HTTPError, ValueError, AttributeError) as exc:
                failures.append(exc)
                print(
                    f"could not read the served builds (read {len(failures)} failed): {exc!r}",
                    file=sys.stderr,
                )
                continue
            for key, value in values.items():
                if isinstance(value, str) and value and value not in served[key]:
                    served[key].append(value)
    finally:
        if owned:
            client.close()
    if len(failures) == SERVED_READS:
        raise failures[-1]
    return served


def release_id(release_uri: str) -> str | None:
    """The release id the graph release pointer under ``release_uri`` names."""
    pointer = read_pointer(release_uri)
    return pointer.release_id if pointer is not None else None


def catalogue_build_id(catalogue_uri: str) -> str | None:
    """The build id the origin catalogue pointer under ``catalogue_uri`` names."""
    pointer = json.loads(read_uri_bytes(join_uri(catalogue_uri, FORMAT_ROOT, POINTER_FILE)))
    return str(pointer["build_id"])


def _reading[T](name: str, read: Callable[[], T | None]) -> T | None:
    """``read()``, or None with a message on stderr when it raises."""
    # Any failure leaves the reading unknown; see the module docstring for what the
    # workflow does with each.
    try:
        return read()
    except Exception as exc:
        print(f"could not read the {name}: {exc!r}", file=sys.stderr)
        return None


def fingerprint(
    url: str, *, release_uri: str, catalogue_uri: str, api_version: int = 1
) -> dict[str, str | list[str] | None]:
    """Every reading the nightly's skip compares; see the module docstring."""
    served = _reading("served builds", lambda: served_builds(url, api_version=api_version)) or {}
    return {
        "deployed": _reading(
            "deployed commit", lambda: deployed_commit(url, api_version=api_version)
        ),
        "served_release": served.get("release"),
        "served_catalogue": served.get("catalogue"),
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
    parser.add_argument("--api-version", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    readings = fingerprint(
        args.url,
        api_version=args.api_version,
        release_uri=os.environ.get(RELEASE_ENV, ""),
        catalogue_uri=os.environ.get(CATALOGUE_ENV, ""),
    )
    print(json.dumps(readings, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
