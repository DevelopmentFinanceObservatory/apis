"""Print what the deployed dfo-dev service and its data are, for the nightly eval's skip.

``.github/workflows/eval-nightly.yml`` compares these readings with the ones the last
judged nightly saved, and skips a scheduled run when nothing has changed. It prints one
JSON object:

- ``deployed``: the commit the service at ``URL`` runs, from the ``x-dfo-commit`` header
  on ``GET /v2``. The request carries the eval
  reader's Cloud Run ID token (``search.eval.apis_auth``).
- ``release``: the release id of the graph release pointer at ``GRAPH_RELEASE_URI``, for the
  release format this tree reads.
- ``catalogue``: the build id of the origin catalogue pointer under ``ORIGIN_CATALOGUE_URI``,
  for the catalogue root this tree reads.
- ``served_release``: the distinct graph release ids ``GET /v2`` reports. The probe samples
  ``SERVED_READS`` times. A failed read leaves the others.
- ``served_catalogue``: always empty, since ``GET /v2`` does not report the origin catalogue
  the service serves. The workflow needs proof of it to skip, so it reads this as unknown.

A reading it cannot take is ``null``.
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
_UNKNOWN_COMMIT = "unknown"
# Back-to-back reads often reach one warm instance, so they do not prove every instance has swapped.
SERVED_READS = 3


def deployed_commit(url: str, *, client: httpx.Client | None = None) -> str | None:
    owned = client is None
    client = client or httpx.Client(auth=apis_auth(), timeout=30)
    try:
        response = client.get(f"{url.rstrip('/')}/v2", follow_redirects=False)
        response.raise_for_status()
    finally:
        if owned:
            client.close()
    commit = response.headers.get(COMMIT_HEADER, "").strip()
    return commit if commit and commit != _UNKNOWN_COMMIT else None


def served_builds(url: str, *, client: httpx.Client | None = None) -> dict[str, list[str]]:
    owned = client is None
    client = client or httpx.Client(auth=apis_auth(), timeout=30)
    served: dict[str, list[str]] = {"release": [], "catalogue": []}
    failures: list[Exception] = []
    try:
        for _ in range(SERVED_READS):
            # One failed read leaves the others.
            try:
                response = client.get(f"{url.rstrip('/')}/v2", follow_redirects=False)
                response.raise_for_status()
                release = response.json().get("release")
            except (httpx.HTTPError, ValueError, AttributeError) as exc:
                failures.append(exc)
                print(
                    f"could not read the served builds (read {len(failures)} failed): {exc!r}",
                    file=sys.stderr,
                )
                continue
            if isinstance(release, str) and release and release not in served["release"]:
                served["release"].append(release)
    finally:
        if owned:
            client.close()
    if len(failures) == SERVED_READS:
        raise failures[-1]
    return served


def release_id(release_uri: str) -> str | None:
    pointer = read_pointer(release_uri)
    return pointer.release_id if pointer is not None else None


def catalogue_build_id(catalogue_uri: str) -> str | None:
    pointer = json.loads(read_uri_bytes(join_uri(catalogue_uri, FORMAT_ROOT, POINTER_FILE)))
    return str(pointer["build_id"])


def _reading[T](name: str, read: Callable[[], T | None]) -> T | None:
    try:
        return read()
    except Exception as exc:
        print(f"could not read the {name}: {exc!r}", file=sys.stderr)
        return None


def fingerprint(
    url: str, *, release_uri: str, catalogue_uri: str
) -> dict[str, str | list[str] | None]:
    served = _reading("served builds", lambda: served_builds(url)) or {}
    return {
        "deployed": _reading("deployed commit", lambda: deployed_commit(url)),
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
    parser.add_argument("--api-version", type=int, choices=(2,), default=2)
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
