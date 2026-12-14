"""`python -m dfo_apis.search.service.catalogue.verify` checks that the search catalogue build published at this
image's format root under `SEARCH_CATALOGUE_URI` loads and was built against the graph release
this image serves.

It loads the build `current.json` names, as the search surface does (`load_published`), reads
the release id the pointer under `GRAPH_RELEASE_URI` names at this image's graph release format,
as the job does (`pointed_release_id`), and logs one `search_catalogue_verify` line with its
outcome:

- `opened`, exit 0: the build loads and its `coverage_build_id` is the served release. The line
  names its version, key, build commit, start and release.
- `refused`, exit 1: `current.json` is malformed, or the build it names is missing, does not
  parse or includes another version or key. The line names the error.
- `no_uri`, exit 2: `SEARCH_CATALOGUE_URI` is unset.
- `no_pointer`, exit 3: no build is published at this image's format root.
- `release_mismatch`, exit 4: the build loads but was built against another release than the
  one the release pointer names. The line names both.
- `no_release`, exit 5: `GRAPH_RELEASE_URI` is unset or blank (`reason`
  `release_uri_missing`), or no release is published at this image's graph release format
  (`no_release`).

It checks which release a build read, not which run built it, so a deploy with a run that is
refused or fails passes on an earlier build of the same release. The deploy runs it as an
execution of the search catalogue job after the job's run, whatever that run's exit status,
before the services move (deploy/search-catalogue.md). On exit 4 the deploy runs the job
again and verify again, up to two more rounds, since a release published after the job's run
reads as a mismatch until a run builds it; any other exit, or a mismatch after the last round,
stops the deploy.
"""

from __future__ import annotations

import sys
from typing import Final

from dfo_apis.search.service.catalogue.artifact import (
    FORMAT_ROOT,
    CatalogueArtifactError,
    load_published,
    read_pointer,
)
from dfo_apis.search.service.catalogue.job import ReleaseUnavailable, pointed_release_id
from dfo_apis.search.service.catalogue.service import SearchCatalogueSettings
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.publication.uri import ArtifactUriError

OPENED: Final[int] = 0
REFUSED: Final[int] = 1
NO_URI: Final[int] = 2
NO_POINTER: Final[int] = 3
RELEASE_MISMATCH: Final[int] = 4
NO_RELEASE: Final[int] = 5


def main() -> int:
    uri = SearchCatalogueSettings().artifact_uri
    if uri is None:
        emit(
            "search_catalogue_verify",
            severity="ERROR",
            outcome="no_uri",
            detail="SEARCH_CATALOGUE_URI is not set",
        )
        return NO_URI
    try:
        pointer, generation = read_pointer(uri)
        if pointer is None and generation is None:
            emit(
                "search_catalogue_verify",
                severity="ERROR",
                outcome="no_pointer",
                format_root=FORMAT_ROOT,
            )
            return NO_POINTER
        artifact = load_published(uri)
    except (ArtifactUriError, CatalogueArtifactError) as exc:
        emit(
            "search_catalogue_verify",
            severity="ERROR",
            outcome="refused",
            format_root=FORMAT_ROOT,
            error=type(exc).__name__,
            detail=str(exc),
        )
        return REFUSED
    try:
        release_id = pointed_release_id()
    except ReleaseUnavailable as exc:
        emit(
            "search_catalogue_verify",
            severity="ERROR",
            outcome="no_release",
            format_root=FORMAT_ROOT,
            reason=exc.reason,
            detail=str(exc),
        )
        return NO_RELEASE
    if artifact.inputs.coverage_build_id != release_id:
        emit(
            "search_catalogue_verify",
            severity="ERROR",
            outcome="release_mismatch",
            format_root=FORMAT_ROOT,
            catalogue_version=artifact.catalogue_version,
            coverage_build_id=artifact.inputs.coverage_build_id,
            release_id=release_id,
        )
        return RELEASE_MISMATCH
    emit(
        "search_catalogue_verify",
        outcome="opened",
        format_root=FORMAT_ROOT,
        catalogue_version=artifact.catalogue_version,
        key=artifact.key,
        build_commit=artifact.inputs.build_commit,
        started_at=artifact.started_at.isoformat(),
        release_id=release_id,
    )
    return OPENED


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["NO_POINTER", "NO_RELEASE", "NO_URI", "OPENED", "REFUSED", "RELEASE_MISMATCH", "main"]
