"""Check that the published search catalogue build loads and was built against the served graph
release: `python -m search.catalogue.verify`.

The deploy runs it before the services move and acts on the exit code: 4 (release mismatch) is
retried after another job run, and any other non-zero code stops the deploy
(deploy/search-catalogue.md). It checks which release a build read, not which run built it, so a
refused or failed run passes on an earlier build of the same release.
"""

from __future__ import annotations

import sys
from typing import Final

from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.publication.uri import ArtifactUriError
from search.catalogue.artifact import (
    FORMAT_ROOT,
    CatalogueArtifactError,
    load_published,
    read_pointer,
)
from search.catalogue.job import ReleaseUnavailable, pointed_release_id
from search.catalogue.service import SearchCatalogueSettings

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
