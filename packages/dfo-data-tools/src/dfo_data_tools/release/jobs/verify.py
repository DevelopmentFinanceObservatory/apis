"""`python -m dfo_data_tools.release.jobs.verify` checks that the serving image opens the release
the pointer names, built from this image's builder code and declarations.

The deploy runs it before the services move (deploy/graph-release.md). It logs one
`graph_release_verify` line and exits 0 `opened`, 1 `refused`, 2 `no_uri`, 3 `no_pointer` or 4
`stale_inputs`.

A pointer with an operator override opens even when its inputs do not match, since the builder skips
it.
"""

from __future__ import annotations

import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, release_uri
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.publication.reader_formats import check_reader_formats
from dfo_data_tools.release.format import (
    FORMAT,
    LoadedRelease,
    open_release,
    pointer_uri,
    read_pointer,
)
from dfo_data_tools.release.jobs import job
from dfo_data_tools.release.serving.service import Release, ReleaseService

OPENED: Final[int] = 0
REFUSED: Final[int] = 1
NO_URI: Final[int] = 2
NO_POINTER: Final[int] = 3
STALE_INPUTS: Final[int] = 4


def main() -> int:
    uri = release_uri()
    if uri is None:
        emit(
            "graph_release_verify",
            severity="ERROR",
            outcome="no_uri",
            detail=f"{URI_ENV_VAR} is not set",
        )
        return NO_URI
    try:
        # Pinning a release can waive the builder input check, and the candidate must still read the
        # pointer paths.
        check_reader_formats()
        pointer = read_pointer(uri)
        if pointer is None:
            emit(
                "graph_release_verify",
                severity="ERROR",
                outcome="no_pointer",
                format=FORMAT,
                pointer=pointer_uri(uri),
            )
            return NO_POINTER
        release = _open(uri, pointer.release_id)
    except Exception as exc:
        _refused(uri, exc)
        return REFUSED
    error: Exception | None = None
    expected: dict[str, str] = {}
    try:
        expected = _image_inputs()
        inputs_match = _matches(uri, release, expected)
    except Exception as exc:
        if pointer.hold is None:
            _refused(uri, exc, override=_override(release))
            return REFUSED
        error, inputs_match = exc, False
    if pointer.hold is None and not inputs_match:
        emit(
            "graph_release_verify",
            severity="ERROR",
            outcome="stale_inputs",
            format=FORMAT,
            release_id=release.release_id,
            release_inputs=_manifest_inputs(release),
            image_inputs=expected,
            override=_override(release),
        )
        return STALE_INPUTS
    emit(
        "graph_release_verify",
        severity="INFO" if inputs_match else "WARNING",
        outcome="opened",
        format=FORMAT,
        release_id=release.release_id,
        hold=pointer.hold,
        inputs_match=inputs_match,
        **({"error": type(error).__name__, "detail": str(error)} if error is not None else {}),
    )
    return OPENED


def _open(uri: str, pointed_id: str) -> Release:
    def pinned(root_uri: str, *, local_dir: Path, release_id: str | None = None) -> LoadedRelease:
        return open_release(root_uri, local_dir=local_dir, release_id=release_id or pointed_id)

    with tempfile.TemporaryDirectory(prefix="graph-release-verify-") as scratch:
        service = ReleaseService(uri=uri, local_dir=Path(scratch), recheck_seconds=0, loader=pinned)
        return service.snapshot()


def _image_inputs() -> dict[str, str]:
    declarations = job.release_declarations(job.WithholdSettings())
    return {
        "builder_code_hash": job.builder_code_hash(),
        "declarations_hash": declarations.declarations_hash(),
    }


def _manifest_inputs(release: Release) -> dict[str, str]:
    return {
        "builder_code_hash": release.manifest.builder_code_hash,
        "declarations_hash": release.manifest.declarations_hash,
    }


def _matches(uri: str, release: Release, expected: Mapping[str, str]) -> bool:
    """The state file counts too, since a build whose release id equals the serving one records its
    inputs only there.
    """
    if _manifest_inputs(release) == expected:
        return True
    recorded = job.last_built_inputs(uri, release.release_id) or {}
    return {key: recorded.get(key) for key in expected} == expected


def _override(release: Release) -> str:
    return f"python -m dfo_data_tools.release.jobs.hold set {release.release_id}"


def _refused(uri: str, exc: Exception, *, override: str | None = None) -> None:
    """Only an input-check refusal passes `override`, since an override clears nothing that stops
    the release opening.
    """
    emit(
        "graph_release_verify",
        severity="ERROR",
        outcome="refused",
        format=FORMAT,
        pointer=pointer_uri(uri),
        error=type(exc).__name__,
        detail=str(exc),
        **({"override": override} if override is not None else {}),
    )


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["NO_POINTER", "NO_URI", "OPENED", "REFUSED", "STALE_INPUTS", "main"]
