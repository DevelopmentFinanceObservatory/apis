"""`python -m dfo_data_tools.release.jobs.verify` checks that the serving image opens the graph release
`GRAPH_RELEASE_URI`'s pointer names for this image's format, built from this image's inputs.

It reads the pointer once and opens the release it names as a serving process does at
startup, through `ReleaseService`, which builds the serving views and the origin view
(`build_release_views`, `release_origin`). It then compares the release's builder code hash and
declarations hash with the ones this image builds from: `dfo_data_tools.release.jobs.job.builder_code_hash`
and the hash of `dfo_data_tools.release.jobs.job.release_declarations` under the job's
`GRAPH_RELEASE_WITHHOLD_DATASETS`. The release matches when its manifest has both. Only when it
does not, verify reads the builder's state file, and the release matches when the file records
both as the last build of this release, as a build whose release id equals the serving one
records them (`dfo_data_tools.release.jobs.job.last_built_inputs`). It logs one `graph_release_verify` line
with its outcome:

- `opened`, exit 0: the release opens, its views build, and it matches this image's inputs, or
  the pointer has an operator override. The builder skips a pointer with an override,
  so verification opens that release regardless of the input check: one that does not match, or whose check fails, logs at
  `WARNING` with `inputs_match` false and the check's error, if any.
- `refused`, exit 1: the pointer is unreadable, or the release does not download, map or build
  its views. Without an operator override, also a refused withhold setting or, when the manifest
  does not match, a state file that is not a JSON object or whose `last_built` is not one. The
  line names the exception, and an input-check refusal, which an operator override clears, includes the same
  `override` as `stale_inputs`.
- `no_uri`, exit 2: `GRAPH_RELEASE_URI` is unset or blank.
- `no_pointer`, exit 3: no release is published for this image's format.
- `stale_inputs`, exit 4: the release opens but was built from another builder code hash or
  declarations hash, and the pointer has no operator override. The line gives the release's hashes, this
  image's, and the override: the `dfo_data_tools.release.jobs.hold set` command that has the pointer at the
  release, so the next verify opens it (deploy/graph-release.md).

The deploy runs it as an execution of the graph release job before the services move, and runs
one build when it fails (deploy/graph-release.md).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, release_uri
from dfo_data_tools.indexes.origin_catalogue.tables.schema import CATALOGUE_FORMAT_VERSION
from dfo_data_tools.platform.publication.jobs import emit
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
        # A hold can waive the builder input check, but cannot change which
        # pointer paths the candidate image actually reads.
        pins = os.environ.get("DFO_GRAPH_READER_FORMATS")
        if pins is not None:
            versions = {"release": FORMAT, "catalogue": CATALOGUE_FORMAT_VERSION}
            if json.loads(pins) != versions:
                raise ValueError(f"Update graph_reader_formats for this image to {versions}")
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
    """The release `pointed_id` with its views and origin view, opened as a serving process opens
    the pointer's, so the release checked is the one the pointer read named. `ReleaseService`
    asks for the pointer's release, `release_id` `None`, at construction."""

    def pinned(root_uri: str, *, local_dir: Path, release_id: str | None = None) -> LoadedRelease:
        return open_release(root_uri, local_dir=local_dir, release_id=release_id or pointed_id)

    with tempfile.TemporaryDirectory(prefix="graph-release-verify-") as scratch:
        service = ReleaseService(uri=uri, local_dir=Path(scratch), recheck_seconds=0, loader=pinned)
        return service.snapshot()


def _image_inputs() -> dict[str, str]:
    """The builder code hash and declarations hash this image builds a release from, as
    `dfo_data_tools.release.jobs.job` computes them."""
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
    """Whether `release` was built from `expected`: its manifest has them, or, only when it
    does not, the state file records them as the last build of `release`."""
    if _manifest_inputs(release) == expected:
        return True
    recorded = job.last_built_inputs(uri, release.release_id) or {}
    return {key: recorded.get(key) for key in expected} == expected


def _override(release: Release) -> str:
    """The command that has the pointer at `release`, which verification opens when the pointer has an override
    whatever the input check finds."""
    return f"python -m dfo_data_tools.release.jobs.hold set {release.release_id}"


def _refused(uri: str, exc: Exception, *, override: str | None = None) -> None:
    """Logs `refused`. Only an input-check refusal passes `override`, since a pointer override clears it and
    clears nothing that stops the release opening."""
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
