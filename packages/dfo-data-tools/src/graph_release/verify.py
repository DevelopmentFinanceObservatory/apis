"""`python -m graph_release.verify` checks that the serving image opens the graph release
`GRAPH_RELEASE_URI`'s pointer names for this image's format, built from this image's inputs.

It reads the pointer once and opens the release it names as a serving process does at startup,
through `ReleaseService`, which builds the serving views and the origin view (`build_release_views`, `release_origin`). It then
compares the release's builder code hash and declarations hash with the ones this image builds
from: `graph_release.job.builder_code_hash` and the hash of `graph_release.job.release_declarations`
under the job's `GRAPH_RELEASE_WITHHOLD_DATASETS`. The release matches when its manifest holds
both, or when the builder's state file records them as the last build of this release, as a
build whose release id equals the serving one records them (`graph_release.job.last_built_inputs`).
It logs one `graph_release_verify` line with its outcome:

- `opened`, exit 0: the release opens, its views build, and it matches this image's inputs or
  the pointer is held. A held release that does not match logs at `WARNING` with
  `inputs_match` false, since the builder builds nothing while the pointer is held.
- `refused`, exit 1: the pointer is unreadable, the release does not download, map or build its
  views, the withhold setting is refused, or the state file is not a JSON object. The line names
  the exception.
- `no_uri`, exit 2: `GRAPH_RELEASE_URI` is unset or blank.
- `no_pointer`, exit 3: no release is published for this image's format.
- `stale_inputs`, exit 4: the release opens but was built from another builder code hash or
  declarations hash. The line gives the release's hashes, this image's, and the override: the
  `graph_release.hold set` command that holds the pointer at the release, so the next verify
  opens it (deploy/graph-release.md).

The deploy runs it as an execution of the graph release job before the services move, and runs
one build when it fails (deploy/graph-release.md).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Final

from artifact_publication.jobs import emit
from graph_release import job
from graph_release.context import URI_ENV_VAR, release_uri
from graph_release.format import FORMAT, LoadedRelease, open_release, pointer_uri, read_pointer
from graph_release.service import ReleaseService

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
        pointed_id = pointer.release_id

        def pointed(
            root_uri: str, *, local_dir: Path, release_id: str | None = None
        ) -> LoadedRelease:
            # The release the pointer read above names, so the hold and the release agree.
            return open_release(root_uri, local_dir=local_dir, release_id=pointed_id)

        with tempfile.TemporaryDirectory(prefix="graph-release-verify-") as scratch:
            release = ReleaseService(
                uri=uri, local_dir=Path(scratch), recheck_seconds=0, loader=pointed
            ).snapshot()
        declarations = job.release_declarations(job.WithholdSettings())
        expected = {
            "builder_code_hash": job.builder_code_hash(),
            "declarations_hash": declarations.declarations_hash(),
        }
        found = {
            "builder_code_hash": release.manifest.builder_code_hash,
            "declarations_hash": release.manifest.declarations_hash,
        }
        recorded = job.last_built_inputs(uri, release.release_id) or {}
        inputs_match = expected in (found, {key: recorded.get(key) for key in expected})
    except Exception as exc:
        emit(
            "graph_release_verify",
            severity="ERROR",
            outcome="refused",
            format=FORMAT,
            pointer=pointer_uri(uri),
            error=type(exc).__name__,
            detail=str(exc),
        )
        return REFUSED
    if not inputs_match and pointer.hold is None:
        emit(
            "graph_release_verify",
            severity="ERROR",
            outcome="stale_inputs",
            format=FORMAT,
            release_id=release.release_id,
            release_inputs=found,
            image_inputs=expected,
            override=f"python -m graph_release.hold set {release.release_id}",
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
    )
    return OPENED


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["NO_POINTER", "NO_URI", "OPENED", "REFUSED", "STALE_INPUTS", "main"]
