"""Repair the frame names of files linked before `datasets.rendering_name` existed.

Every link identifies the frame read from its file in the transaction that writes it
(`version_store._insert_artifact`, `version_store._insert_link_name`, `frame_name.link_name`),
with the digest that transaction leaves linked and the link's enrichment stamp, so a file is
never linked without its name. The first link or mint to write a name dates it.

A file linked before migration 0061 created the table has no name. Two doors repair it, each
recording the name of every data artefact the manifest it answers lists
(`record_rendering_names`, `VersionRecordWriter.record_rendering_names`) before it answers,
under the digests and stamps that manifest lists:

- the mint door (`doors.mint`, through `named`), head hits included, for a mint answered at
  once.
- the operations poll (`doors.meta`), for a mint answered 202.

The definition door's `GET` and the frame refresh door do not repair a file linked before 0061.
data-mcp reads frames through the mint, the poll and the snapshot door.

A name includes the stamp of the code index the file was linked under. Once the code index moves,
a listing shows that file with no stamp, from which data-mcp derives a different name; the mint
or poll repair writes that name when it lists the file.

Migration 0061 must be applied before traffic reaches an image that uses the table: a link
written without it fails, and its door answers 503. `GET
/api/datasets/{spec_id}/renderings/{frame_version}` (`doors.versions`) reads the row for a frame
pair. `tests/apis/datasets/rendering_name_vectors.json` lists names dfo-ai's rule gave, and
`test_rendering_names` pins `frame_name` to them.
"""

from __future__ import annotations

from collections.abc import Callable

from dfo_apis.datasets.frames.frame_name import link_name
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.wire.models.manifest import ArtifactEntryModel, Manifest
from dfo_apis.datasets.wire.records.versions import RenderingName, VersionRecordWriter


def rendering_name(
    artifact: ArtifactEntryModel, *, spec_id: str, content_version: str
) -> RenderingName | None:
    """The name of the frame read from `artifact`, listed under `{spec_id, content_version}`
    (`frame_name.link_name`), under the digest and stamp the entry states."""
    return link_name(
        spec_id=spec_id,
        content_version=content_version,
        rendering=artifact.rendering,
        artifact_digest=artifact.artifact_digest,
        enrichment_stamp=artifact.enrichment_stamp,
    )


def rendering_names(manifest: Manifest) -> tuple[RenderingName, ...]:
    """The name of each data artefact `manifest` lists (`rendering_name`), once per name, the
    first artefact listed under a name naming it."""
    spec_id = manifest.definition.spec_id
    named: dict[str, RenderingName] = {}
    for artifact in manifest.artifacts:
        name = rendering_name(artifact, spec_id=spec_id, content_version=manifest.content_version)
        if name is not None:
            named.setdefault(name.frame_version, name)
    return tuple(named.values())


def record_rendering_names(manifest: Manifest, *, writer: VersionRecordWriter) -> None:
    """Record the name of each data artefact `manifest` lists (`rendering_names`), timed under
    the call's `name_record` phase. A manifest listing no data artefact writes nothing.

    Raises:
        DatasetsStoreUnavailable: The store failed."""
    names = rendering_names(manifest)
    if names:
        with phase("name_record"):
            writer.record_rendering_names(names)


def named[T](fn: Callable[..., T], *, writer: VersionRecordWriter) -> Callable[..., T]:
    """`fn`, whose `Manifest` results have the names of their data artefacts recorded by
    `writer` before they are returned (`record_rendering_names`). Other results pass through
    unchanged."""

    def call(*args: object, **kwargs: object) -> T:
        result = fn(*args, **kwargs)
        if isinstance(result, Manifest):
            record_rendering_names(result, writer=writer)
        return result

    return call
