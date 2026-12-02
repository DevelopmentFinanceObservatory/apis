"""The frame names of the data artifacts a mint lists, recorded before the mint answers.

dfo-ai's data-mcp holds a frame read from a manifest's artifact under a pair it derives from the
manifest's `content_version` and the artifact (dfo-ai
`common.materialisation.frame_name.frame_ref_for`). `frame_version_for` implements that rule. The
name is `cv_` and the first 32 hex digits of the SHA-256 of the RFC 8785 form of
`{"columns": sorted, "content_version"}`, with `groupby`, its `by` sorted, when set,
`"without_party_totals": true` for the cut, the artifact's `enrichment_stamp` when the columns ask
for a party's kind, class or whole cells (`default_enrichment.KIND_COLUMNS`), and the artifact's
`artifact_digest`. A rendering with no columns, no groupby and no cut is named by the version's
own pair. `tests/datasets_api/rendering_name_vectors.json` holds names dfo-ai's rule gave, and
`test_rendering_names` pins this rule to them.

data-mcp selects the artifact whose `rendering` equals its request's options, or an incomplete
twin whose `complete_rendering` does, and reads `columns`, `groupby` and `without_party_totals`
from the options. So `rendering_name` reads those members of the artifact's complete rendering.
The series statistics name no frame.

Every door that links a data file, and the mint door, records the name of each data artifact it
lists (`record_rendering_names`, `VersionRecordWriter.record_rendering_names`) in its own
transaction, with the digests and stamps the answer lists, before it answers:

- the mint door (`doors.mint`, through `named`), for a mint answered at once, a head hit
  included, so a file linked before names were recorded gains its row when a mint lists it;
- the operations poll (`doors.meta`), for a mint answered 202, since the poll answers the done
  manifest from a fresh snapshot read, which may list a file the worker did not;
- the definition door's `GET /api/datasets/{id}` (`doors.definition`) on the work executor, for
  a format or layout it renders and a rebuild;
- the frame refresh door (`doors.refresh`), for each rendering it links under the frame it
  answers with, read from the manifest `current.head_rendering` returns.

Three doors write nothing. The definition door's `GET` answered from the head on the read
executor links no file, and no dfo-ai reader names a frame from its answer. The snapshot door
(`GET /api/datasets/{id}/{content_version}`) lists only files one of those doors linked and
named. The definition door's `/options` routes render no format: a rebuild there links the
canonical frame file and the series statistics alone, and data-mcp reads a frame from neither.

A reader that finds no record of a frame pair in dfo-ai's frame store reads the row through
`GET /api/datasets/{spec_id}/renderings/{frame_version}` (`doors.versions`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import rfc8785

from datasets_api.default_enrichment import KIND_COLUMNS
from datasets_api.manifest_models import ArtifactEntryModel, Manifest
from datasets_api.render import complete_rendering, is_statistics_rendering
from datasets_api.timings import phase
from datasets_api.versions import RenderingName, VersionRecordWriter

WITHOUT_PARTY_TOTALS = "without_party_totals"


def requests_kinds(columns: Sequence[str]) -> bool:
    """Whether `columns` asks for a flow party's kind, class or whole cells."""
    return not set(KIND_COLUMNS).isdisjoint(columns)


def frame_version_for(
    *,
    content_version: str,
    columns: Sequence[str],
    groupby: Mapping[str, Any] | None,
    without_party_totals: bool,
    enrichment_stamp: str | None,
    artifact_digest: str | None,
) -> str:
    """The `content_version` dfo-ai holds the frame of the rendering of `columns`, `groupby` and
    the party-totals cut, read from the file `artifact_digest` of `content_version` under
    `enrichment_stamp`. It is `content_version` itself with no columns, groupby or cut, else
    `cv_` and 32 hex digits of the SHA-256 of the preimage the module states."""
    if not columns and groupby is None and not without_party_totals:
        return content_version
    preimage: dict[str, Any] = {"columns": sorted(columns), "content_version": content_version}
    if groupby is not None:
        preimage["groupby"] = {**groupby, "by": sorted(groupby["by"])}
    if without_party_totals:
        preimage[WITHOUT_PARTY_TOTALS] = True
    if enrichment_stamp is not None and requests_kinds(columns):
        preimage["enrichment_stamp"] = enrichment_stamp
    if artifact_digest is not None:
        preimage["artifact_digest"] = artifact_digest
    return f"cv_{hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:32]}"


def rendering_name(
    artifact: ArtifactEntryModel, *, spec_id: str, content_version: str
) -> RenderingName | None:
    """The name of the frame read from `artifact`, listed under `{spec_id, content_version}`,
    or `None` for the series statistics and for a rendering whose `columns` is no list of names
    or whose `groupby.by` is no list of axis names, which name no frame."""
    rendering = complete_rendering(artifact.rendering)
    if is_statistics_rendering(rendering):
        return None
    columns = _names(rendering.get("columns", []))
    groupby = rendering.get("groupby")
    if columns is None or (
        groupby is not None
        and (not isinstance(groupby, Mapping) or _names(groupby.get("by")) is None)
    ):
        return None
    groupby = cast("Mapping[str, Any] | None", groupby)
    cut = rendering.get(WITHOUT_PARTY_TOTALS) is True
    projected: dict[str, object] = {}
    if columns:
        projected["columns"] = columns
    if groupby is not None:
        projected["groupby"] = dict(groupby)
    if cut:
        projected[WITHOUT_PARTY_TOTALS] = True
    if not projected:
        return RenderingName(
            spec_id=spec_id,
            frame_version=content_version,
            content_version=content_version,
            rendering={},
            artifact_digest=None,
            enrichment_stamp=None,
        )
    stamp = artifact.enrichment_stamp if requests_kinds(columns) else None
    return RenderingName(
        spec_id=spec_id,
        frame_version=frame_version_for(
            content_version=content_version,
            columns=columns,
            groupby=groupby,
            without_party_totals=cut,
            enrichment_stamp=stamp,
            artifact_digest=artifact.artifact_digest,
        ),
        content_version=content_version,
        rendering=projected,
        artifact_digest=artifact.artifact_digest,
        enrichment_stamp=stamp,
    )


def _names(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    names = [item for item in cast("list[object]", value) if isinstance(item, str)]
    return names if len(names) == len(cast("list[object]", value)) else None


def rendering_names(manifest: Manifest) -> tuple[RenderingName, ...]:
    """The name of each data artifact `manifest` lists (`rendering_name`), once per name, the
    first artifact listed under a name naming it."""
    spec_id = manifest.definition.spec_id
    named: dict[str, RenderingName] = {}
    for artifact in manifest.artifacts:
        name = rendering_name(artifact, spec_id=spec_id, content_version=manifest.content_version)
        if name is not None:
            named.setdefault(name.frame_version, name)
    return tuple(named.values())


def record_rendering_names(manifest: Manifest, *, writer: VersionRecordWriter) -> None:
    """Record the name of each data artifact `manifest` lists (`rendering_names`), timed under
    the call's `name_record` phase. A manifest listing no data artifact writes nothing.

    Raises:
        DatasetsStoreUnavailable: The store failed."""
    names = rendering_names(manifest)
    if names:
        with phase("name_record"):
            writer.record_rendering_names(names)


def named[T](fn: Callable[..., T], *, writer: VersionRecordWriter) -> Callable[..., T]:
    """`fn`, whose `Manifest` results have the names of their data artifacts recorded by
    `writer` before they are returned (`record_rendering_names`). Other results pass through
    unchanged."""

    def call(*args: object, **kwargs: object) -> T:
        result = fn(*args, **kwargs)
        if isinstance(result, Manifest):
            record_rendering_names(result, writer=writer)
        return result

    return call
