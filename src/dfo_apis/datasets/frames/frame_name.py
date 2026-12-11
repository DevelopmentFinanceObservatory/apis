"""The frame name of a linked file: the pair dfo-ai uses for the frame it reads from the file.

dfo-ai's data-mcp names a frame read from a manifest's artefact by a pair derived from the
manifest's `content_version` and the artefact (dfo-ai
`common.materialisation.frame_name.frame_ref_for`). `frame_version_for` is that rule:
`cv_` and the first 32 hex digits of the SHA-256 of the RFC 8785 form of
`{"columns": sorted, "content_version"}`, with `groupby`, its `by` sorted, when set,
`"without_party_totals": true` for the cut, the artefact's `enrichment_stamp` when the columns ask
for a party's kind, class or whole cells (`default_enrichment.KIND_COLUMNS`), and the artefact's
`artifact_digest`. A rendering with no columns, no groupby and no cut uses the version's pair.

data-mcp selects the artefact whose `rendering` equals its request's options, or an incomplete
twin whose `complete_rendering` does, and reads `columns`, `groupby` and `without_party_totals`
from the options. So `link_name` reads those members of the file's complete rendering. The
observation-group statistics name no frame.

This module imports nothing from the render or store modules, so `version_store` names each link
in the transaction that writes it (`version_store._insert_artifact`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, cast

import rfc8785

from dfo_apis.datasets.frames.default_enrichment import KIND_COLUMNS
from dfo_apis.datasets.wire.records.versions import RenderingName

METADATA_KEY = "metadata"
"""Marks the rendering of an artifact a graph metadata read failed for
(`render.incomplete_rendering`). No other rendering carries it."""

STATISTICS_RENDERING_KEY = "statistics"
STATISTICS_RENDERING_VALUE = "series"

WITHOUT_PARTY_TOTALS = "without_party_totals"


def complete_rendering(rendering: Mapping[str, object]) -> dict[str, object]:
    """`rendering` without `METADATA_KEY`: the rendering a request for the artefact matches."""
    return {key: value for key, value in rendering.items() if key != METADATA_KEY}


def is_statistics_rendering(rendering: Mapping[str, object]) -> bool:
    """Matches the `series-statistics/1` rendering key. Snapshot retrieval uses this to include
    statistics independently of the requested format."""
    return rendering.get(STATISTICS_RENDERING_KEY) == STATISTICS_RENDERING_VALUE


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
    keep_by_order: bool = False,
) -> str:
    """The `content_version` dfo-ai has the frame of the rendering of `columns`, `groupby` and
    the party-totals cut, read from the file `artifact_digest` of `content_version` under
    `enrichment_stamp`. It is `content_version` itself with no columns, groupby or cut, else
    `cv_` and 32 hex digits of the SHA-256 of the preimage the module states.

    `keep_by_order` keeps `groupby.by` in the order given, as dfo-ai's `frame_ref_for` does
    with its `keep_by_order`, for a frame named before data-mcp sorted the axes."""
    if not columns and groupby is None and not without_party_totals:
        return content_version
    preimage: dict[str, Any] = {"columns": sorted(columns), "content_version": content_version}
    if groupby is not None:
        by = list(groupby["by"]) if keep_by_order else sorted(groupby["by"])
        preimage["groupby"] = {**groupby, "by": by}
    if without_party_totals:
        preimage[WITHOUT_PARTY_TOTALS] = True
    if enrichment_stamp is not None and requests_kinds(columns):
        preimage["enrichment_stamp"] = enrichment_stamp
    if artifact_digest is not None:
        preimage["artifact_digest"] = artifact_digest
    return f"cv_{hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:32]}"


def _names(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    names = [item for item in cast("list[object]", value) if isinstance(item, str)]
    return names if len(names) == len(cast("list[object]", value)) else None


def link_name(
    *,
    spec_id: str,
    content_version: str,
    rendering: Mapping[str, object],
    artifact_digest: str,
    enrichment_stamp: str | None,
) -> RenderingName | None:
    """The name of the frame read from the file `artifact_digest` of `rendering`, listed under
    `{spec_id, content_version}` with `enrichment_stamp`, or `None` for the observation-group statistics
    and for a rendering whose `columns` is no list of names or whose `groupby.by` is no list of
    axis names, which name no frame."""
    rendering = complete_rendering(rendering)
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
    stamp = enrichment_stamp if requests_kinds(columns) else None
    return RenderingName(
        spec_id=spec_id,
        frame_version=frame_version_for(
            content_version=content_version,
            columns=columns,
            groupby=groupby,
            without_party_totals=cut,
            enrichment_stamp=stamp,
            artifact_digest=artifact_digest,
        ),
        content_version=content_version,
        rendering=projected,
        artifact_digest=artifact_digest,
        enrichment_stamp=stamp,
    )
