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
from the options. The observation-group statistics name no frame.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import rfc8785

from dfo_apis.datasets.frames.default_enrichment import KIND_COLUMNS

METADATA_KEY = "metadata"
"""Marks the rendering of an artifact a graph metadata read failed for
(`render.renditions.is_incomplete_rendering`). No other rendering carries it."""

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
