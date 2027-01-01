"""The frame name of a linked file, which must match the pair dfo-ai's data-mcp derives in
`common.materialisation.frame_name.frame_ref_for`.

A rendering with no columns, groupby or cut uses the version's pair.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import rfc8785

from dfo_apis.datasets.frames.default_enrichment import KIND_COLUMNS

METADATA_KEY = "metadata"
"""Marks the rendering of an artifact whose graph metadata read failed. No other rendering has it.
"""

STATISTICS_RENDERING_KEY = "statistics"
STATISTICS_RENDERING_VALUE = "series"

WITHOUT_PARTY_TOTALS = "without_party_totals"


def complete_rendering(rendering: Mapping[str, object]) -> dict[str, object]:
    """The rendering a request for the artifact matches."""
    return {key: value for key, value in rendering.items() if key != METADATA_KEY}


def is_statistics_rendering(rendering: Mapping[str, object]) -> bool:
    return rendering.get(STATISTICS_RENDERING_KEY) == STATISTICS_RENDERING_VALUE


def requests_kinds(columns: Sequence[str]) -> bool:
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
    """The `content_version` dfo-ai gives the frame of a rendering read from a file.

    `keep_by_order` keeps `groupby.by` as given, for a frame named before data-mcp sorted the axes.
    """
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
