"""How an analysis root's frame is named, and what its record keeps."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import rfc8785

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.frames.default_enrichment import (
    KIND_COLUMNS,
    coverage_roles,
    with_default_enrichment,
)
from dfo_apis.datasets.models.manifest import CoverageModel
from dfo_apis.datasets.wire.records.versions import RENDER_FORMAT, SUM_RULE, sums

__all__ = [
    "frame_ref_for",
    "record_options",
    "requests_kinds",
]


def requests_kinds(columns: Sequence[str]) -> bool:
    return not set(KIND_COLUMNS).isdisjoint(columns)


def frame_ref_for(
    *,
    spec_id: str,
    content_version: str,
    columns: Sequence[str],
    groupby: Mapping[str, Any] | None = None,
    without_party_totals: bool = False,
    enrichment_stamp: str | None,
) -> FrameRef:
    """The pair that names a frame read from a dataset version in one rendering: the version's pair
    when nothing is rendered, else a `cv_` hash.

    The render format and sum rule enter the hash because `content_version` does not record them for
    cells decoded or summed at render. A requested party-totals cut is named even when it leaves
    nothing out, since the two replay differently once the data has party totals.

    data-mcp names frames by a different key, without render format or sum rule, by design. Join the
    services on a root's identity and options, never on a frame pair.
    """
    return frame_ref_under(
        spec_id=spec_id,
        content_version=content_version,
        columns=columns,
        groupby=groupby,
        without_party_totals=without_party_totals,
        enrichment_stamp=enrichment_stamp,
        render_format=RENDER_FORMAT,
        sum_rule=SUM_RULE,
    )


def frame_ref_under(
    *,
    spec_id: str,
    content_version: str,
    columns: Sequence[str],
    groupby: Mapping[str, Any] | None,
    without_party_totals: bool,
    enrichment_stamp: str | None,
    render_format: str | None,
    sum_rule: str | None,
) -> FrameRef:
    """`frame_ref_for` under a given render format and sum rule. `None` leaves the member out, which
    is how stored recipes named roots before names included them.
    """
    if not columns and groupby is None and not without_party_totals:
        return FrameRef(spec_id=spec_id, content_version=content_version)
    preimage: dict[str, Any] = {"columns": sorted(columns), "content_version": content_version}
    if groupby is not None:
        preimage["groupby"] = {**groupby, "by": sorted(groupby["by"])}
    if without_party_totals:
        preimage["without_party_totals"] = True
    if enrichment_stamp is not None and requests_kinds(columns):
        preimage["enrichment_stamp"] = enrichment_stamp
    if columns and render_format is not None:
        preimage["render_format"] = render_format
    if sum_rule is not None and sums(preimage):
        preimage["sum_rule"] = sum_rule
    digest = hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:32]
    return FrameRef(spec_id=spec_id, content_version=f"cv_{digest}")


def record_options(options: Mapping[str, Any], *, coverage: CoverageModel) -> dict[str, Any]:
    """`options` with an `enrichment: "default"` replaced by the columns it resolves to, or dropped."""
    resolved: dict[str, Any] = {}
    for key, value in options.items():
        if key != "enrichment":
            resolved[key] = value
        elif columns := with_default_enrichment(None, roles=coverage_roles(coverage)):
            resolved["columns"] = columns
    return resolved


def reads_file(options: Mapping[str, Any]) -> bool:
    return bool(options.get("columns"))
