"""How an analysis root's frame is named, and what its record keeps (`record_options`).

The frame is named by the pair `frame_ref_for` derives from the columns, the groupby and the
party-totals cut, and for a frame-layout file from the render format its cells were written
under (`versions.RENDER_FORMAT`), and for a sum from the rule that added it
(`versions.SUM_RULE`), so two renderings of one version are two frames.

A root that leaves `columns` to the default is read with the version's default enrichment
(`default_enrichment`): the root asks the mint for `enrichment: "default"`, which resolves the
columns from the roles the version's frame has, and its record keeps the resolved `columns`
(`record_options`). The verbs read them to keep group totals out of a sum or rank and to rank
places at one level.
"""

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
from dfo_apis.datasets.wire.models.manifest import CoverageModel
from dfo_apis.datasets.wire.records.versions import RENDER_FORMAT, SUM_RULE, sums

__all__ = [
    "frame_ref_for",
    "record_options",
    "requests_kinds",
]


def requests_kinds(columns: Sequence[str]) -> bool:
    """Whether `columns` asks for a flow party's kind, class or whole cells."""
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
    """The pair a frame of `columns`, `groupby` and the party-totals cut read from the version
    `{spec_id, content_version}` is named by: the version's pair with none of them, else
    `cv_` and 32 hex digits of the SHA-256 of the RFC 8785 form of `{"columns": sorted,
    "content_version"}`, with `groupby` when set, its `by` sorted, `"without_party_totals":
    true` when the cut is asked for, the `enrichment_stamp` of its file when the columns ask
    for kinds, `"render_format": versions.RENDER_FORMAT` when `columns` is not empty, and
    `"sum_rule": versions.SUM_RULE` when `groupby` is set (`versions.sums`).

    data-mcp names a frame by another pair, from the columns, the content version, the
    groupby, the cut, the enrichment stamp and the digest of the file it read, with no render
    format or sum rule (dfo-ai `common.materialisation.frame_name.frame_ref_for`). The two
    keys differ by design: data-mcp reads neither of this build's constants, and this build
    has no file digest for a deferred root (`LiveRootSource._deferred`). A join across the
    services keys on a root's identity (`dfo_analysis_engine.spec.recipe.root_identity`) and
    options, never on a frame pair.

    The pair names what a recipe replays: a cut that leaves nothing out serves its base
    version, and the frame read with it is still named apart from the frame read without it,
    since the two replay differently once the data has party totals. A root with `columns`
    reads its frame-layout file, whose decoded `stat_var_<code_system>` and party-kind cells
    are the render format's, so a frame rendered under another format is another frame. The
    other roots read a stored frame, which a format change gives a new `content_version`
    (`render.DerivedVersion`) or leaves as it is. A summed frame's cells are added by the sum
    rule, as its file's link key and its version's link stamp record it
    (`version_store.rendering_key`, `versions.link_stamp`), and a frame-layout file or a cut
    version's sums are added at render, where its `content_version` does not record them, so a
    frame summed under another rule is another frame."""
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
    """The pair `frame_ref_for` names a frame by when frame-layout files are written in
    `render_format` and sums are added by `sum_rule`. `None` for either names it as a root was
    named before its name included one, with no `render_format` or `sum_rule` member, so a
    stored recipe's root names the format and sum rule of the file it read
    (`recipe_replay.StoredRootSource`)."""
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
    """`options` as a root's record keeps them once read from a version of `coverage`: an
    `enrichment: "default"` replaced in place by the `columns` it resolves to
    (`default_enrichment.with_default_enrichment`), or dropped when it resolves to none."""
    resolved: dict[str, Any] = {}
    for key, value in options.items():
        if key != "enrichment":
            resolved[key] = value
        elif columns := with_default_enrichment(None, roles=coverage_roles(coverage)):
            resolved["columns"] = columns
    return resolved


def _reads_file(options: Mapping[str, Any]) -> bool:
    """Whether a root read with `options` reads its rendering's frame-layout file, which one
    naming columns does, where one naming none reads its version's stored frame
    (`LiveRootSource._resolved`)."""
    return bool(options.get("columns"))
