"""Provisional resource maximums enforced by the assembler core."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from dfo_data_tools.platform.wire.codes import RegisteredLimitName

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dfo_data_tools.assembler.catalogue import CatalogueRelease


class Limit(NamedTuple):
    """A cap the assembler checks, and the `limit_name` a refusal of it names."""

    name: RegisteredLimitName
    cap: int


COMPONENT_SERIES_LIMIT = Limit(name="MAX_SERIES_PER_COMPONENT", cap=24)
"""Series one component may resolve, the assembler's own policy and no looser than the series
the catalogue's chart schemas can hold (`CatalogueRelease.chart_max_series`, which a release
must hold at least this many of to build). `resolve.resolve_selectors` counts the series a
select resolves against it once every binding resolves, on every write and render but a line
chart's write held to its own cap.

A line chart draws fewer. Its cap is `CatalogueRelease.line_chart_max_series`, the catalogue's
limit on its select array. A write that creates a line chart or changes its select is counted
against that cap in place of this one (`resolve_selectors`'s `limit`), and its refusal reports
`MAX_LINE_CHART_SERIES`."""


def line_chart_limit(release: CatalogueRelease) -> Limit:
    """The line chart's observation group cap, the `maxItems` of the catalogue's `line_chart` select
    array (`CatalogueRelease.line_chart_max_series`)."""
    return Limit(name="MAX_LINE_CHART_SERIES", cap=release.line_chart_max_series)


def table_rows_limit(release: CatalogueRelease) -> Limit:
    """A table's row cap, the `maxItems` of the catalogue's `table` component rows
    (`CatalogueRelease.table_max_rows`), checked before binding."""
    return Limit(name="MAX_TABLE_ROWS", cap=release.table_max_rows)


def points_per_series_limit(release: CatalogueRelease) -> Limit:
    """The periods a window may span at the frame's grain, for every member, tables
    included: the `maxItems` of the line and bar chart observation group points
    (`CatalogueRelease.max_points_per_series`), which a release must state alike to build.
    Checked on the window before binding."""
    return Limit(name="MAX_POINTS_PER_SERIES", cap=release.max_points_per_series)


def chart_limits(release: CatalogueRelease) -> dict[RegisteredLimitName, int]:
    """The cap of each limit a chart's select and window can reach under `release`, keyed by
    the `limit_name` a refusal of it states: the same `Limit` objects the write path checks.

    The catalogue's schemas three caps (`MAX_LINE_CHART_SERIES`, `MAX_TABLE_ROWS`,
    `MAX_POINTS_PER_SERIES`). The assembler's policy owns `MAX_SERIES_PER_COMPONENT`
    (`COMPONENT_SERIES_LIMIT`), no looser than the chart schemas' `series` cap
    (`CatalogueRelease.chart_max_series`).

    The other registered names are left out. `MAX_ENVELOPE_BYTES` depends on label bytes a
    client cannot count. `MAX_SELECTORS` bounds the selectors one select normalises to, and
    `MAX_INTENT_BYTES` the raw bytes of the posted intent."""
    limits = (
        line_chart_limit(release),
        COMPONENT_SERIES_LIMIT,
        table_rows_limit(release),
        points_per_series_limit(release),
    )
    return {limit.name: limit.cap for limit in limits}


MAX_SELECTORS = 16
"""Maximum selector count, checked before matching frame rows.

The write path currently normalizes `select` to one selector."""

LABEL_MAX = 200
"""Code points kept of every label a payload or its provenance carries, unit labels included."""

MAX_ENVELOPE_BYTES = 2 * 1024 * 1024
"""UTF-8 bytes allowed for `component` and `provenance`, using compact JSON with
`ensure_ascii=False`. Checked after minting and again on an in-transaction
rebuild, before the write.

The four envelope scalars add under 200 bytes. Replies also carry a fact
summary capped at 2,000 approximate tokens. Readback trusts revisions stored
before this limit. A 2,000-row table with 200-character ASCII labels
uses about 1.24 MB. `LABEL_MAX` counts code points. Repeated multi-byte
labels can reach 9.6 MB. Unit labels are cut at `LABEL_MAX`. A source's `url` is
copied at full length."""


def joined_label(*parts: str, joiner: str) -> str:
    """Joins `parts` with `joiner` within `LABEL_MAX`, so every part and every joiner stays in
    the label.

    A join over `LABEL_MAX` shortens its longest parts to one shared length. A shorter part
    keeps its text, and the later of the shortened parts take any code points left over."""
    return joiner.join(fitted(parts, room=LABEL_MAX - len(joiner) * (len(parts) - 1)))


def fitted(parts: Sequence[str], *, room: int) -> list[str]:
    """`parts` within `room` characters together, shortened as `joined_label` says."""
    shortened = len(parts)
    for length in sorted(map(len, parts)):
        if length * shortened > room:
            break
        room -= length
        shortened -= 1
    else:
        return list(parts)
    share, spare = divmod(room, shortened)
    kept: list[str] = []
    for part in parts:
        if len(part) > share:
            shortened -= 1
            part = part[: share + (shortened < spare)]
        kept.append(part)
    return kept


MAX_INTENT_BYTES = 65_536
"""Raw intent bytes, checked by the pipeline before schema validation."""

PER_DIMENSION_LISTING_CAP = 50
"""Distinct values `frame_view.compute_structural_view` lists per
dimension before truncating and reporting the full count in the tail's
place instead."""

FACT_SUMMARY_SERIES_CAP = 12
"""Series a `WriteReply.fact_summary` lists individually before folding the
remainder into a cut count."""

FACT_SUMMARY_TOKEN_CAP = 2_000
"""Approximate token budget for one `WriteReply.fact_summary`, estimated as
`len(text) // 4` -- coarse on purpose, to avoid a tokenizer dependency for a
provisional cap."""
