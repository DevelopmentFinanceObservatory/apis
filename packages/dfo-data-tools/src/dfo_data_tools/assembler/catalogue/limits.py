"""Provisional resource maximums enforced by the assembler core."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from dfo_data_tools.description.text.names import shared_room
from dfo_data_tools.platform.wire.codes import RegisteredLimitName

if TYPE_CHECKING:
    from dfo_data_tools.assembler.catalogue import CatalogueRelease


class Limit(NamedTuple):
    name: RegisteredLimitName
    cap: int


COMPONENT_SERIES_LIMIT = Limit(name="MAX_SERIES_PER_COMPONENT", cap=24)
"""Series one component may resolve, no looser than the chart schemas allow. A line chart has a
lower cap.
"""


def line_chart_limit(release: CatalogueRelease) -> Limit:
    return Limit(name="MAX_LINE_CHART_SERIES", cap=release.line_chart_max_series)


def table_rows_limit(release: CatalogueRelease) -> Limit:
    return Limit(name="MAX_TABLE_ROWS", cap=release.table_max_rows)


def points_per_series_limit(release: CatalogueRelease) -> Limit:
    """Periods a window may span, for every member, tables included."""
    return Limit(name="MAX_POINTS_PER_SERIES", cap=release.max_points_per_series)


def chart_limits(release: CatalogueRelease) -> dict[RegisteredLimitName, int]:
    """The cap of each limit a chart's select and window can reach, keyed by its refusal
    `limit_name`.

    `MAX_ENVELOPE_BYTES` depends on label bytes a client cannot count, so it is left out.
    """
    limits = (
        line_chart_limit(release),
        COMPONENT_SERIES_LIMIT,
        table_rows_limit(release),
        points_per_series_limit(release),
    )
    return {limit.name: limit.cap for limit in limits}


MAX_SELECTORS = 16
LABEL_MAX = 200
"""Code points kept of every label."""

MAX_ENVELOPE_BYTES = 2 * 1024 * 1024
"""UTF-8 bytes of `component` and `provenance` as compact JSON. Readback trusts revisions stored
before this limit.
"""


def joined_label(*parts: str, joiner: str) -> str:
    """Joins within `LABEL_MAX` by shortening the longest parts, so every part stays in the label."""
    return joiner.join(shared_room(parts, LABEL_MAX - len(joiner) * (len(parts) - 1)))


MAX_INTENT_BYTES = 65_536
"""Checked before schema validation."""

PER_DIMENSION_LISTING_CAP = 50
FACT_SUMMARY_SERIES_CAP = 12
FACT_SUMMARY_TOKEN_CAP = 2_000
"""Estimated as `len(text) // 4`, to avoid a tokenizer dependency."""
