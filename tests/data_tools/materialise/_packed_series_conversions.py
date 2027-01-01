from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from dfo_data_tools.materialise.conversion.series_conversion import (
    RoleTuple,
    SeriesConversion,
    SeriesKey,
    record_entry,
)


def pack_series_conversions(
    conversions: Mapping[SeriesKey, SeriesConversion],
) -> dict[str, object]:
    """Each list is in order of first appearance over the series sorted by key."""
    positions: dict[str, dict[object, int]] = {"stat_vars": {}, "roles": {}, "records": {}}

    def position(kind: str, value: object) -> int:
        return positions[kind].setdefault(value, len(positions[kind]))

    series = [
        [position("stat_vars", stat_var), position("roles", roles), position("records", record)]
        for (stat_var, roles), record in sorted(conversions.items())
    ]
    return {
        "stat_vars": list(positions["stat_vars"]),
        "roles": [[list(pair) for pair in cast(RoleTuple, roles)] for roles in positions["roles"]],
        "records": [
            record_entry(cast(SeriesConversion, record)) for record in positions["records"]
        ],
        "series": series,
    }
