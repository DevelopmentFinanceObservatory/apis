"""The `datasets.delivery` line of each `/v2` route that serves a dataset.

Every caller that gets a version writes it, since a client that has its rows reads no more. A
`background` request and a `HEAD` deliver nothing and write none.
"""

from __future__ import annotations

from collections.abc import Mapping

from fastapi import Response

from dfo_apis.datasets.runtime.delivery import Delivery, delivery_measures, log_delivery
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.v2.head import read_method

VERSION_REQUEST = "version_request"
CALCULATION_REQUEST = "calculation_request"
"""`VERSION_REQUEST` for a version made from others, so that a count of data read can leave
calculations out.
"""


def note_version(event: Delivery, version: Version, *, measures: bool = False) -> None:
    event.content_version = version.version_id
    coverage = version.facts.get("coverage")
    if isinstance(coverage, Mapping) and type(rows := coverage.get("rows")) is int:
        event.rows_available = rows
    if type(series := version.facts.get("series_total")) is int:
        event.series_count = series
    trace = version.record.trace
    if trace is not None and (refs := delivery_measures(trace)) is not None:
        event.measure_count = len(refs)
        if measures:
            event.measures = refs


def delivered(response: Response, *, door: str, event: Delivery) -> Response:
    event.revalidated = response.status_code == 304
    if event.revalidated:
        event.rows_served = 0
    if read_method() == "GET":
        log_delivery(door, event)
    return response


def version_requested(version: Version) -> None:
    event = Delivery(spec_id=version.dataset_id, rows_served=0)
    note_version(event, version, measures=True)
    log_delivery(CALCULATION_REQUEST if version.inputs else VERSION_REQUEST, event)


__all__ = [
    "CALCULATION_REQUEST",
    "VERSION_REQUEST",
    "delivered",
    "note_version",
    "version_requested",
]
