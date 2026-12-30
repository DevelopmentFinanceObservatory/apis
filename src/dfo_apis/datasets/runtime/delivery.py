"""One `datasets.delivery` log line per successful data-serving door call.

The door fills a `Delivery` from facts already in hand and logs its line with `log_delivery` once
it has built the response. The line is logged only when a spec id is recorded, and a logging fault
never fails the response.

The line includes the request's `dfo_data_tools.platform.wire.caller.DeliveryIdentity` beside the facts, as
structured fields (`dfo_data_tools.platform.telemetry.cloud_logging.JSON_FIELDS_ATTR`) and a short message:

- `door`, `trace_id`, and `admission`, `caller`, `caller_source`, `upstream`, `surface`,
  `client`, `user_agent`, `turn_id`, `mcp_client` from the identity.
- `spec_id` and `content_version`.
- `measures`, the sorted bare `StatVar` dcids of the version's `resolved_stat_vars` where the door
  reads them, else `None`, cut to `MEASURES_CAP` with `measures_truncated` set. `measure_count`
  wherever the statistical variables are known.
- `series_count`, `rows_available` (the version's `coverage.rows`) and `rows_served`, the rows that
  left, `None` where the door records none.
- `revalidated`, true on a read answered 304 to a matching `If-None-Match`, which
  does not send any body and so can be left out of a count of deliveries, and false otherwise.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dfo_data_tools.materialise.run.served_rows import bare_stat_var_ref
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.wire.caller import current_delivery_identity

logger = logging.getLogger("dfo_apis.datasets.runtime.delivery")

MEASURES_CAP = 200
"""The most StatVars one line lists. Cloud Logging drops an entry over 256 KB."""


@dataclass
class Delivery:
    """What one door call served, filled as the door comes to each fact. A call that does not set
    `rows_served` logs null."""

    spec_id: str | None = None
    content_version: str | None = None
    measures: tuple[str, ...] | None = None
    measure_count: int | None = None
    series_count: int | None = None
    rows_available: int | None = None
    rows_served: int | None = None
    revalidated: bool = False


def delivery_measures(trace: Mapping[str, Any]) -> tuple[str, ...] | None:
    """The bare statistical variable references recorded in the trace."""
    entries = trace.get("resolved_stat_vars")
    if not isinstance(entries, list):
        return None
    refs = {
        bare_stat_var_ref(entry["ref"])
        for entry in entries
        if isinstance(entry, Mapping) and isinstance(entry.get("ref"), str)
    }
    return tuple(sorted(refs))


def log_delivery(door: str, delivery: Delivery) -> None:
    """Log `delivery`'s line for `door`, if it recorded a spec id. It never raises."""
    if delivery.spec_id is None:
        return
    try:
        identity = current_delivery_identity()
        measures = delivery.measures
        truncated = measures is not None and len(measures) > MEASURES_CAP
        fields: dict[str, object] = {
            "door": door,
            "trace_id": get_trace_id(),
            "admission": identity.admission,
            "caller": identity.caller,
            "caller_source": identity.caller_source,
            "upstream": identity.upstream,
            "surface": identity.surface.value,
            "client": identity.client,
            "user_agent": identity.user_agent,
            "turn_id": identity.turn_id,
            "mcp_client": identity.mcp_client,
            "spec_id": delivery.spec_id,
            "content_version": delivery.content_version,
            "measures": list(measures[:MEASURES_CAP]) if measures is not None else None,
            "measures_truncated": truncated,
            "measure_count": delivery.measure_count,
            "series_count": delivery.series_count,
            "rows_available": delivery.rows_available,
            "rows_served": delivery.rows_served,
            "revalidated": delivery.revalidated,
        }
        logger.info(
            "datasets.delivery door=%s spec_id=%s content_version=%s surface=%s "
            "caller_source=%s admission=%s measure_count=%s rows_served=%s revalidated=%s",
            door,
            delivery.spec_id,
            delivery.content_version,
            identity.surface.value,
            identity.caller_source,
            identity.admission,
            delivery.measure_count,
            delivery.rows_served,
            delivery.revalidated,
            extra={JSON_FIELDS_ATTR: fields},
        )
    except Exception as exc:
        # A log line must not fail the response it describes.
        logger.warning("datasets.delivery line failed: %s", type(exc).__name__)


__all__ = [
    "MEASURES_CAP",
    "Delivery",
    "delivery_measures",
    "log_delivery",
]
