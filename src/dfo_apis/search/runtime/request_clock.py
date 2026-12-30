"""The day a search request reads as today."""

from __future__ import annotations

from contextvars import ContextVar
from datetime import UTC, date, datetime

request_day: ContextVar[date | None] = ContextVar("request_day", default=None)
"""The UTC day the search pipeline read for the request it runs, set for the whole request."""


def today() -> date:
    """The UTC day a search request reads as today: the day the pipeline read for the request
    (`request_day`), else the UTC day now. Every reader of today goes through here, so one
    request reads one day whatever the host's time zone."""
    if (day := request_day.get()) is not None:
        return day
    return datetime.now(UTC).date()
