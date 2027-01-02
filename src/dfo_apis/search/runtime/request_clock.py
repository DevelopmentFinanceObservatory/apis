"""The day a search request reads as today."""

from __future__ import annotations

from contextvars import ContextVar
from datetime import UTC, date, datetime

request_day: ContextVar[date | None] = ContextVar("request_day", default=None)


def today() -> date:
    """The UTC day this request reads as today. Every reader goes through here, so one request reads
    one day.
    """
    if (day := request_day.get()) is not None:
        return day
    return datetime.now(UTC).date()
