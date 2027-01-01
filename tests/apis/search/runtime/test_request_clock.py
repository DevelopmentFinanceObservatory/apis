"""Every reader of today in a search request reads one UTC day (`request_clock.today`)."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime

import pytest

from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.runtime import request_clock
from dfo_apis.search.runtime.request_clock import request_day
from dfo_apis.search.scope.axes.provider import IdentityWindowLatest, window_days


@contextmanager
def _on(day: date) -> Iterator[None]:
    token = request_day.set(day)
    try:
        yield
    finally:
        request_day.reset(token)


def test_the_read_plan_reads_the_request_s_year() -> None:
    with _on(date(2040, 12, 31)):
        assert current_year() == 2040


@pytest.mark.parametrize("zone", ["Pacific/Kiritimati", "Pacific/Pago_Pago"])
def test_latest_memberships_read_the_utc_day_on_a_host_far_from_utc(monkeypatch, zone) -> None:
    """Today is the request's day, else the UTC day now. Hosts at UTC+14 and UTC-11, whose
    local days differ at every hour, read the same day."""
    with monkeypatch.context() as zoned:
        zoned.setenv("TZ", zone)
        time.tzset()
        # The clock of the host, which the suite pins.
        zoned.setattr(request_clock, "datetime", datetime)
        before = datetime.now(UTC).date()
        first, last = window_days(IdentityWindowLatest())
        after = datetime.now(UTC).date()
        with _on(date(2040, 2, 29)):
            held = window_days(IdentityWindowLatest())
    time.tzset()
    assert first == last
    assert first in {before, after}
    assert held == (date(2040, 2, 29),) * 2
