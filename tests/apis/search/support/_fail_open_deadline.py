"""Checks the deadline a fail-open graph read is bound by (`degraded_reads.fail_open_reads`)."""

from __future__ import annotations

import time

import pytest

from dfo_apis.search.runtime.config import settings

FAIL_OPEN_REQUESTS = pytest.mark.parametrize(
    "request_in_s", [None, 60.0, 0.5], ids=["unbound", "far", "near"]
)


def request_deadline(request_in_s: float | None) -> float | None:
    return None if request_in_s is None else time.monotonic() + request_in_s


def assert_fail_open_deadline(
    deadline: float | None, *, requested: float | None, started: float
) -> None:
    """`started` is a `time.monotonic()` taken before the call, which bounds the budget from below."""
    assert deadline is not None, "the read ran with no deadline"
    budget = settings().fail_open_read_budget_s
    if requested is not None and requested < started + budget:
        assert deadline == requested
    else:
        assert started + budget <= deadline <= time.monotonic() + budget
