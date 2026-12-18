"""Admission to every metered `/v2` route: one `admit` per request, by metered class.

`Admission.admit` takes one token from the caller's per-minute bucket of the class
(`minute.MinuteBuckets`) and, for a class counted per request, adds one to the caller's daily
count of it (`SpendLedger.count`). Route 4 admits a question or parts as `answer`, whose daily
count adds the answer's parts with its first reservation (`spend.RequestSpend`), and a `base`
as `read-heavy`. Route 7 admits every options read as `read-heavy`, route 5 every definition
post as `write`, and route 8 every version request as `build`
(`runtime.DatasetsRuntime.admission`).

A daily count the store cannot write is skipped and the request is served, since a read is
answered without a row. Over a limit the request is refused: `429 rate_limited` for the
minute, `429 allowance_exhausted` for the day, each with the `X-RateLimit-*` headers of the
window that refused it. An admitted request's per-minute window is recorded on the request
(`problems.record_rate_headers`), so every response from there on, a problem included, has
its headers.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from starlette.requests import Request

from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.limits.ledger import ANSWER_CLASS, SpendLedger, Window
from dfo_apis.v2.limits.minute import MinuteBuckets, RateLimited
from dfo_apis.v2.problems import record_rate_headers


@dataclass(frozen=True, slots=True, kw_only=True)
class Admitted:
    """An admitted request's caller and its per-minute window after the request's token."""

    caller: V2Caller
    window: Window


@dataclass(frozen=True, slots=True, kw_only=True)
class Admission:
    """An admission: the caller of a request (`caller_of`), each caller's per-minute buckets in
    this instance, and the daily counts in the ledger `ledger` returns."""

    caller_of: Callable[[Request], V2Caller]
    buckets: MinuteBuckets
    ledger: Callable[[], SpendLedger]

    async def admit(
        self, request: Request, metered_class: str, *, count_daily: bool = True
    ) -> Admitted:
        """Admit `request` as `metered_class` (module docstring). With `count_daily` false it
        takes the per-minute token only, and the caller adds the daily count with
        `count_daily_request` once the body is valid.

        Raises:
            RateLimited: the caller's bucket of `metered_class` is empty.
            CountExhausted: the caller's daily count of `metered_class` is at its limit.
        """
        caller = self.caller_of(request)
        try:
            window = self.buckets.take(caller, metered_class)
        except RateLimited as refused:
            record_rate_headers(request, refused.window.headers())
            raise
        # Every response from here on, a problem included, has the window's headers.
        record_rate_headers(request, window.headers())
        if count_daily:
            await self.count_daily_request(caller, metered_class)
        return Admitted(caller=caller, window=window)

    async def count_daily_request(self, caller: V2Caller, metered_class: str) -> None:
        """Add one to `caller`'s daily count of `metered_class`, a class counted per request;
        `answer` is counted by the answer's reservation.

        Raises:
            CountExhausted: the daily count is at its limit.
        """
        if metered_class != ANSWER_CLASS:
            await asyncio.to_thread(self.ledger().count, caller, 1, metered_class=metered_class)


__all__ = ["Admission", "Admitted"]
