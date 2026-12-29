"""Admission to every metered `/v2` route: one `admit` per request, by metered class.

`Admission.admit` takes one token from the caller's per-minute bucket of the class
(`minute.MinuteBuckets`) and, for a class counted per request, adds one to the caller's daily
count of it (`SpendLedger.count`). Route 4 admits a question or parts as `answer`, whose daily
count adds the answer's parts with its first reservation (`spend.RequestSpend`), and a `base`
as `read-heavy`. Route 7 admits every options read as `read-heavy`, route 5 every definition
post as `write`, and route 8 every version request by the minute alone as `read-heavy`
(`runtime.DatasetsRuntime.admission`). The `build` class counts the builds a request starts, by
the minute and by the day: `take_build` takes both before the request writes its job, and
`give_back_build` returns both when it writes none, so a stored version, a joined job and a
refusal use neither. Route 11 has no per-minute rate: `count_file` adds each
file redirect of an anonymous caller to its daily count, once the file's URL is signed.

A request made with an API key is also a `call`, whatever its class: `admit` takes a token of the
account's `call` bucket and adds one to the account's daily count, and to the key's count when the
key has a cap (`SpendLedger.count_call`). A class that refuses the request afterwards leaves the
call counted. A component write is admitted with `count_calls` false and counts its call once its
body is read, since a takedown takes the minute's tokens alone (`component_writes`).

A daily count the store cannot write is skipped and the request is served, since a read is
answered without a row. Over a limit the request is refused: `429 rate_limited` for the
minute, `429 allowance_exhausted` for the day, with the `X-RateLimit-*` headers of the
window that refused it. An admitted request's per-minute window is recorded on the request
(`problems.record_rate_headers`), so every response from there on, a problem included, has
its headers, except a `429` of a limit met later, which has the headers of that limit. A version
request that starts a build so reports its `read-heavy` window, as one served a stored version
does.

`Admission.screen` refuses a caller before a route takes anything for it: `401
unauthenticated` for a principal that fails its check, and `429 rate_limited` for an empty
bucket, taking no token. Route 4 screens first, then takes its capacity, then admits, so a
capacity refusal takes nothing and leaves a 401 or a 429 visible.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from starlette.requests import Request

from dfo_apis.v2.access import BearerRefused
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.limits.ledger import (
    ANSWER_CLASS,
    BUILD_CLASS,
    CALL_CLASS,
    FILE_CLASS,
    SpendLedger,
    Window,
)
from dfo_apis.v2.limits.minute import MinuteBuckets, RateLimited
from dfo_apis.v2.problems import record_rate_headers


@dataclass(frozen=True, slots=True, kw_only=True)
class Admitted:
    """An admitted request's caller and its per-minute window after the request's token."""

    caller: V2Caller
    window: Window


@dataclass(frozen=True, slots=True, kw_only=True)
class Admission:
    """An admission: the caller of a request (`caller_of`), every caller's per-minute buckets in
    this instance, and the daily counts in the ledger `ledger` returns."""

    caller_of: Callable[[Request], V2Caller]
    address_of: Callable[[Request], V2Caller]
    buckets: MinuteBuckets
    ledger: Callable[[], SpendLedger]

    def screen(self, request: Request, metered_class: str) -> V2Caller:
        """The caller of `request`, refused as `admit` would refuse it but taking no token
        (module docstring).

        Raises:
            ProblemError: `unauthenticated` for a caller principal that fails its check.
            RateLimited: the caller's bucket of `metered_class` is empty.
        """
        caller = self._caller(request, metered_class)
        try:
            self.buckets.check(caller, metered_class)
            if caller.keyed is not None:
                self.buckets.check(caller, CALL_CLASS)
        except RateLimited as refused:
            record_rate_headers(request, refused.window.headers())
            raise
        return caller

    async def admit(
        self,
        request: Request,
        metered_class: str,
        *,
        count_daily: bool = True,
        count_calls: bool = True,
        caller: V2Caller | None = None,
    ) -> Admitted:
        """Admit `request` as `metered_class` (module docstring), as `caller` when `screen`
        has named it. With `count_daily` false it takes the per-minute token only, and the
        caller adds the daily count with `count_daily_request` once the body is valid. With
        `count_calls` false the caller likewise adds an API key's daily call with `count_call`.

        Raises:
            RateLimited: the caller's bucket of `metered_class`, or its account's of `call`, is
                empty.
            CountExhausted: the caller's daily count of `metered_class`, its account's of
                `call`, or its key's cap is at its limit.
        """
        if caller is None:
            caller = self._caller(request, metered_class)
        try:
            window = self._take(caller, metered_class)
        except RateLimited as refused:
            record_rate_headers(request, refused.window.headers())
            raise
        # Every response from here on, a problem included, has the window's headers.
        record_rate_headers(request, window.headers())
        if count_calls:
            await self.count_call(caller)
        if count_daily:
            await self.count_daily_request(caller, metered_class)
        return Admitted(caller=caller, window=window)

    def _take(self, caller: V2Caller, metered_class: str) -> Window:
        """Take a token of `metered_class` and, for an API key, one of its account's `call`
        bucket, both or neither. Returns the window of the class."""
        window = self.buckets.take(caller, metered_class)
        if caller.keyed is not None:
            try:
                self.buckets.take(caller, CALL_CLASS)
            except RateLimited:
                self.buckets.give_back(caller, metered_class)
                raise
        return window

    def _caller(self, request: Request, metered_class: str) -> V2Caller:
        try:
            return self.caller_of(request)
        except BearerRefused as refused:
            anonymous = self.address_of(request)
            try:
                window = self.buckets.check(anonymous, metered_class)
            except RateLimited as limited:
                window = limited.window
            refused.headers = window.headers()
            record_rate_headers(request, refused.headers)
            raise

    async def count_call(self, caller: V2Caller) -> None:
        """Add one to the daily `call` count of the account whose API key named `caller`, and to
        the key's when it has a cap. Any other caller has none.

        Raises:
            CountExhausted: the account's count or the key's cap is at its limit.
        """
        if caller.keyed is not None:
            await asyncio.to_thread(self.ledger().count_call, caller)

    async def count_daily_request(self, caller: V2Caller, metered_class: str) -> None:
        """Add one to `caller`'s daily count of `metered_class`, a class counted per request;
        `answer` is counted by the answer's reservation.

        Raises:
            CountExhausted: the daily count is at its limit.
        """
        if metered_class != ANSWER_CLASS:
            await asyncio.to_thread(self.ledger().count, caller, 1, metered_class=metered_class)

    def take_build(self, caller: V2Caller) -> date | None:
        """Take a per-minute `build` token for the build a request is about to start and add it
        to `caller`'s daily count. Returns the day that counted it, or `None` when the daily
        count was skipped. A refusal takes neither. Blocks on the store.

        Raises:
            RateLimited: the caller's `build` bucket is empty.
            CountExhausted: the daily count is at its limit.
        """
        self.buckets.take(caller, BUILD_CLASS)
        try:
            return self.ledger().take(caller, 1, metered_class=BUILD_CLASS)
        except BaseException:
            self.buckets.give_back(caller, BUILD_CLASS)
            raise

    def give_back_build(self, caller: V2Caller, day: date | None) -> None:
        """Return the token of a build that `take_build` took and the request did not start, and
        take the build off the daily count of `day`, the day `take_build` returned. Called once
        for each `take_build` that returned. Blocks on the store."""
        self.buckets.give_back(caller, BUILD_CLASS)
        if day is not None:
            self.ledger().give_back(caller, 1, day=day, metered_class=BUILD_CLASS)

    def count_file(self, caller: V2Caller) -> None:
        """Add one file redirect to an anonymous `caller`'s daily count. No other tier has a
        limit on them. Blocks on the store, so it runs in a route's worker thread.

        Raises:
            CountExhausted: the daily count is at its limit.
        """
        if caller.anonymous:
            self.ledger().count(caller, 1, metered_class=FILE_CLASS)


__all__ = ["Admission", "Admitted"]
