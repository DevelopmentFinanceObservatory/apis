"""Admission to every metered `/v2` route: one `admit` per request, by metered class.

A `build` is charged only for a build the request starts, so a stored version, a joined job and a
refusal use none. A request made with an API key is also a `call`, which stays counted when its
class then refuses it. A daily count the store cannot write is skipped, since a read is answered
without a row. Route 4 screens, takes its capacity, then admits, so that a capacity refusal takes
nothing and leaves a 401 or 429 visible.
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
    caller: V2Caller
    window: Window


@dataclass(frozen=True, slots=True, kw_only=True)
class Admission:
    caller_of: Callable[[Request], V2Caller]
    address_of: Callable[[Request], V2Caller]
    buckets: MinuteBuckets
    ledger: Callable[[], SpendLedger]

    def screen(self, request: Request, metered_class: str) -> V2Caller:
        """Refuses as `admit` would but takes no token."""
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
        """`count_daily` or `count_calls` false leaves that count to the caller, once the body is
        valid.

        Raises `RateLimited` and `CountExhausted`.
        """
        if caller is None:
            caller = self._caller(request, metered_class)
        try:
            window = self._take(caller, metered_class)
        except RateLimited as refused:
            record_rate_headers(request, refused.window.headers())
            raise
        record_rate_headers(request, window.headers())
        if count_calls:
            await self.count_call(caller)
        if count_daily:
            await self.count_daily_request(caller, metered_class)
        return Admitted(caller=caller, window=window)

    def _take(self, caller: V2Caller, metered_class: str) -> Window:
        """A token of `metered_class` and, for an API key, one of `call`, both or neither."""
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
        """Raises `CountExhausted`."""
        if caller.keyed is not None:
            await asyncio.to_thread(self.ledger().count_call, caller)

    async def count_daily_request(self, caller: V2Caller, metered_class: str) -> None:
        """`answer` is counted by the answer's reservation, not here."""
        if metered_class != ANSWER_CLASS:
            await asyncio.to_thread(self.ledger().take, caller, 1, metered_class=metered_class)

    def take_build(self, caller: V2Caller) -> date | None:
        """Take a `build` token and daily count, returning the day that counted it, or `None` when
        the count was skipped. A refusal takes neither. Blocks on the store.
        """
        self.buckets.take(caller, BUILD_CLASS)
        try:
            return self.ledger().take(caller, 1, metered_class=BUILD_CLASS)
        except BaseException:
            self.buckets.give_back(caller, BUILD_CLASS)
            raise

    def give_back_build(self, caller: V2Caller, day: date | None) -> None:
        """Called once for each `take_build` that returned. Blocks on the store."""
        self.buckets.give_back(caller, BUILD_CLASS)
        if day is not None:
            self.ledger().give_back(caller, 1, day=day, metered_class=BUILD_CLASS)

    def count_file(self, caller: V2Caller) -> None:
        """Only an anonymous caller is limited. Blocks on the store. Raises `CountExhausted`."""
        if caller.anonymous:
            self.ledger().take(caller, 1, metered_class=FILE_CLASS)


__all__ = ["Admission", "Admitted"]
