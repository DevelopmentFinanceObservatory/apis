"""Pin the calendar day of the whole probe process.

`pin(day)` replaces `today` on `datetime.date` and `now` and `utcnow` on
`datetime.datetime` in the types themselves, so every reader of today in the process
reads `day`: Search's request day, the window resolver, the stated-scope year, the read
plan, whatever module imported the names and whenever. The wall clock is shifted by
whole days, so time of day, durations and deadlines advance as usual. The classes stay
the same objects, so `isinstance`, subclasses and pydantic schemas are untouched, and
`time.time()` is left alone, since asyncio and the transports run on it.

The trees' locks share no clock library, so this writes the types' method tables
directly, through `gc.get_referents` on the read-only class dict and CPython's
`PyType_Modified` to drop the method cache, which CPython 3.12 allows for the static
`_datetime` types.
"""

from __future__ import annotations

import ctypes
import datetime as stdlib
import gc
import time
from typing import Any

REAL_NOW = stdlib.datetime.__dict__["now"]
REAL_UTCNOW = stdlib.datetime.__dict__["utcnow"]


def replace_method(cls: type, name: str, method: Any) -> None:
    gc.get_referents(cls.__dict__)[0][name] = method
    ctypes.pythonapi.PyType_Modified(ctypes.py_object(cls))


def pin(day: str) -> None:
    target = stdlib.date.fromisoformat(day)
    days = (target - REAL_NOW.__get__(None, stdlib.datetime)(stdlib.UTC).date()).days
    shift = stdlib.timedelta(days=days)

    def today(cls: type[stdlib.date]) -> stdlib.date:
        return cls.fromtimestamp(time.time() + shift.total_seconds())

    def now(cls: type[stdlib.datetime], tz: stdlib.tzinfo | None = None) -> stdlib.datetime:
        return REAL_NOW.__get__(None, cls)(tz) + shift

    def utcnow(cls: type[stdlib.datetime]) -> stdlib.datetime:
        return REAL_UTCNOW.__get__(None, cls)() + shift

    replace_method(stdlib.date, "today", classmethod(today))
    replace_method(stdlib.datetime, "now", classmethod(now))
    replace_method(stdlib.datetime, "utcnow", classmethod(utcnow))
