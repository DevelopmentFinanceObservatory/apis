"""Whether the running request warns of a posted base the engine reads no base from:
`warning_unread_bases`, which route 4 sets around its engine run.

A part's posted `quantity.base` counts only where the part's words ground it
(`phase_rank_bind._names_base`). Where they do not, the part reads no base, and under
this switch it carries a `query_qualifier_dropped` warning naming the base. A request
outside the switch does not get that warning, and the response cache keys the two apart
(`response_cache_keys.scope_document`).
"""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

_WARNS: ContextVar[bool] = ContextVar("unread_base_warned", default=False)


@contextmanager
def warning_unread_bases() -> Generator[None]:
    """Warn, in the requests the block runs, of each posted base no base is read from."""
    token = _WARNS.set(True)
    try:
        yield
    finally:
        _WARNS.reset(token)


def warns_unread_bases() -> bool:
    """Whether the running request warns of an unread posted base (`warning_unread_bases`)."""
    return _WARNS.get()
