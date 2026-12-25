"""Whether a constant-price question that names no base year takes one its currency has a rate
for: `settling_base_years`, which route 4 of `/v2` sets around its engine run.

Such a question completes to the base year the conversion tables declare
(`base_year.declared_base_year`). A currency can lack a rate in that year, and the answer then
refuses `rate_coverage_gap` although another base year converts the same rows. Under this
switch the answer takes the nearest base year that converts (`conversion.settled_base_year`)
and states it as an assumption (`render.assumptions`). A base year the question names is kept.

A request outside the switch refuses, and the response cache keys the two apart
(`response_cache_keys.scope_document`).
"""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

_SETTLES: ContextVar[bool] = ContextVar("base_years_settled", default=False)


@contextmanager
def settling_base_years() -> Generator[None]:
    """Settle, in the requests the block runs, each base year a question leaves unnamed."""
    token = _SETTLES.set(True)
    try:
        yield
    finally:
        _SETTLES.reset(token)


def settles_base_years() -> bool:
    """Whether the running request settles an unnamed base year (`settling_base_years`)."""
    return _SETTLES.get()
