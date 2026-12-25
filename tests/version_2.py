"""A process and a request at identity version 2, for tests of what `/v2` serves."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import Context, copy_context

import pytest

from dfo_apis.stores.specs import issued, runtime
from dfo_apis.stores.specs.issued import issuing


@contextmanager
def version_2() -> Generator[None]:
    """Turn `DFO_V2_IDENTITY` on and issue version 2 in the block, as a `/v2` request does.
    A request the block sends to `/api` still issues version 1."""
    with pytest.MonkeyPatch.context() as patched, issuing(2):
        patched.setenv("DFO_V2_IDENTITY", "true")
        runtime.mint_version.cache_clear()
        yield
    runtime.mint_version.cache_clear()


def with_no_version_stated[T](run: Callable[[], T]) -> T:
    """`run()` where nothing states the version to issue, as at the edge of a surface: the
    session states version 1 for every test (`tests/conftest.py`). Every other binding of the
    session, such as its graph release, still holds."""
    bindings = [(var, value) for var, value in copy_context().items() if var is not issued._ISSUED]

    def rebound() -> T:
        for var, value in bindings:
            var.set(value)
        return run()

    return Context().run(rebound)
