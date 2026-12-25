"""A process and a request at identity version 2, for tests of what `/v2` serves."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar

import pytest

from dfo_apis.stores.specs import issued, runtime
from dfo_apis.stores.specs.issued import issuing


@contextmanager
def version_2_on() -> Generator[None]:
    """Turn `DFO_V2_IDENTITY` on in the block, and state no version to issue."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setenv("DFO_V2_IDENTITY", "true")
        runtime.opens_new_definitions.cache_clear()
        yield
    runtime.opens_new_definitions.cache_clear()


@contextmanager
def version_2() -> Generator[None]:
    """`version_2_on`, issuing version 2 in the block, as a `/v2` request does. A request the
    block sends to `/api` still issues version 1."""
    with version_2_on(), issuing(2):
        yield


@contextmanager
def no_version_stated() -> Generator[None]:
    """Nothing states the version to issue in the block, as at the edge of a surface: the
    session states version 1 for every test (`tests/conftest.py`). It holds in every thread
    and task, whichever context they copied."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(issued, "_ISSUED", ContextVar("issued_identity_version"))
        yield


def with_no_version_stated[T](run: Callable[[], T]) -> T:
    """`run()` in `no_version_stated`."""
    with no_version_stated():
        return run()
