from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar

import pytest

from dfo_apis.stores.specs import issued
from dfo_apis.stores.specs.issued import admitting


@contextmanager
def version_2() -> Generator[None]:
    """A request the block sends to `/api` still issues version 1."""
    with admitting(2):
        yield


@contextmanager
def no_admission_policy() -> Generator[None]:
    """The session states version 1 for every test (`tests/conftest.py`), in every thread and task."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(issued, "_ADMISSION", ContextVar("identity_admission_version"))
        yield


def with_no_admission_policy[T](run: Callable[[], T]) -> T:
    with no_admission_policy():
        return run()
