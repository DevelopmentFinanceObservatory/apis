"""Lock-guarded process singleton with reference-counted teardown.

`build` takes the first caller's arguments. A failed build leaves the singleton empty.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager


class RefCountedSingleton[T]:
    """`force_reset` is a test-only escape for instances held for the process lifetime."""

    def __init__(
        self,
        *,
        build: Callable[..., T],
        close: Callable[[T], None] | None = None,
        label: str = "instance",
    ) -> None:
        self._build = build
        self._close = close
        self._label = label
        self._lock = threading.Lock()
        self._instance: T | None = None
        self._refcount = 0

    @property
    def current(self) -> T | None:
        """Adds no holder and does not wait for a build, so the caller must not release it."""
        # Lock-free, as `acquire` keeps the lock for a whole build.
        return self._instance

    def acquire(self, *args: object, **kwargs: object) -> T:
        with self._lock:
            if self._instance is None:
                self._instance = self._build(*args, **kwargs)
            self._refcount += 1
            return self._instance

    def release(self, instance: T) -> None:
        """Raises `RuntimeError` for an unacquired instance or an extra release."""
        with self._lock:
            self._check_holder(instance)
            self._refcount -= 1
            if self._refcount == 0:
                self._instance = None
                if self._close is not None:
                    self._close(instance)

    def begin_release(self, instance: T) -> T | None:
        """Returns the instance at zero for teardown outside the lock. Raises `RuntimeError` on
        misuse.
        """
        with self._lock:
            self._check_holder(instance)
            self._refcount -= 1
            if self._refcount == 0:
                closing, self._instance = self._instance, None
                return closing
            return None

    def force_reset(self) -> None:
        """Test only. Runs no teardown."""
        with self._lock:
            self._instance = None
            self._refcount = 0

    @contextmanager
    def isolated(self) -> Generator[None]:
        """Test only. Restores the instance and refcount on exit without teardown."""
        with self._lock:
            snapshot = self._instance, self._refcount
            self._instance, self._refcount = None, 0
        try:
            yield
        finally:
            with self._lock:
                self._instance, self._refcount = snapshot

    @contextmanager
    def poisoned_for_test(self, instance: T) -> Generator[None]:
        """Test only. Leaves the refcount unchanged."""
        with self._lock:
            previous = self._instance
            self._instance = instance
        try:
            yield
        finally:
            with self._lock:
                self._instance = previous

    def _check_holder(self, instance: T) -> None:
        if self._instance is not instance or self._refcount <= 0:
            raise RuntimeError(
                f"release() called on a {self._label} that acquire() never returned, "
                "or called more times than acquire() was"
            )
