"""Typed access to lifespan-owned values on the composed FastAPI app.

Each surface sets its slot after building dependencies and clears it on every lifespan exit.
`unset_exception` is built with no arguments.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Generic, TypeVar, cast

from fastapi import FastAPI, Request

# FastAPI resolves dependency annotations with `get_type_hints`, so `T` must be a module global.
T = TypeVar("T")

_UNSET = object()


class StateNotSet(Exception):
    """Raised when a request reads a slot before its surface sets it during lifespan startup."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(
            f"app.state has no {name!r} -- the owning surface's lifespan has not "
            "set it yet, or never runs on this composed app"
        )


@dataclass(frozen=True, slots=True)
class StateSlot(Generic[T]):  # noqa: UP046 (see the T TypeVar comment above)
    name: str
    unset_exception: type[BaseException] | None = None

    def set(self, app: FastAPI, value: T) -> None:
        setattr(app.state, self.name, value)

    def clear(self, app: FastAPI) -> None:
        if hasattr(app.state, self.name):
            delattr(app.state, self.name)

    def __call__(self, request: Request) -> T:
        value = getattr(request.app.state, self.name, _UNSET)
        if value is _UNSET:
            if self.unset_exception is not None:
                raise self.unset_exception()
            raise StateNotSet(self.name)
        return cast(T, value)


STARTUP_BUILD_SLOT: StateSlot[asyncio.Task[None]] = StateSlot("startup_build")
"""The task that builds the Graph schema, UN terms and variables while the app serves."""
