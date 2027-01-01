"""Structural contract for graph-generation providers used by caches."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol

from dfo_data_tools.platform.generation.registry import RegistrationHandle
from dfo_data_tools.platform.generation.stamp import GenerationStamp


class CatalogueBuilds(Protocol):
    def request_build_id(self) -> str:
        """Does no I/O."""
        ...

    def on_swap(self, callback: Callable[[], None]) -> None: ...


class ReleaseRevisions(Protocol):
    def request_revision(self) -> str:
        """Does no I/O."""
        ...

    def before_serve(self, callback: Callable[[str], None]) -> Callable[[], None]:
        """Runs once the release's views build and before it serves. Returns the unregister
        function.
        """
        ...

    def on_swap(self, callback: Callable[[str], None]) -> Callable[[], None]:
        """Runs once the release serves. Returns the unregister function."""
        ...


class GenerationProvider(Protocol):
    def stamp(self) -> GenerationStamp:
        """No I/O. Call outside cache locks."""
        ...

    def register(
        self,
        name: str,
        *,
        stats: Callable[[], Mapping[str, int]],
        clear: Callable[[], None],
    ) -> RegistrationHandle:
        """`clear` runs on token changes."""
        ...

    async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
        """The wait is bounded by `timeout_s`."""
        ...
