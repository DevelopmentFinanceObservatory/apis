"""Settable `GenerationProvider` test double."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from dfo_data_tools.platform.generation.registry import CacheRegistry, RegistrationHandle
from dfo_data_tools.platform.generation.stamp import GenerationStamp


class FakeGeneration:
    """First assignment and same-token recovery leave caches intact."""

    def __init__(self, *, token: str | None = None) -> None:
        self._token = token
        self._last_known_token = token
        self._registry = CacheRegistry()

    def stamp(self) -> GenerationStamp:
        return GenerationStamp(token=self._token)

    def register(
        self,
        name: str,
        *,
        stats: Callable[[], Mapping[str, int]],
        clear: Callable[[], None],
    ) -> RegistrationHandle:
        return self._registry.register(name, stats=stats, clear=clear)

    def registered_names(self) -> tuple[str, ...]:
        return self._registry.registered_names()

    async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
        return None

    def advance(self, new_token: str) -> None:
        changed = self._last_known_token is not None and self._last_known_token != new_token
        self._token = new_token
        self._last_known_token = new_token
        if changed:
            self._registry.clear_all()

    def set_unknown(self) -> None:
        self._token = None
