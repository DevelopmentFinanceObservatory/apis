"""Generation-token sources for Cloud Run and fixed local values."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import httpx

from dfo_data_tools.platform.generation.serving_revision import (
    CloudRunAdmin,
    Credentials,
    ServingRevisionError,
)

# Bounds a hung Admin API read on the refresh thread.
_DEFAULT_TIMEOUT_SECONDS = 5.0


class GenerationSourceError(Exception):
    """An HTTP, timeout, response or ADC failure."""


@dataclass(frozen=True, slots=True)
class GenerationReadResult:
    """The token comes from revisions; `urls` only serve logs and host checks."""

    token: str
    urls: tuple[str, ...] = ()


class GenerationSource(Protocol):
    def read(self) -> GenerationReadResult:
        """Raises `GenerationSourceError`."""
        ...


class FixedGenerationSource:
    def __init__(self, *, token: str) -> None:
        self._token = token

    def read(self) -> GenerationReadResult:
        return GenerationReadResult(token=self._token)


class CloudRunGenerationSource:
    """The token is the serving revisions; invalid responses raise `GenerationSourceError`."""

    def __init__(
        self,
        *,
        service: str,
        transport: httpx.BaseTransport | None = None,
        credentials_factory: Callable[[], Credentials] | None = None,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._admin = CloudRunAdmin(
            service=service,
            transport=transport,
            credentials_factory=credentials_factory,
            timeout=timeout,
        )

    def read(self) -> GenerationReadResult:
        try:
            serving = self._admin.serving()
        except ServingRevisionError as exc:
            raise GenerationSourceError(str(exc)) from exc
        return GenerationReadResult(token=serving.token, urls=serving.urls)
