"""The graph release bound to the current request or operation.

A request binds one release at entry, beside the origin catalogue, and every
stage reads it back, so one request never reads two releases across a swap.
Context variables do not cross `ThreadPoolExecutor.submit`, so work handed to
a pool runs under a copied context, as it does for the catalogue
(`dfo_data_tools.indexes.binding.catalogue`).

Every release includes its serving views (`dfo_data_tools.release.serving.service.ReleaseViews`), from which
`dfo_data_tools.indexes.code_index.model.shared.get_index` and `dfo_data_tools.indexes.series_coverage.shared.ReleaseCoverage` read
(`current_views`), and its origin view (`dfo_data_tools.release.serving.origin`), from which the origin
catalogue reads its DFO half (`served_origin`). A cache whose values a request computes from
the release's views (a member group, an options answer, a node's facts) keys on the release's
content key (`served_content_key`), which a swap that changes no view leaves equal. A stamp
that names the release a value was read under (the description words' build,
`served_origin_key`) has the release id. `ServedRevisions` gives a graph generation provider
the mixer revision of the bound release (`dfo_data_tools.platform.generation.protocol.ReleaseRevisions`).
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    # Annotation-only, so binding a release imports no part reader (NumPy, pyarrow).
    from dfo_data_tools.release.serving.origin import ReleaseOrigin
    from dfo_data_tools.release.serving.service import Release, ReleaseService, ReleaseViews

URI_ENV_VAR = "GRAPH_RELEASE_URI"

BOUND: ContextVar[Release | None] = ContextVar("graph_release", default=None)


class _ReleaseEnv(BaseSettings):
    """Env reads for the release URI, constructed fresh on each call so a
    `GRAPH_RELEASE_URI` set after import is still honoured."""

    model_config = SettingsConfigDict()

    uri: str | None = Field(default=None, alias=URI_ENV_VAR)

    @field_validator("uri", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value


def release_uri() -> str | None:
    """`GRAPH_RELEASE_URI`, or `None` when it is unset or blank."""
    return _ReleaseEnv().uri


class ReleaseNotBound(RuntimeError):
    """A release was read with none bound to the current context."""


def bind_release(release: Release) -> Token[Release | None]:
    """Binds `release` to the current context. Pass the token to
    `unbind_release` to restore the previous binding."""
    return BOUND.set(release)


def unbind_release(token: Token[Release | None]) -> None:
    BOUND.reset(token)


@contextmanager
def bound_release(release: Release) -> Generator[Release]:
    """Binds `release` for the body of the `with` block."""
    token = BOUND.set(release)
    try:
        yield release
    finally:
        BOUND.reset(token)


def bound_served_release(service: ReleaseService) -> AbstractContextManager[Release]:
    """Binds `service`'s served release for the body of the `with` block."""
    return bound_release(service.snapshot())


def bound_release_or_none() -> Release | None:
    """The bound release, or `None` when none is bound. For work that includes
    its caller's binding into a context."""
    return BOUND.get()


def current_release() -> Release:
    """The bound release. Raises `ReleaseNotBound` when none is bound."""
    release = BOUND.get()
    if release is None:
        raise ReleaseNotBound(
            "no graph release is bound to this context; bind one at request entry, or "
            "run pooled work under contextvars.copy_context()"
        )
    return release


def current_views() -> ReleaseViews:
    """The bound release's serving views. Raises `ReleaseNotBound` when no release is bound."""
    return current_release().views


def served_origin_key() -> str:
    """The bound release's id, for a stamp that names the release a value was read under.
    Raises `ReleaseNotBound` when no release is bound."""
    return current_release().release_id


def served_content_key() -> str:
    """The bound release's content key (`dfo_data_tools.release.serving.service.Release.content_key`). A cache
    whose entries derive from the release's views (the origin catalogue's DFO half among them)
    keys on it beside the catalogue build, so a request reads only what a release serving the
    same views decided. Raises `ReleaseNotBound` when no release is bound."""
    return current_release().content_key


def served_origin() -> ReleaseOrigin:
    """The bound release's origin view. Raises `ReleaseNotBound` when no release is bound."""
    return current_release().origin


class ServedRevisions:
    """`service`'s releases as a graph generation provider reads them: the bound release's
    `dc_serving_revision`, or the served one's where none is bound."""

    def __init__(self, service: ReleaseService) -> None:
        self._service = service

    def request_revision(self) -> str:
        release = BOUND.get()
        if release is None:
            release = self._service.snapshot()
        return release.manifest.dc_serving_revision

    def before_serve(self, callback: Callable[[str], None]) -> Callable[[], None]:
        return self._service.before_serve(
            lambda release: callback(release.manifest.dc_serving_revision)
        )

    def on_swap(self, callback: Callable[[str], None]) -> Callable[[], None]:
        return self._service.on_swap(lambda release: callback(release.manifest.dc_serving_revision))


__all__ = [
    "URI_ENV_VAR",
    "ReleaseNotBound",
    "ServedRevisions",
    "bind_release",
    "bound_release",
    "bound_release_or_none",
    "bound_served_release",
    "current_release",
    "current_views",
    "release_uri",
    "served_content_key",
    "served_origin",
    "served_origin_key",
    "unbind_release",
]
