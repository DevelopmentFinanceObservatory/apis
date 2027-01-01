"""The session release with another code index, so every reader of the bound release reads that
index.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace

from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.release.serving.service import Release, get_release_service


def release_with(code_index: CodeIndex) -> Release:
    release = current_release()
    return replace(release, views=replace(release.views, code_index=code_index), service=None)


class IndexServingRelease:
    def __init__(self, code_index: CodeIndex) -> None:
        self._service = get_release_service()
        self._release = release_with(code_index)

    def serve(self, code_index: CodeIndex) -> None:
        self._release = release_with(code_index)

    def snapshot(self) -> Release:
        return self._release

    def serves(self, release: Release) -> bool:
        return release is self._release

    def register_swap_guard(
        self, guard: Callable[[], AbstractContextManager[object]]
    ) -> Callable[[], None]:
        return self._service.register_swap_guard(guard)

    def on_swap(self, callback: Callable[[Release], None]) -> Callable[[], None]:
        return self._service.on_swap(callback)

    def before_serve(self, callback: Callable[[Release], None]) -> Callable[[], None]:
        return self._service.before_serve(callback)


@contextmanager
def bound_index(code_index: CodeIndex) -> Iterator[CodeIndex]:
    with bound_release(release_with(code_index)):
        yield code_index
