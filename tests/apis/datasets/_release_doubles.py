"""The session release with another code index, served to a surface or bound to a block, so
every reader of the bound release's index (`dfo_data_tools.indexes.code_index.model.shared.get_index`,
`dfo_data_tools.indexes.code_index.model.shared.dataset_of`) reads that index, as a production request reads its release's.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace

from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.release.serving.service import Release, get_release_service


def release_with(code_index: CodeIndex) -> Release:
    """The bound release with `dfo_data_tools.indexes.code_index` as its code index, opened by no service, so it
    reads as served."""
    release = current_release()
    return replace(release, views=replace(release.views, code_index=code_index), service=None)


class IndexServingRelease:
    """A release service serving `release_with(code_index)` on every request. Swap guards and
    callbacks register on the session's service, which never swaps."""

    def __init__(self, code_index: CodeIndex) -> None:
        self._service = get_release_service()
        self._release = release_with(code_index)

    def serve(self, code_index: CodeIndex) -> None:
        """Serve `release_with(code_index)` from the next request on, as a release swap does."""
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
    """Binds `release_with(code_index)` for the `with` block."""
    with bound_release(release_with(code_index)):
        yield code_index
