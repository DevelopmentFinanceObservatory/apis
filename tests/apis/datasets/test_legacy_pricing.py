"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import pytest

from dfo_apis.datasets.admission.ledger import (
    CallerClass,
    admitting_as,
)
from dfo_apis.datasets.doors.computed import export_files as exports
from dfo_apis.datasets.doors.stored import files as files_door
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from tests.apis.datasets.test_pricing import (
    _ledger,
    _location,
)


class _Unread:
    """An artifact store that fails any read, and copies an object server-side for a renewal."""

    def __init__(self) -> None:
        self.renewed: list[tuple[str, int]] = []

    def get(self, **_: object) -> bytes:
        pytest.fail("a refused read reached the artifact store")

    def renewing(self, *, within: timedelta) -> _Unread:
        return self

    def renew(self, digest: str, *, size_bytes: int, within: timedelta = timedelta(0)) -> object:
        self.renewed.append((digest, size_bytes))
        return SimpleNamespace(deduplicated=False)


def _unread_deps(ledger: object, store: _Unread) -> SimpleNamespace:
    settings = SimpleNamespace(materialise_wait_seconds=0)
    return SimpleNamespace(
        materialise_ledger=ledger, artifact_store=store, settings=settings, deadline=None
    )


def test_an_export_shape_read_past_its_class_cap_refuses_before_the_store_is_read() -> None:
    """An export's shape read of a 1 GiB file prices it past the outside cap and refuses
    `over_ceiling` (`bytes`) with the store unread and nothing held."""
    ledger = _ledger()
    location = _location(CANONICAL_FRAME_MEDIA_TYPE, size_bytes=2**30)
    deps = _unread_deps(ledger, _Unread())
    request = SimpleNamespace(format="parquet", bundle=False)

    with pytest.raises(OverCeilingError) as refused:
        exports.stored_file_shape(location, request=request, current=deps, deps=deps)  # ty: ignore[invalid-argument-type]

    assert refused.value.ceiling_kind == "bytes"
    assert sum(ledger.held_by_class().values()) == 0


class _Untouched:
    """A ledger that fails when anything asks it for bytes or reads what it holds."""

    def __getattr__(self, name: str) -> object:
        pytest.fail(f"a renewal touched the ledger: {name}")


@pytest.mark.parametrize("size_bytes", [1_000, 2**30, 16 * 2**30])
@pytest.mark.parametrize("caller", [CallerClass.outside, CallerClass.background])
def test_a_file_renewal_of_any_size_copies_its_object_unread_and_reserves_nothing(
    size_bytes: int, caller: CallerClass
) -> None:
    """A file renewal copies its object server-side whatever its size, past every class's cap
    included: the store is never read and the ledger is never touched."""
    store = _Unread()
    location = _location(CANONICAL_FRAME_MEDIA_TYPE, size_bytes=size_bytes)

    with admitting_as(caller):
        renewed = files_door.renew(location, deps=_unread_deps(_Untouched(), store))  # ty: ignore[invalid-argument-type]

    assert renewed is True
    assert store.renewed == [(location.artifact_digest, size_bytes)]
