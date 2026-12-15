"""The datasets `/v2` routes serve: a dataset is known once `spec_registry` records its
definition.

`known_dataset` is the one lookup the routes that take a dataset id make before reading it, and
`dataset_unknown` the `404` they answer for an id the registry does not record.

An old id the id map (`datasets.id_map`) has is moved: an identity version 1 `spec_` id answers
`308` to the same path on its identity version 2 dataset, with the query kept, for as long as
the map has the row. Only publishable mappings are written to the map, so a row means moved.
The lookup raises `DatasetMoved` for one even when the registry records it, since a version 1
id stays registered for the v1 routes. An identity version 2 id is never an old id,
so its lookup reads no map row. `install_moved_handler` answers `DatasetMoved` on an app.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import FastAPI, Request, Response

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.problems import ProblemError


@dataclass(frozen=True, slots=True)
class KnownDataset:
    """A dataset whose definition `spec_registry` records, with that definition's identity
    version."""

    id: str
    identity_version: str


class DatasetMoved(Exception):
    """Raised inside a `/v2` request for an old id the id map has, to answer `308` to the same
    path on `new_id`."""

    def __init__(self, old_id: str, new_id: str) -> None:
        super().__init__(old_id)
        self.old_id = old_id
        self.new_id = new_id


def dataset_unknown(dataset_id: str) -> ProblemError:
    """The `404 dataset_unknown` problem for `dataset_id`, with `next` naming the definition
    post."""
    return ProblemError(
        "dataset_unknown",
        detail=f"No dataset {dataset_id} is stored. Post its definition to store it.",
        next_requests=[{"method": "POST", "href": "/v2/datasets"}],
    )


def check_moved(tx: Transaction, dataset_id: str) -> None:
    """Raise `DatasetMoved` when the id map has `dataset_id`.

    Raises:
        DatasetMoved: the map's identity version 2 id for `dataset_id`.
    """
    mapping = v2_versions.get_id_mapping(tx, dataset_id)
    if mapping is not None:
        raise DatasetMoved(dataset_id, mapping.new_id)


def registered_dataset(tx: Transaction, dataset_id: str) -> KnownDataset | None:
    """The registered dataset `dataset_id`, or `None` when `spec_registry` does not record it.

    Raises:
        DatasetMoved: the id map has `dataset_id`.
    """
    identity_version = v2_versions.registered_identity_version(tx, dataset_id)
    if identity_version != "2":
        check_moved(tx, dataset_id)
    if identity_version is None:
        return None
    return KnownDataset(id=dataset_id, identity_version=identity_version)


def known_dataset(tx: Transaction, dataset_id: str) -> KnownDataset:
    """The registered dataset `dataset_id`.

    Raises:
        ProblemError: `dataset_unknown` when `spec_registry` does not record the dataset's
            definition.
        DatasetMoved: the id map has `dataset_id`.
    """
    found = registered_dataset(tx, dataset_id)
    if found is None:
        raise dataset_unknown(dataset_id)
    return found


def moved_location(request: Request, exc: DatasetMoved) -> str:
    """The request's path with the dataset id segment replaced by the moved-to id, and its
    query kept."""
    old = f"/v2/datasets/{exc.old_id}"
    path = request.url.path
    if path == old or path.startswith(old + "/"):
        path = f"/v2/datasets/{exc.new_id}" + path[len(old) :]
    query = request.url.query
    return f"{path}?{query}" if query else path


async def _on_moved(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, DatasetMoved)
    return Response(
        status_code=308,
        headers={
            "Location": moved_location(request, exc),
            "Cache-Control": CacheClass.SHORT.cache_control,
        },
    )


def install_moved_handler(app: FastAPI) -> None:
    """Answer a `DatasetMoved` raised inside a request `app` serves with its `308`."""
    app.add_exception_handler(DatasetMoved, _on_moved)


__all__ = [
    "DatasetMoved",
    "KnownDataset",
    "check_moved",
    "dataset_unknown",
    "install_moved_handler",
    "known_dataset",
    "registered_dataset",
]
