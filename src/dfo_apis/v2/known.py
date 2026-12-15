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

`known_definition` is the read routes' lookup, which writes nothing. It reads, in order, the id
map (`DatasetMoved`), the quarantine (`DefinitionQuarantined`), the registry, and last the
definition row an answer stored (`stores.database.definition_rows`), served only when it hashes
to the id. A route that needs a registry row promotes the definition row instead
(`builds.stored_dataset`).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1
from dfo_spec_kit.identity import IdentityError
from fastapi import FastAPI, Request, Response

from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.database import definition_rows, v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_apis.stores.specs.runtime import enabled_rules, mint_version, registry_projection
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.problems import ProblemError

logger = logging.getLogger(__name__)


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


@dataclass(frozen=True, slots=True)
class KnownDefinition:
    """A dataset a read route serves: one the registry records, or one only a definition row
    an answer stored has. `stored` is its definition, `None` for a registered dataset whose
    definition this process does not read (identity version 2 while version 2 is off), and
    `registered` whether the registry records it."""

    dataset: KnownDataset
    stored: StoredDefinition | None
    registered: bool


class DefinitionQuarantined(Exception):
    """The definition of `dataset_id` is quarantined: two definitions hash to it."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


def known_definition(tx: Transaction, dataset_id: str) -> KnownDefinition:
    """The dataset `dataset_id` as a read route serves it, read inside `tx`, which this
    function writes nothing in.

    Raises:
        DatasetMoved: the id map has `dataset_id`, whatever its spelling.
        DefinitionQuarantined: `dataset_id` is quarantined.
        ProblemError: `dataset_unknown` when neither the registry nor a definition row that
            hashes to `dataset_id` records it.
    """
    check_moved(tx, dataset_id)
    quarantined_ids, found = read_stored_definitions(tx, [dataset_id])
    if quarantined_ids:
        raise DefinitionQuarantined(dataset_id)
    identity_version = v2_versions.registered_identity_version(tx, dataset_id)
    if identity_version is not None:
        known = KnownDataset(id=dataset_id, identity_version=identity_version)
        return KnownDefinition(dataset=known, stored=found.get(dataset_id), registered=True)
    stored = _row_definition(tx, dataset_id)
    if stored is None:
        raise dataset_unknown(dataset_id)
    known = KnownDataset(id=dataset_id, identity_version=stored.identity_version)
    return KnownDefinition(dataset=known, stored=stored, registered=False)


def _row_definition(tx: Transaction, dataset_id: str) -> StoredDefinition | None:
    """The definition row of `dataset_id` as the registry would store it, or `None` when no
    row is stored, the row does not hash to `dataset_id`, or it states identity version 2
    while version 2 is off, the rows promotion refuses (`builds.promote_definition`)."""
    row = definition_rows.read_definition_row(tx, dataset_id)
    if row is None:
        return None
    try:
        if row.identity_version == SPEC1:
            version, document = SPEC1, row.definition
        elif row.identity_version == 2 and mint_version() == 2:
            _, canonical = prepare_definition(
                row.definition, rules=enabled_rules(), supplied_id=dataset_id
            )
            version, document = "2", json.loads(canonical)
        else:
            return None
        recomputed = recompute_identity(document)
        identity = registry_projection(json.loads(recomputed.identity_bytes), version)
    except IdentityError as exc:
        logger.warning("definition row of %s is not served: %s", dataset_id, exc.category)
        return None
    if recomputed.spec_id != dataset_id:
        logger.warning("definition row of %s hashes to %s", dataset_id, recomputed.spec_id)
        return None
    return StoredDefinition(
        spec_id=dataset_id,
        schema_version=SCHEMA_VERSION,
        identity=identity,
        identity_bytes=recomputed.identity_bytes,
        identity_digest=recomputed.identity_digest,
        identity_version=version,
    )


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
    "DefinitionQuarantined",
    "KnownDataset",
    "KnownDefinition",
    "check_moved",
    "dataset_unknown",
    "install_moved_handler",
    "known_dataset",
    "known_definition",
    "registered_dataset",
]
