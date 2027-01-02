"""What a `/v2` dataset or version id names, the lookups the datasets routes make.

`known_definition` is the one dataset lookup and writes nothing. An old id the id map has is moved,
even when the registry records it. The daily delete removes the dataset row of an unused definition
and keeps the registry row, and such an id is `dataset_unknown`. A version is addressed by its row,
since a cited version URL must keep answering.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Collection
from dataclasses import dataclass

from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1
from dfo_spec_kit.identity import IdentityError
from fastapi import FastAPI, Request, Response

from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.database import definition_rows, pinned_map, v2_versions
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import AnsweredVersion
from dfo_apis.stores.specs.identity import read_row, recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_apis.stores.specs.registry import InputMissing
from dfo_apis.stores.specs.runtime import registry_projection
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.codes import DEFINITION_POST
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.versions import available_version, version_problem, version_unknown

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class KnownDataset:
    id: str
    identity_version: str


class DatasetMoved(Exception):
    """An old id the id map has, answered `308` to the same path on `new_id`."""

    def __init__(self, old_id: str, new_id: str) -> None:
        super().__init__(old_id)
        self.old_id = old_id
        self.new_id = new_id


class Relocated(Exception):
    """Version `version_id` of `dataset_id` is answered by another, as a `308`. With no
    `new_version_id` it has no successor, and the location is the dataset alone.
    """

    def __init__(
        self,
        *,
        dataset_id: str,
        version_id: str,
        new_dataset_id: str,
        new_version_id: str | None,
    ) -> None:
        super().__init__(version_id)
        self.dataset_id = dataset_id
        self.version_id = version_id
        self.new_dataset_id = new_dataset_id
        self.new_version_id = new_version_id


def dataset_unknown(dataset_id: str) -> ProblemError:
    return ProblemError(
        "dataset_unknown",
        detail=f"No dataset {dataset_id} is stored. Post its definition to store it.",
        next_requests=[DEFINITION_POST],
    )


def missing_input_code(missing: InputMissing) -> str:
    """A fixed input names a dataset and a version, and either can be the missing one."""
    return "version_unknown" if missing.member == "version" else "dataset_unknown"


def not_carried_over(dataset_id: str) -> ProblemError:
    return ProblemError(
        "dataset_not_carried_over",
        detail=f"{dataset_id} is a version 1 dataset that has no version 2 dataset.",
    )


def moved_to(tx: Transaction, dataset_id: str, *, stored: bool = False) -> str | None:
    """The identity version 2 id the id map has for `dataset_id`, or `None`.

    Raises `ProblemError` (`410`) for an id the importer set aside, unless `stored`: the caller
    reads what is stored on it already, which such an id still serves.
    """
    old = v2_versions.get_old_id(tx, dataset_id)
    if old is None:
        return None
    if old.new_id is None and not stored:
        raise not_carried_over(dataset_id)
    return old.new_id


def set_aside_datasets(store: DatasetStore, dataset_ids: Collection[str | None]) -> set[str]:
    named = {dataset_id for dataset_id in dataset_ids if dataset_id is not None}
    if not named:
        return set()
    with store.transaction() as tx:
        return v2_versions.set_aside_among(tx, named)


def check_moved(tx: Transaction, dataset_id: str) -> None:
    """Raises `DatasetMoved`, or `ProblemError` as `moved_to` does."""
    new_id = moved_to(tx, dataset_id)
    if new_id is not None:
        raise DatasetMoved(dataset_id, new_id)


def registered_dataset(tx: Transaction, dataset_id: str) -> KnownDataset | None:
    """`None` when unregistered. Raises `DatasetMoved` and `ProblemError`."""
    identity_version = v2_versions.registered_identity_version(tx, dataset_id)
    if identity_version != "2":
        check_moved(tx, dataset_id)
    if identity_version is None:
        return None
    return KnownDataset(id=dataset_id, identity_version=identity_version)


def dataset_stands(tx: Transaction, known: KnownDataset) -> bool:
    """A version 1 dataset always is, a version 2 one while its dataset row stands."""
    return known.identity_version != "2" or v2_versions.get_dataset(tx, known.id) is not None


@dataclass(frozen=True, slots=True)
class KnownDefinition:
    """A dataset a read route serves, from the registry or only from a definition row. `stored` is
    `None` for a registered dataset with no stored definition.
    """

    dataset: KnownDataset
    stored: StoredDefinition | None
    registered: bool


class DefinitionQuarantined(Exception):
    """Two definitions hash to `dataset_id`."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


def known_definition(tx: Transaction, dataset_id: str) -> KnownDefinition:
    """The dataset `dataset_id` as a read route serves it. Writes nothing.

    Raises `DatasetMoved`, `DefinitionQuarantined` and `ProblemError`.
    """
    check_moved(tx, dataset_id)
    return definition_at_id(tx, dataset_id)


def _registry_definition(tx: Transaction, dataset_id: str) -> StoredDefinition | None:
    quarantined_ids, found = read_stored_definitions(tx, [dataset_id])
    if quarantined_ids:
        raise DefinitionQuarantined(dataset_id)
    return found.get(dataset_id)


def record_definition(tx: Transaction, dataset_id: str) -> StoredDefinition:
    """Read the exact identity for a record, even after a public move or expiry, without promoting
    it or changing its retention.
    """
    stored = _registry_definition(tx, dataset_id) or _row_definition(tx, dataset_id)
    if stored is None:
        raise dataset_unknown(dataset_id)
    return stored


def definition_at_id(tx: Transaction, dataset_id: str) -> KnownDefinition:
    """A fixed version can refer to the old id after a move, so no move is followed here."""
    registered = _registry_definition(tx, dataset_id)
    identity_version = v2_versions.registered_identity_version(tx, dataset_id)
    if identity_version is not None:
        known = KnownDataset(id=dataset_id, identity_version=identity_version)
        if dataset_stands(tx, known):
            return KnownDefinition(dataset=known, stored=registered, registered=True)
    stored = _row_definition(tx, dataset_id)
    if stored is None:
        raise dataset_unknown(dataset_id)
    known = KnownDataset(id=dataset_id, identity_version=stored.identity_version)
    return KnownDefinition(dataset=known, stored=stored, registered=False)


def _row_definition(tx: Transaction, dataset_id: str) -> StoredDefinition | None:
    """The definition row of `dataset_id` as the registry would store it, or `None`.

    A version 2 row is read by its bytes with no alias table, taxonomy or graph read, as promotion
    and the repair read it, so the three agree. A row is a memo the next answer writes again, so one
    that fails the read is logged and read as none, and none of its bytes are served.
    """
    row = definition_rows.read_definition_row(tx, dataset_id)
    if row is None:
        return None
    try:
        if row.identity_version == SPEC1:
            version = SPEC1
            recomputed = recompute_identity(row.definition)
        elif row.identity_version == 2:
            version = "2"
            read = read_row(dataset_id, row.definition)
            if read is None:
                return None
            recomputed = read
        else:
            return None
        identity = registry_projection(json.loads(recomputed.identity_bytes), version)
    except IdentityError as exc:
        logger.error("definition row of %s is not served: %s", dataset_id, exc.category)
        return None
    if recomputed.spec_id != dataset_id:
        logger.error("definition row of %s hashes to %s", dataset_id, recomputed.spec_id)
        return None
    return StoredDefinition(
        spec_id=dataset_id,
        schema_version=SCHEMA_VERSION,
        identity=identity,
        identity_bytes=recomputed.identity_bytes,
        identity_digest=recomputed.identity_digest,
        identity_version=version,
    )


def resolve_version(tx: Transaction, *, dataset_id: str, version_id: str) -> AnsweredVersion:
    """The available version `version_id` of `dataset_id`, read by its row first.

    Raises `Relocated` for an old `cv_` the pinned map maps to a version its route serves, and
    `ProblemError` (`410`, or `404 version_unknown`).
    """
    version = v2_versions.get_version(tx, version_id)
    if version is None or version.dataset_id != dataset_id:
        mapping = pinned_map.pinned_version_under(tx, dataset_id, version_id)
        if mapping is not None:
            # The map row is written with the unkept version row, or before the keep, so the target
            # may be unkept and past its expiry, or withdrawn: its route's refusal answers.
            kept = available_version(
                tx, dataset_id=mapping.dataset_id, version_id=mapping.new_version
            )
            raise Relocated(
                dataset_id=dataset_id,
                version_id=version_id,
                new_dataset_id=kept.dataset_id,
                new_version_id=kept.version_id,
            )
        old = v2_versions.get_old_id(tx, dataset_id)
        if old is not None and (
            version_problem(tx, dataset_id=dataset_id, version_id=version_id, version=None) is None
        ):
            if old.new_id is None:
                raise not_carried_over(dataset_id)
            raise version_unknown(version_id, dataset_id, moved_to=old.new_id)
    return available_version(tx, dataset_id=dataset_id, version_id=version_id)


def moved_derived_version(tx: Transaction, dataset_id: str, version_id: str) -> Relocated | None:
    """Raises `ProblemError` as `moved_to` does."""
    new_id = moved_to(tx, dataset_id)
    if new_id is None:
        return None
    return Relocated(
        dataset_id=dataset_id,
        version_id=version_id,
        new_dataset_id=new_id,
        new_version_id=None,
    )


FIRST_PARTY_PREFIX = "/internal/"


def _replaced(request: Request, old: str, new: str) -> str:
    """`old` is matched as whole segments only."""
    path = re.sub(re.escape(old) + "(?=/|$)", lambda _: new, request.url.path, count=1)
    query = request.url.query
    return f"{path}?{query}" if query else path


def moved_location(request: Request, exc: DatasetMoved) -> str:
    return _replaced(request, f"/datasets/{exc.old_id}", f"/datasets/{exc.new_id}")


def relocated_location(request: Request, exc: Relocated) -> str:
    if exc.new_version_id is None:
        return f"/v2/datasets/{exc.new_dataset_id}"
    return _replaced(
        request,
        f"/datasets/{exc.dataset_id}/versions/{exc.version_id}",
        f"/datasets/{exc.new_dataset_id}/versions/{exc.new_version_id}",
    )


def _redirect(request: Request, location: str) -> Response:
    cache = (
        CacheClass.NO_STORE if request.url.path.startswith(FIRST_PARTY_PREFIX) else CacheClass.SHORT
    )
    return Response(
        status_code=308, headers={"Location": location, "Cache-Control": cache.cache_control}
    )


async def _on_moved(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, DatasetMoved)
    return _redirect(request, moved_location(request, exc))


async def _on_relocated(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, Relocated)
    return _redirect(request, relocated_location(request, exc))


def install_moved_handler(app: FastAPI) -> None:
    app.add_exception_handler(DatasetMoved, _on_moved)
    app.add_exception_handler(Relocated, _on_relocated)


__all__ = [
    "DatasetMoved",
    "DefinitionQuarantined",
    "KnownDataset",
    "KnownDefinition",
    "Relocated",
    "check_moved",
    "dataset_stands",
    "dataset_unknown",
    "install_moved_handler",
    "known_definition",
    "missing_input_code",
    "moved_derived_version",
    "moved_to",
    "not_carried_over",
    "record_definition",
    "registered_dataset",
    "resolve_version",
    "set_aside_datasets",
]
