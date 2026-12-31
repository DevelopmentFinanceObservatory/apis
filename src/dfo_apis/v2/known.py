"""What a `/v2` dataset or version id names, the lookups the datasets routes make.

`known_definition` is the one dataset lookup, and writes nothing. It reads, in order, the id
map (`DatasetMoved`), the quarantine (`DefinitionQuarantined`), the registry, and last the
definition row an answer stored (`stores.database.definition_rows`), served only when it hashes
to the id. A route that needs a registry row promotes the definition row
(`builds.stored_dataset`). `dataset_unknown` is the `404` for an id neither records.

A registered identity version 2 dataset is stored while its dataset row stands
(`dataset_stands`). The daily delete removes the row of a definition unused for 12 months and
keeps the registry row, and the id then answers `404 dataset_unknown` until its definition is
posted again or an answer names it.

An old id the id map (`datasets.id_map`) has is moved. A dataset id the map has, an identity
version 1 `spec_` or an `ops_`, answers `308` to the same path on its identity version 2
dataset, with the query kept, for as long as the map has the row. Only publishable mappings
are written to the map, so a row means moved. The lookup raises `DatasetMoved` for one even
when the registry records it, since a version 1 id stays registered. An
identity version 2 id is never an old id, so `registered_dataset` reads no map row for one.

An old id that the importer set aside (`datasets.held_id`) has no identity version 2 dataset,
and answers `410 dataset_not_carried_over`. A version stored under it is still served in place.

A version is addressed by its row, since a cited version URL must keep answering
(`resolve_version`). A row under the path's dataset id is served there, moved dataset or not.
Without one, an old `cv_` the pinned map (`datasets.pinned_version_map`) maps under the path's
dataset, as the v1 pair's dataset or as the dataset it moved to, answers `308` to the kept
version under that version's dataset (`Relocated`) while that version's own route serves it,
and that route's refusal otherwise: the map row is written with the unkept version row
(`keeping.store_in_place`), or before the keep of a version already built
(`pin_migration.map_pair`), so a keep that failed or is still running leaves a row naming a
version that is stored unkept and past its expiry, or withdrawn, and a rerun of the keep
brings the `308` back. Two v1 datasets with the same rows share
an old `cv_`, and each path follows its pair. A version of a moved dataset with no mapping
answers `404 version_unknown` with `next` naming the dataset it moved to. An `ocv_` under a
mapped `ops_` answers `308` to that dataset alone, since no version succeeds it
(`moved_derived_version`). `install_moved_handler` answers `DatasetMoved` and `Relocated` on
an app.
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


class Relocated(Exception):
    """Raised inside a request for version `version_id` of `dataset_id` that another version
    answers for, to answer `308`. With a `new_version_id` the location is the request's path
    with those two id segments replaced by `new_dataset_id` and `new_version_id`, under the
    route that served the request, with the rest of the path and the query kept. With none the
    version has no successor, and the location is the dataset `new_dataset_id` alone."""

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
    """The `404 dataset_unknown` problem for `dataset_id`, with `next` naming the definition
    post."""
    return ProblemError(
        "dataset_unknown",
        detail=f"No dataset {dataset_id} is stored. Post its definition to store it.",
        next_requests=[DEFINITION_POST],
    )


def missing_input_code(missing: InputMissing) -> str:
    """The code of a derived definition's input the store does not have: a fixed input names a
    dataset and a version, and either can be the missing one."""
    return "version_unknown" if missing.member == "version" else "dataset_unknown"


def not_carried_over(dataset_id: str) -> ProblemError:
    """The `410` problem for an old id that the importer set aside."""
    return ProblemError(
        "dataset_not_carried_over",
        detail=f"{dataset_id} is a version 1 dataset that has no version 2 dataset.",
    )


def moved_to(tx: Transaction, dataset_id: str, *, stored: bool = False) -> str | None:
    """The identity version 2 id the id map has for `dataset_id`, or `None` when it has none.
    `stored` says that the caller reads what is stored on `dataset_id` already, which an old id
    that the importer set aside still serves. Such an id takes nothing new.

    Raises:
        ProblemError: `410 dataset_not_carried_over` when `datasets.held_id` has `dataset_id`,
            unless `stored`.
    """
    old = v2_versions.get_old_id(tx, dataset_id)
    if old is None:
        return None
    if old.new_id is None and not stored:
        raise not_carried_over(dataset_id)
    return old.new_id


def set_aside_datasets(store: DatasetStore, dataset_ids: Collection[str | None]) -> set[str]:
    """Those of `dataset_ids` that the importer set aside, for `versions.dataset_ref`. One read of
    the ids, or none when each is `None`."""
    named = {dataset_id for dataset_id in dataset_ids if dataset_id is not None}
    if not named:
        return set()
    with store.transaction() as tx:
        return v2_versions.set_aside_among(tx, named)


def check_moved(tx: Transaction, dataset_id: str) -> None:
    """Raise when `dataset_id` is an old id that the id map has, or that the importer set aside.

    Raises:
        DatasetMoved: the map's identity version 2 id for `dataset_id`.
        ProblemError: as `moved_to`.
    """
    new_id = moved_to(tx, dataset_id)
    if new_id is not None:
        raise DatasetMoved(dataset_id, new_id)


def registered_dataset(tx: Transaction, dataset_id: str) -> KnownDataset | None:
    """The registered dataset `dataset_id`, or `None` when `spec_registry` does not record it.

    Raises:
        DatasetMoved: the id map has `dataset_id`.
        ProblemError: as `check_moved`.
    """
    identity_version = v2_versions.registered_identity_version(tx, dataset_id)
    if identity_version != "2":
        check_moved(tx, dataset_id)
    if identity_version is None:
        return None
    return KnownDataset(id=dataset_id, identity_version=identity_version)


def dataset_stands(tx: Transaction, known: KnownDataset) -> bool:
    """Whether the registered dataset `known` is stored. A version 1 dataset always is, an
    identity version 2 one while its dataset row stands. The daily delete of unused definitions
    removes the dataset row and keeps the registry row."""
    return known.identity_version != "2" or v2_versions.get_dataset(tx, known.id) is not None


@dataclass(frozen=True, slots=True)
class KnownDefinition:
    """A dataset a read route serves: one the registry records, or one only a definition row
    an answer stored has. `stored` is its definition, `None` for a registered dataset with no
    stored definition, and `registered` whether the registry records it."""

    dataset: KnownDataset
    stored: StoredDefinition | None
    registered: bool


class DefinitionQuarantined(Exception):
    """The definition of `dataset_id` is quarantined, since two definitions hash to it."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


def known_definition(tx: Transaction, dataset_id: str) -> KnownDefinition:
    """The dataset `dataset_id` as a read route serves it, read inside `tx`, in which it
    writes nothing.

    Raises:
        DatasetMoved: the id map has `dataset_id`, whatever its spelling.
        DefinitionQuarantined: `dataset_id` is quarantined.
        ProblemError: as `check_moved`, and `dataset_unknown` when neither a stored registered dataset
            (`dataset_stands`) nor a definition row that hashes to `dataset_id` records it.
    """
    check_moved(tx, dataset_id)
    return definition_at_id(tx, dataset_id)


def _registry_definition(tx: Transaction, dataset_id: str) -> StoredDefinition | None:
    quarantined_ids, found = read_stored_definitions(tx, [dataset_id])
    if quarantined_ids:
        raise DefinitionQuarantined(dataset_id)
    return found.get(dataset_id)


def record_definition(tx: Transaction, dataset_id: str) -> StoredDefinition:
    """Read the exact identity for a record, even after a public move or expiry.

    A Search answer can name an unregistered definition. Read its validated row
    without promoting it or changing its retention.
    """
    stored = _registry_definition(tx, dataset_id) or _row_definition(tx, dataset_id)
    if stored is None:
        raise dataset_unknown(dataset_id)
    return stored


def definition_at_id(tx: Transaction, dataset_id: str) -> KnownDefinition:
    """Read the definition by its stored id. A fixed version can refer to the
    old id after a move. Apply the same quarantine and existence checks."""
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
    """The definition row of `dataset_id` as the registry would store it, or `None` when no
    row is stored, a `spec1` row does not hash to `dataset_id`, or a version 2 row is one the
    grammar does not read or whose bytes do not hash to `dataset_id`.

    An identity version 2 row holds the canonical public definition and is read by its RFC
    8785 bytes (`identity.row_identity`), with no alias table, taxonomy or graph read. Promotion
    (`builds.promote_definition`) and the repair (`definition_repair.repair_definition_rows`,
    through `identity.canonical_row`) read it the same way (`identity.read_row`), so the three
    agree on every row. A row is a memo the next
    answer naming the dataset writes again (`naming.Named.put`), so a row that fails the read
    is read as no row, logged once at error naming the definition row and the id, and none of
    its bytes are served.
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

    Raises:
        Relocated: the version has no row under `dataset_id` and the pinned map maps it
            under `dataset_id` (`pinned_map.pinned_version_under`) to a version its own route
            serves. The path names that version under its dataset.
        ProblemError: `410` for a withdrawn, replaced or expired version, and `404
            version_unknown` for an id with no row of this dataset, with `next` naming the
            moved-to dataset when the id map has `dataset_id` and not the version. A
            mapped version its own route does not serve answers that route's refusal: `410`
            for one withdrawn or expired, and `404 version_unknown` for one with no row yet.
    """
    version = v2_versions.get_version(tx, version_id)
    if version is None or version.dataset_id != dataset_id:
        mapping = pinned_map.pinned_version_under(tx, dataset_id, version_id)
        if mapping is not None:
            # The map row is written with the unkept row (`keeping.store_in_place`) or before
            # the keep of a built version (`pin_migration.map_pair`), so the target may be
            # stored unkept and past its expiry, or withdrawn: its own route's refusal answers.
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
    """The `308` to the dataset an `ops_` id moved to, which its `ocv_` `version_id` answers,
    or `None` when the id map does not have `dataset_id`.

    Raises:
        ProblemError: as `moved_to`.
    """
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
"""The prefix of every first-party operation's path, each of which answers `no-store`."""


def _replaced(request: Request, old: str, new: str) -> str:
    """The request's path with the segments `old`, wherever the route's prefix puts them,
    replaced by `new`, and its query kept. `old` is matched as whole segments only."""
    path = re.sub(re.escape(old) + "(?=/|$)", lambda _: new, request.url.path, count=1)
    query = request.url.query
    return f"{path}?{query}" if query else path


def moved_location(request: Request, exc: DatasetMoved) -> str:
    """The request's path with the dataset id segment replaced by the moved-to id, and its
    query kept."""
    return _replaced(request, f"/datasets/{exc.old_id}", f"/datasets/{exc.new_id}")


def relocated_location(request: Request, exc: Relocated) -> str:
    """The location of `exc`'s `308` for `request` (`Relocated`)."""
    if exc.new_version_id is None:
        return f"/v2/datasets/{exc.new_dataset_id}"
    return _replaced(
        request,
        f"/datasets/{exc.dataset_id}/versions/{exc.version_id}",
        f"/datasets/{exc.new_dataset_id}/versions/{exc.new_version_id}",
    )


def _redirect(request: Request, location: str) -> Response:
    """The `308` to `location`: `no-store` on a first-party operation, as its other answers
    are, and short on a public route."""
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
    """Answer a `DatasetMoved` or `Relocated` raised inside a request `app` serves with its
    `308`."""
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
