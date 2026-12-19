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
when the registry records it, since a version 1 id stays registered for the v1 routes. An
identity version 2 id is never an old id, so `registered_dataset` reads no map row for one.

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
answers `404 not_found` with `next` naming the dataset it moved to. An `ocv_` under a
mapped `ops_` answers `308` to that dataset alone, since no version succeeds it
(`moved_derived_version`). `install_moved_handler` answers `DatasetMoved` and `Relocated` on
an app.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1
from dfo_spec_kit.identity import IdentityError
from fastapi import FastAPI, Request, Response

from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.database import definition_rows, pinned_map, v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.specs.errors import StoredBytesMismatch
from dfo_apis.stores.specs.identity import recompute_identity, row_identity
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_apis.stores.specs.runtime import mint_version, registry_projection
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.codes import DEFINITION_POST
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.versions import available_version, version_problem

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
    """Raised inside a `/v2` request to answer `308` with the request path's `old_prefix`
    replaced by `new_prefix`. With `keep_rest` the rest of the path and the query are kept.
    Without it the location is `new_prefix` alone."""

    def __init__(self, old_prefix: str, new_prefix: str, *, keep_rest: bool) -> None:
        super().__init__(old_prefix)
        self.old_prefix = old_prefix
        self.new_prefix = new_prefix
        self.keep_rest = keep_rest


def dataset_unknown(dataset_id: str) -> ProblemError:
    """The `404 dataset_unknown` problem for `dataset_id`, with `next` naming the definition
    post."""
    return ProblemError(
        "dataset_unknown",
        detail=f"No dataset {dataset_id} is stored. Post its definition to store it.",
        next_requests=[DEFINITION_POST],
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


def dataset_stands(tx: Transaction, known: KnownDataset) -> bool:
    """Whether the registered dataset `known` is stored. A version 1 dataset always is, an
    identity version 2 one while its dataset row stands. The daily delete of unused definitions
    removes the dataset row and keeps the registry row."""
    return known.identity_version != "2" or v2_versions.get_dataset(tx, known.id) is not None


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
        ProblemError: `dataset_unknown` when neither a stored registered dataset
            (`dataset_stands`) nor a definition row that hashes to `dataset_id` records it.
    """
    check_moved(tx, dataset_id)
    return definition_at_id(tx, dataset_id)


def definition_at_id(tx: Transaction, dataset_id: str) -> KnownDefinition:
    """Read the definition by its stored id. A fixed version can refer to the
    old id after a move. Apply the same quarantine and existence checks."""
    quarantined_ids, found = read_stored_definitions(tx, [dataset_id])
    if quarantined_ids:
        raise DefinitionQuarantined(dataset_id)
    identity_version = v2_versions.registered_identity_version(tx, dataset_id)
    if identity_version is not None:
        known = KnownDataset(id=dataset_id, identity_version=identity_version)
        if dataset_stands(tx, known):
            return KnownDefinition(dataset=known, stored=found.get(dataset_id), registered=True)
    stored = _row_definition(tx, dataset_id)
    if stored is None:
        raise dataset_unknown(dataset_id)
    known = KnownDataset(id=dataset_id, identity_version=stored.identity_version)
    return KnownDefinition(dataset=known, stored=stored, registered=False)


def _row_definition(tx: Transaction, dataset_id: str) -> StoredDefinition | None:
    """The definition row of `dataset_id` as the registry would store it, or `None` when no
    row is stored, a `spec1` row does not hash to `dataset_id`, a version 2 row is one the
    grammar does not read or whose bytes do not hash to `dataset_id`, or it states identity
    version 2 while version 2 is off.

    An identity version 2 row holds the canonical public definition and is read by its RFC
    8785 bytes (`identity.row_identity`), with no alias table, taxonomy or graph read. Promotion
    (`builds.promote_definition`) and the repair job (`definition_repair._defines`) read it the
    same way, so the three agree on every row. A row is a memo the next answer naming the
    dataset writes again (`naming.Named.put`), so a row whose bytes hash to another id is read
    as no row, logged at error with the id, and none of its bytes are served.
    """
    row = definition_rows.read_definition_row(tx, dataset_id)
    if row is None:
        return None
    try:
        if row.identity_version == SPEC1:
            version = SPEC1
            recomputed = recompute_identity(row.definition)
        elif row.identity_version == 2 and mint_version() == 2:
            version = "2"
            try:
                recomputed = row_identity(dataset_id, row.definition)
            except StoredBytesMismatch:
                logger.error(
                    "definition row of %s does not hash to it and is not served", dataset_id
                )
                return None
        else:
            return None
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


def resolve_version(tx: Transaction, *, dataset_id: str, version_id: str) -> Version:
    """The available version `version_id` of `dataset_id`, read by its row first.

    Raises:
        Relocated: the version has no row under `dataset_id` and the pinned map maps it
            under `dataset_id` (`pinned_map.pinned_version_under`) to a version its own route
            serves. The path names that version under its dataset.
        ProblemError: `410` for a withdrawn, replaced or expired version, `404 not_found` with
            `next` naming the moved-to dataset when the id map has `dataset_id` and not the
            version, and `404 not_found` for any other id with no row of this dataset. A
            mapped version its own route does not serve answers that route's refusal: `410`
            for one withdrawn or expired, and `404 not_found` for one with no row yet.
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
                f"/v2/datasets/{dataset_id}/versions/{version_id}",
                f"/v2/datasets/{kept.dataset_id}/versions/{kept.version_id}",
                keep_rest=True,
            )
        moved = v2_versions.get_id_mapping(tx, dataset_id)
        if moved is not None and (
            version_problem(tx, dataset_id=dataset_id, version_id=version_id, version=None) is None
        ):
            raise ProblemError(
                "not_found",
                detail=f"No version {version_id} of {dataset_id}, which moved to {moved.new_id}.",
                next_requests=[{"method": "GET", "href": f"/v2/datasets/{moved.new_id}"}],
            )
    return available_version(tx, dataset_id=dataset_id, version_id=version_id)


def moved_derived_version(tx: Transaction, dataset_id: str) -> Relocated | None:
    """The `308` to the dataset an `ops_` id moved to, which an `ocv_` of it answers, or `None`
    when the id map does not have `dataset_id`."""
    mapping = v2_versions.get_id_mapping(tx, dataset_id)
    if mapping is None:
        return None
    return Relocated(
        f"/v2/datasets/{dataset_id}", f"/v2/datasets/{mapping.new_id}", keep_rest=False
    )


def _replaced(request: Request, old: str, new: str) -> str:
    """The request's path with its prefix `old` replaced by `new`, and its query kept."""
    path = request.url.path
    if path == old or path.startswith(old + "/"):
        path = new + path[len(old) :]
    query = request.url.query
    return f"{path}?{query}" if query else path


def moved_location(request: Request, exc: DatasetMoved) -> str:
    """The request's path with the dataset id segment replaced by the moved-to id, and its
    query kept."""
    return _replaced(request, f"/v2/datasets/{exc.old_id}", f"/v2/datasets/{exc.new_id}")


def _redirect(location: str) -> Response:
    return Response(
        status_code=308,
        headers={"Location": location, "Cache-Control": CacheClass.SHORT.cache_control},
    )


async def _on_moved(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, DatasetMoved)
    return _redirect(moved_location(request, exc))


async def _on_relocated(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, Relocated)
    if not exc.keep_rest:
        return _redirect(exc.new_prefix)
    return _redirect(_replaced(request, exc.old_prefix, exc.new_prefix))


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
    "moved_derived_version",
    "registered_dataset",
    "resolve_version",
]
