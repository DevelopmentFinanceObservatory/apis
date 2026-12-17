"""What a `/v2` dataset or version id names: the one resolver the datasets routes ask.

`resolve_dataset` answers a dataset id with `Registered`, a dataset `spec_registry` records,
or `Defined`, a dataset an answer named whose unexpired identity version 2 definition row
(`stores.database.definition_rows`) hashes to the id, and refuses any other id with
`404 dataset_unknown`. A registered identity version 2 dataset is stored while its dataset row
stands: the daily delete removes the row of a definition unused for 12 months and keeps the
registry row, and the id then answers `404 dataset_unknown` until its definition is posted
again or an answer names it. Route 6 serves both, route 9 lists a `Defined` dataset's versions as
an empty page, and route 8 alone promotes a `Defined` dataset into the registry
(`builds.promote_definition`). A deployment with identity version 2 off reads no row.

An old id the id map (`datasets.id_map`) has is moved. A dataset id the map has, an identity
version 1 `spec_` or an `ops_`, answers `308` to the same path on its identity version 2
dataset, with the query kept, for as long as the map has the row. Only publishable mappings
are written to the map, so a row means moved. The lookup raises `DatasetMoved` for one even
when the registry records it, since a version 1 id stays registered for the v1 routes. An
identity version 2 id is never an old id, so its lookup reads no map row.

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

import logging
from dataclasses import dataclass

from dfo_spec_kit.identity import IdentityError
from fastapi import FastAPI, Request, Response

from dfo_apis.stores.database import definition_rows, pinned_map, v2_versions
from dfo_apis.stores.database.definition_rows import DefinitionRow
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.specs.runtime import enabled_rules, mint_version
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.versions import available_version, version_problem

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Registered:
    """A dataset whose definition `spec_registry` records, with that definition's identity
    version."""

    id: str
    identity_version: str


@dataclass(frozen=True, slots=True)
class Defined:
    """A dataset the registry does not record, known by the unexpired identity version 2
    definition row an answer stored: the row, and the canonical public definition it hashes to
    `id`, computed in memory."""

    id: str
    row: DefinitionRow
    canonical: bytes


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


def registered_dataset(tx: Transaction, dataset_id: str) -> Registered | None:
    """The registered dataset `dataset_id`, or `None` when `spec_registry` does not record it.

    Raises:
        DatasetMoved: the id map has `dataset_id`.
    """
    identity_version = v2_versions.registered_identity_version(tx, dataset_id)
    if identity_version != "2":
        check_moved(tx, dataset_id)
    if identity_version is None:
        return None
    return Registered(id=dataset_id, identity_version=identity_version)


def _defined(tx: Transaction, dataset_id: str) -> Defined | None:
    """The `Defined` dataset of `dataset_id`'s definition row. `None` when the deployment has
    identity version 2 off, when no unexpired row is stored, and for a row of another identity
    version or one that does not hash to `dataset_id`."""
    if mint_version() != 2:
        return None
    row = definition_rows.read_definition_row(tx, dataset_id)
    if row is None or row.identity_version != 2:
        return None
    try:
        _, canonical = prepare_definition(
            row.definition, rules=enabled_rules(), supplied_id=dataset_id
        )
    except IdentityError as exc:
        logger.warning("definition row of %s does not define it: %s", dataset_id, exc.category)
        return None
    return Defined(id=dataset_id, row=row, canonical=canonical)


def resolve_dataset(tx: Transaction, dataset_id: str) -> Registered | Defined:
    """What `dataset_id` names: the registered dataset, or the dataset its definition row
    defines.

    Raises:
        ProblemError: `dataset_unknown` when neither the registry nor a definition row has the
            dataset, or the registry has it at identity version 2 with no dataset row and no
            definition row has it.
        DatasetMoved: the id map has `dataset_id`.
    """
    found = registered_dataset(tx, dataset_id)
    if found is not None and (
        found.identity_version != "2" or v2_versions.get_dataset(tx, dataset_id) is not None
    ):
        return found
    defined = _defined(tx, dataset_id)
    if defined is None:
        raise dataset_unknown(dataset_id)
    return defined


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
    "Defined",
    "Registered",
    "Relocated",
    "check_moved",
    "dataset_unknown",
    "install_moved_handler",
    "moved_derived_version",
    "registered_dataset",
    "resolve_dataset",
    "resolve_version",
]
