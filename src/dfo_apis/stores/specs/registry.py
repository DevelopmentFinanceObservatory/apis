"""Synchronous write registry for canonical definitions.

A collision commits no registry change, quarantines both versions in a separate transaction and
raises, and a quarantined id stays ambiguous. Every registration of a version 2 definition writes
its `v2_dataset` row, so a registered id without one had its definition removed by the daily delete.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import Literal, Protocol, cast

from dfo_spec_kit import identity

from dfo_apis.stores.database.connection import store_is_unavailable
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import (
    Withdrawal,
    insert_dataset,
    touch_dataset,
    withdrawals_of,
)
from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecIdMismatch,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
    StoredBytesMismatch,
)
from dfo_apis.stores.specs.identity import (
    RecomputedIdentity,
    posted_identity,
    stored_identity,
)
from dfo_apis.stores.specs.inputs import resolved_inputs
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_data_tools.platform.wire.store_errors import safe_diagnostics

logger = logging.getLogger(__name__)


# Alert policies match this marker.
IDENTITY_COLLISION_QUARANTINED_MARKER = "identity_collision_quarantined"


@dataclass(frozen=True)
class RegisteredDefinition:
    spec_id: str
    schema_version: int
    inserted: bool


class SpecRegistry(Protocol):
    def register_definition(
        self,
        *,
        identity_definition: object,
        schema_version: int,
        supplied_spec_id: str,
        trace_id: str | None = None,
    ) -> RegisteredDefinition:
        """Raises on an id mismatch or a collision."""
        ...

    def register_served_definition(
        self,
        *,
        served: RecomputedIdentity,
        schema_version: int,
        posted_spec_id: str | None,
        trace_id: str | None = None,
    ) -> StoredDefinition:
        """The stored definition of `served`, registered when absent and bound to `posted_spec_id`.

        A call that raises binds nothing. Raises `IdentityQuarantined` or `IdentityCollision`.
        """
        ...


@dataclass(frozen=True)
class _Registration:
    inserted: bool
    held_bytes: bytes
    already_quarantined: bool
    dataset_inserted: bool = False


def _registry_version(document: dict[str, object]) -> str:
    version = document.get("identity_version") if isinstance(document, dict) else None
    if version == identity.IDENTITY_VERSION:
        return identity.IDENTITY_VERSION
    if type(version) is int and version == 2:
        return "2"
    raise identity.IdentityError(
        "unsupported_identity_version", "Missing or invalid identity version"
    )


def _register_in(
    tx: Transaction,
    recomputed: RecomputedIdentity,
    *,
    schema_version: int,
    trace_id: str | None,
) -> _Registration:
    document = json.loads(recomputed.identity_bytes)
    inserted_row = tx.fetch_one(
        "INSERT INTO datasets.spec_registry "
        "(spec_id, identity_version, identity_bytes, identity_digest, trace_id) "
        "VALUES (%s, %s, %s, %s, %s) "
        "ON CONFLICT (spec_id) DO NOTHING RETURNING spec_id",
        (
            recomputed.spec_id,
            _registry_version(document),
            recomputed.identity_bytes,
            recomputed.identity_digest,
            trace_id,
        ),
    )
    inserted = inserted_row is not None
    already_quarantined = False
    dataset_inserted = False
    if inserted:
        held_bytes = recomputed.identity_bytes
    else:
        existing = tx.fetch_one(
            "SELECT identity_bytes FROM datasets.spec_registry WHERE spec_id = %s",
            (recomputed.spec_id,),
        )
        assert existing is not None, (
            "spec_registry row missing immediately after a conflicting insert"
        )
        held_bytes = cast(bytes, existing["identity_bytes"])

    if held_bytes == recomputed.identity_bytes:
        # Quarantine entries need an existing id, so new ids skip this query.
        if not inserted:
            quarantine_row = tx.fetch_one(
                "SELECT 1 FROM datasets.identity_quarantine "
                "WHERE id_kind = %s AND subject_id = %s LIMIT 1",
                ("spec", recomputed.spec_id),
            )
            already_quarantined = quarantine_row is not None
        if not already_quarantined:
            # Store the canonical projection so readers reproduce the minted id.
            tx.execute(
                "INSERT INTO datasets.spec_definition "
                "(spec_id, schema_version, definition) VALUES (%s, %s, %s) "
                "ON CONFLICT (spec_id, schema_version) DO NOTHING",
                (
                    recomputed.spec_id,
                    schema_version,
                    {
                        "schema_version": schema_version,
                        "spec_id": recomputed.spec_id,
                        "identity": document,
                    },
                ),
            )
            if document["identity_version"] == 2:
                dataset_inserted = insert_dataset(
                    tx, dataset_id=recomputed.spec_id, identity_version="2"
                )
    return _Registration(
        inserted=inserted,
        held_bytes=held_bytes,
        already_quarantined=already_quarantined,
        dataset_inserted=dataset_inserted,
    )


class InputMissing(Exception):
    """`member` is the member of a fixed input that names it, None for a bare dataset id."""

    def __init__(
        self,
        *,
        name: str,
        input_id: str,
        member: Literal["dataset", "version"] | None = None,
    ) -> None:
        super().__init__(f"input {name!r} names {input_id}, which is not stored")
        self.name = name
        self.input_id = input_id
        self.member = member


class InputWithdrawn(InputMissing):
    """A fixed input names a withdrawn version. A caller with no `410` answers it as `InputMissing`."""

    def __init__(self, *, name: str, input_id: str, withdrawal: Withdrawal) -> None:
        super().__init__(name=name, input_id=input_id, member="version")
        self.withdrawal = withdrawal


# These inputs need no row here: the id map or the version 1 registry keeps them.
_KEPT_ELSEWHERE = (
    "EXISTS (SELECT 1 FROM datasets.id_map m WHERE m.old_id = i.id) "
    "OR EXISTS (SELECT 1 FROM datasets.spec_registry r WHERE r.spec_id = i.id "
    "AND r.identity_version <> '2')"
)


def _lock_inputs(tx: Transaction, original: Mapping[str, str | dict[str, str]]) -> None:
    """Lock each input's row `FOR KEY SHARE`, versions then datasets, each in id order.

    That is the order of the definition delete, which locks `FOR UPDATE`. Each withdrawal is read
    after its lock. Raises `InputWithdrawn` or `InputMissing`.
    """
    inputs = resolved_inputs(tx, original)
    named = {name: value for name, value in inputs.items() if isinstance(value, str)}
    fixed = {name: value for name, value in inputs.items() if isinstance(value, dict)}
    versions = sorted({value["version"] for value in fixed.values()})
    datasets = sorted({*named.values(), *(value["dataset"] for value in fixed.values())})
    missing: set[str] = set()
    for table, column, ids in (
        ("v2_version", "id", versions),
        ("v2_dataset", "dataset_id", datasets),
    ):
        if not ids:
            continue
        locked = tx.fetch_all(
            f"SELECT {column} AS id FROM datasets.{table} WHERE {column} = ANY(%s) "
            f"ORDER BY {column} FOR KEY SHARE",
            (ids,),
        )
        absent = sorted(set(ids) - {cast(str, row["id"]) for row in locked})
        if absent:
            kept = tx.fetch_all(
                f"SELECT i.id FROM unnest(%s::text[]) AS i(id) WHERE {_KEPT_ELSEWHERE}",
                (absent,),
            )
            missing |= set(absent) - {cast(str, row["id"]) for row in kept}
    withdrawn = {withdrawal.version_id: withdrawal for withdrawal in withdrawals_of(tx, versions)}
    for name, value in sorted(fixed.items()):
        if (withdrawal := withdrawn.get(value["version"])) is not None:
            raise InputWithdrawn(name=name, input_id=value["version"], withdrawal=withdrawal)
    # Report the id in the submitted definition, even when its target is gone.
    for name, value in sorted(original.items()):
        if isinstance(value, str):
            if named[name] in missing:
                raise InputMissing(name=name, input_id=value)
        else:
            for member in ("version", "dataset"):
                if fixed[name][member] in missing:
                    raise InputMissing(name=name, input_id=value[member], member=member)
    for dataset_id in datasets:
        touch_dataset(tx, dataset_id, throttle=timedelta(0))


class V2Stored(StrEnum):
    """What `store_v2_definition` found: `NEW` when this call inserted the registry row or
    the dataset row, as when a definition the daily delete removed is stored again, `EXISTING`
    when both were there with the same bytes, `COLLIDED` when the registry had other bytes."""

    NEW = "new"
    EXISTING = "existing"
    COLLIDED = "collided"


def store_v2_definition(
    tx: Transaction, *, dataset_id: str, canonical: bytes, schema_version: int
) -> V2Stored:
    """Register a canonical version 2 definition inside `tx`, writing only what is absent.

    Answers `COLLIDED`, writing nothing, on other bytes under the id. The bytes are proved, not
    canonicalised again, so a later alias row leaves them storable. Raises `SpecIdMismatch`,
    `IdentityError`, `IdentityQuarantined` or `InputMissing`.
    """
    if (computed := identity.mint_spec_id(canonical)) != dataset_id:
        raise SpecIdMismatch(supplied=dataset_id, computed=computed)
    recomputed = stored_identity(dataset_id, canonical)
    document = json.loads(canonical)
    if isinstance(inputs := document.get("inputs"), dict):
        _lock_inputs(tx, inputs)
    registration = _register_in(tx, recomputed, schema_version=schema_version, trace_id=None)
    if registration.held_bytes != recomputed.identity_bytes:
        return V2Stored.COLLIDED
    if registration.already_quarantined:
        raise IdentityQuarantined(subject_id=dataset_id, id_kind="spec")
    if registration.inserted or registration.dataset_inserted:
        return V2Stored.NEW
    return V2Stored.EXISTING


class LiveSpecRegistry:
    def __init__(self, *, store: DatasetStore) -> None:
        self._store = store

    def register_definition(
        self,
        *,
        identity_definition: object,
        schema_version: int,
        supplied_spec_id: str,
        trace_id: str | None = None,
    ) -> RegisteredDefinition:
        """Version 1 definitions alone; `store_v2_definition` stores version 2."""
        recomputed = posted_identity(identity_definition)
        if supplied_spec_id != recomputed.spec_id:
            raise SpecIdMismatch(supplied=supplied_spec_id, computed=recomputed.spec_id)
        return self._register(recomputed, schema_version=schema_version, trace_id=trace_id)

    def register_canonical(
        self,
        *,
        canonical: bytes,
        schema_version: int,
        supplied_spec_id: str,
        trace_id: str | None = None,
    ) -> RegisteredDefinition:
        """The collision path of `store_v2_definition`, which quarantines the clashing bytes."""
        if (computed := identity.mint_spec_id(canonical)) != supplied_spec_id:
            raise SpecIdMismatch(supplied=supplied_spec_id, computed=computed)
        recomputed = stored_identity(supplied_spec_id, canonical)
        return self._register(recomputed, schema_version=schema_version, trace_id=trace_id)

    def _register(
        self, recomputed: RecomputedIdentity, *, schema_version: int, trace_id: str | None
    ) -> RegisteredDefinition:
        # Raise safe summaries outside the except block, to keep driver messages out of context.
        failure: str | None = None
        transient = False
        unavailable = False
        registration: _Registration | None = None
        try:
            with self._store.transaction() as tx:
                registration = _register_in(
                    tx, recomputed, schema_version=schema_version, trace_id=trace_id
                )
        except StoredBytesMismatch:
            raise
        except PoolTimeoutError as exc:
            failure = f"registering spec_id {recomputed.spec_id!r} failed: {safe_diagnostics(exc)}"
            unavailable = True
        except Exception as exc:
            failure = f"registering spec_id {recomputed.spec_id!r} failed: {safe_diagnostics(exc)}"
            transient = store_is_unavailable(exc)

        if failure is not None:
            if unavailable:
                raise SpecRegistryUnavailable(failure)
            raise SpecRegistryStoreError(failure, transient=transient)

        assert registration is not None, "registration transaction returned no outcome"
        self._refuse_unregistered(recomputed, registration, trace_id=trace_id)
        return RegisteredDefinition(
            spec_id=recomputed.spec_id,
            schema_version=schema_version,
            inserted=registration.inserted,
        )

    def register_served_definition(
        self,
        *,
        served: RecomputedIdentity,
        schema_version: int,
        posted_spec_id: str | None,
        trace_id: str | None = None,
    ) -> StoredDefinition:
        version = _registry_version(json.loads(served.identity_bytes))
        document = served.identity
        failure: str | None = None
        transient = False
        unavailable = False
        quarantined_ids: set[str] = set()
        stored: StoredDefinition | None = None
        registration: _Registration | None = None
        try:
            with self._store.transaction() as tx:
                spec_ids = [served.spec_id]
                if posted_spec_id is not None:
                    spec_ids.append(posted_spec_id)
                # Also checks the served ids already bound to each id.
                quarantined_ids, definitions = read_stored_definitions(tx, spec_ids)
                if not quarantined_ids:
                    stored = definitions.get(served.spec_id)
                    if stored is None:
                        registration = _register_in(
                            tx, served, schema_version=schema_version, trace_id=trace_id
                        )
                    else:
                        registration = _Registration(
                            inserted=False,
                            held_bytes=stored.identity_bytes,
                            already_quarantined=False,
                        )
                    # The binding is the last write, made only when nothing below raises.
                    if (
                        posted_spec_id is not None
                        and registration.held_bytes == served.identity_bytes
                        and not registration.already_quarantined
                    ):
                        tx.execute(
                            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) "
                            "VALUES (%s, %s) "
                            "ON CONFLICT (posted_spec_id, served_spec_id) DO NOTHING",
                            (posted_spec_id, served.spec_id),
                        )
        except StoredBytesMismatch:
            raise
        except PoolTimeoutError as exc:
            failure = f"registering spec_id {served.spec_id!r} failed: {safe_diagnostics(exc)}"
            unavailable = True
        except Exception as exc:
            failure = f"registering spec_id {served.spec_id!r} failed: {safe_diagnostics(exc)}"
            transient = store_is_unavailable(exc)

        if failure is not None:
            if unavailable:
                raise SpecRegistryUnavailable(failure)
            raise SpecRegistryStoreError(failure, transient=transient)

        if quarantined_ids:
            raise IdentityQuarantined(subject_id=sorted(quarantined_ids)[0], id_kind="spec")
        assert registration is not None, "served definition neither read nor registered"
        self._refuse_unregistered(served, registration, trace_id=trace_id)
        if stored is not None:
            return stored
        return StoredDefinition(
            spec_id=served.spec_id,
            schema_version=schema_version,
            identity=document,
            identity_version=version,
            identity_bytes=served.identity_bytes,
            identity_digest=served.identity_digest,
        )

    def _refuse_unregistered(
        self,
        recomputed: RecomputedIdentity,
        registration: _Registration,
        *,
        trace_id: str | None,
    ) -> None:
        if registration.held_bytes != recomputed.identity_bytes:
            self._quarantine(
                id_kind="spec",
                subject_id=recomputed.spec_id,
                held_bytes=registration.held_bytes,
                incoming_bytes=recomputed.identity_bytes,
                trace_id=trace_id,
            )
            raise IdentityCollision(subject_id=recomputed.spec_id)
        if registration.already_quarantined:
            raise IdentityQuarantined(subject_id=recomputed.spec_id, id_kind="spec")

    def _quarantine(
        self,
        *,
        id_kind: str,
        subject_id: str,
        held_bytes: bytes,
        incoming_bytes: bytes,
        trace_id: str | None,
    ) -> None:
        """Quarantine in a separate transaction. The marker is logged first, so alerts fire if the
        insert fails.
        """
        logger.error(
            "%s id_kind=%s subject_id=%s trace_id=%s",
            IDENTITY_COLLISION_QUARANTINED_MARKER,
            id_kind,
            subject_id,
            trace_id,
        )

        # Raise safe diagnostics after the except block, to keep driver messages out of context.
        failure: str | None = None
        transient = False
        try:
            with self._store.transaction() as tx:
                tx.execute(
                    "INSERT INTO datasets.identity_quarantine "
                    "(id_kind, subject_id, held_bytes, incoming_bytes, trace_id) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (id_kind, subject_id, held_bytes, incoming_bytes, trace_id),
                )
        except Exception as exc:
            failure = f"quarantining {id_kind} id {subject_id!r} failed: {safe_diagnostics(exc)}"
            transient = store_is_unavailable(exc)

        if failure is not None:
            logger.error(
                "quarantine insert failed after the collision marker above: "
                "id_kind=%s subject_id=%s",
                id_kind,
                subject_id,
            )
            raise SpecRegistryStoreError(failure, transient=transient)
