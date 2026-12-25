"""Synchronous write registry for canonical definitions.

`register_definition` recomputes the identity-core document, verifies the supplied id, then
inserts or byte-compares canonical JCS bytes. A collision commits no registry change, stores
both versions in a separate quarantine transaction, logs the stable alert marker, and raises.
Quarantined ids remain ambiguous even when a later registration matches either version.
`register_served_definition` registers a served definition when absent and binds it to the
posted id it serves in `datasets.spec_alias`, in one transaction. `store_v2_definition`
registers an identity version 2 definition inside a caller's transaction. Every registration
of an identity version 2 definition, through any of the three, also writes its `v2_dataset`
row when absent, so a registered identity version 2 id with no dataset row is one whose
definition the daily delete removed (`dfo_apis.v2.known.resolve_dataset`).
`store_v2_definition` of a derived definition first locks the rows of its inputs against that
delete (`InputMissing`).
SQL is schema-qualified. Async callers use a worker thread. Reading belongs to `SpecReader`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import Protocol, cast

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
    recompute_identity,
    stored_identity,
)
from dfo_apis.stores.specs.inputs import resolved_inputs
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_apis.stores.specs.runtime import mint_version
from dfo_data_tools.platform.wire.store_errors import safe_diagnostics

logger = logging.getLogger(__name__)


# Cloud Logging alert policies use this stable marker.
IDENTITY_COLLISION_QUARANTINED_MARKER = "identity_collision_quarantined"


@dataclass(frozen=True)
class RegisteredDefinition:
    """Verified spec id and version, with whether this call inserted the registry row."""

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
        """Recompute and verify identity, then insert or compare canonical bytes.

        Raises on mismatch or collision.
        """
        ...

    def register_served_definition(
        self,
        *,
        served: RecomputedIdentity,
        schema_version: int,
        posted_spec_id: str | None,
        trace_id: str | None = None,
    ) -> StoredDefinition:
        """Return the stored definition of the served identity `served`, registering it at
        `schema_version` when absent, and bind it to `posted_spec_id` when one is given.

        One transaction reads, registers and binds, and the binding is its last write. A
        An existing binding does not add any row, and a call that raises binds nothing.
        Raises `IdentityQuarantined` when the served id, the posted id or a served id already
        bound to either is quarantined, the rule every `SpecReader` read applies. Raises `IdentityCollision`, quarantining the served id, when the registry
        contains other identity bytes under it.
        """
        ...


@dataclass(frozen=True)
class _Registration:
    """What one registration attempt found: whether it inserted the registry row, the bytes
    the registry has, whether the id is quarantined, and whether it inserted the identity
    version 2 dataset row."""

    inserted: bool
    held_bytes: bytes
    already_quarantined: bool
    dataset_inserted: bool = False


def _registry_version(document: dict[str, object]) -> str:
    """Map only the two defined JSON tags to the registry text column."""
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
    """Inside `tx`, insert the registry row of `recomputed` or read the bytes stored under its id,
    and store its definition when the bytes match and the id is not quarantined, with the
    dataset row of an identity version 2 definition."""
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
        # Quarantine entries require an existing id, so new ids skip this query.
        if not inserted:
            quarantine_row = tx.fetch_one(
                "SELECT 1 FROM datasets.identity_quarantine "
                "WHERE id_kind = %s AND subject_id = %s LIMIT 1",
                ("spec", recomputed.spec_id),
            )
            already_quarantined = quarantine_row is not None
        if not already_quarantined:
            # Store the canonical projection so readers reproduce the minted spec id.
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
    """The derived definition `store_v2_definition` was given names an input the store does
    not have: `name` is the input's name and `input_id` the dataset or version id it names."""

    def __init__(self, *, name: str, input_id: str) -> None:
        super().__init__(f"input {name!r} names {input_id}, which is not stored")
        self.name = name
        self.input_id = input_id


class InputWithdrawn(InputMissing):
    """The fixed input `name` of the derived definition `store_v2_definition` was given names
    the version `input_id`, which is withdrawn (`v2_versions.get_withdrawal`): `withdrawal` is
    its withdrawal. A caller that
    has no `410` for it answers it as `InputMissing`."""

    def __init__(self, *, name: str, input_id: str, withdrawal: Withdrawal) -> None:
        super().__init__(name=name, input_id=input_id)
        self.withdrawal = withdrawal


# An input id that does not need a row here: the id map has it, so the dataset or version the
# map names stays while the map row does (the definition delete keeps a dataset the map names),
# or the registry has it at identity version 1, which the definition delete never removes.
_KEPT_ELSEWHERE = (
    "EXISTS (SELECT 1 FROM datasets.id_map m WHERE m.old_id = i.id) "
    "OR EXISTS (SELECT 1 FROM datasets.spec_registry r WHERE r.spec_id = i.id "
    "AND r.identity_version <> '2')"
)


def _lock_inputs(tx: Transaction, original: Mapping[str, str | dict[str, str]]) -> None:
    """Lock the row of each input of a derived definition `FOR KEY SHARE` until `tx` ends:
    each fixed input's `v2_version` row, then each named dataset's `v2_dataset` row, each in id
    order, the order the definition delete locks a dataset's version rows and then its dataset
    row (`v2_versions.delete_definition`). That delete takes its locks `FOR UPDATE`, so it
    either commits first, and the input is found missing here, or waits for `tx` and then
    finds the stored definition naming the input. Each input dataset with a row is touched, as
    a use.

    Each fixed input's withdrawal is read after its row lock, so a takedown that
    committed after the route's checks refuses the store. One that commits later is ordered
    after the store, as a takedown of any input of a stored definition is.

    Raises:
        InputWithdrawn: a fixed input's version is withdrawn.
        InputMissing: an input's dataset or version has no row and is not kept elsewhere
            (`_KEPT_ELSEWHERE`).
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
    # Report the id in the submitted definition, even when its target disappeared.
    for name, value in sorted(original.items()):
        if isinstance(value, str):
            if named[name] in missing:
                raise InputMissing(name=name, input_id=value)
        else:
            for field in ("version", "dataset"):
                if fixed[name][field] in missing:
                    raise InputMissing(name=name, input_id=value[field])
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
    """Inside `tx`, register the canonical identity version 2 definition `canonical` under
    `dataset_id` with the dataset's `v2_dataset` row (`_register_in`). Each write inserts when
    absent, so a second call writes nothing and answers `EXISTING`. Answer `COLLIDED`, having
    written nothing, when the registry has other bytes under `dataset_id`:
    `LiveSpecRegistry.register_canonical` of the same bytes quarantines that collision and
    raises it. A derived definition first locks the rows of its inputs (`_lock_inputs`).

    `canonical` is stored as given, proved by its bytes alone (`identity.stored_identity`):
    a new definition is canonicalised under the current rules before it reaches the store, and
    a restore or a promotion hands over bytes the registry or a definition row already holds,
    so an alias row added since leaves them storable.

    Raises:
        SpecIdMismatch: `canonical` does not hash to `dataset_id`.
        IdentityError: `canonical` is not the RFC 8785 encoding of an identity version 2
            definition (`identity.stored_identity`).
        IdentityQuarantined: `dataset_id` is quarantined.
        InputMissing: the definition is derived and an input is not stored.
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
    """`DatasetStore` implementation of `SpecRegistry`."""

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
        """As `SpecRegistry.register_definition`. Every `/api` door that stores a posted
        definition calls it, so it refuses an identity version 2 one, with `IdentityError`,
        while `runtime.mint_version` is not 2."""
        if (
            isinstance(identity_definition, dict)
            and identity_definition.get("identity_version") == 2
            and mint_version() != 2
        ):
            raise identity.IdentityError(
                "unsupported_identity_version", "Identity version 2 is disabled"
            )
        recomputed = recompute_identity(identity_definition)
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
        """Register the canonical identity version 2 bytes `canonical` as stored, proved by
        themselves (`identity.stored_identity`), with no rule read: the collision path of
        `store_v2_definition`, which quarantines bytes the registry holds other bytes against.
        Raises as `register_definition` raises, and `IdentityError` as `stored_identity`
        raises."""
        if (computed := identity.mint_spec_id(canonical)) != supplied_spec_id:
            raise SpecIdMismatch(supplied=supplied_spec_id, computed=computed)
        recomputed = stored_identity(supplied_spec_id, canonical)
        return self._register(recomputed, schema_version=schema_version, trace_id=trace_id)

    def _register(
        self, recomputed: RecomputedIdentity, *, schema_version: int, trace_id: str | None
    ) -> RegisteredDefinition:
        """Insert or compare the verified `recomputed` in one transaction, then quarantine and
        raise a collision (`_refuse_unregistered`)."""
        # Raise safe summaries outside the except block to keep driver messages out of context.
        # Pool timeouts map to retryable unavailability.
        # Other failures map to store errors.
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
                # The read also checks the served ids already bound to each id.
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
        """Quarantine and raise `IdentityCollision` when the registry has other bytes under
        the id of `recomputed`, and raise `IdentityQuarantined` for a quarantined id."""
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
        """Quarantine both identities in a separate transaction after logging the alert marker.

        The marker is logged before insertion so alerts fire even if the insert fails.
        """
        logger.error(
            "%s id_kind=%s subject_id=%s trace_id=%s",
            IDENTITY_COLLISION_QUARANTINED_MARKER,
            id_kind,
            subject_id,
            trace_id,
        )

        # Raise safe diagnostics after the except block to keep driver messages out of context.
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
