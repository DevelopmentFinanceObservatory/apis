"""Read-only registry interface. Synchronous, so async callers use a worker thread.

A quarantined id, or one `datasets.spec_alias` binds to a quarantined served id, raises
`IdentityQuarantined` even when a row exists.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

from dfo_apis.stores.database.connection import store_is_unavailable
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.specs.errors import (
    IdentityQuarantined,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
    StoredBytesMismatch,
)
from dfo_apis.stores.specs.identity import stored_identity
from dfo_apis.stores.specs.runtime import registry_projection
from dfo_data_tools.platform.wire.store_errors import safe_diagnostics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StoredDefinition:
    spec_id: str
    schema_version: int
    identity: Mapping[str, object]
    identity_bytes: bytes
    identity_digest: str
    identity_version: str = "spec1"


class SpecReader(Protocol):
    def read_definition(
        self, spec_id: str, *, schema_version: int | None = None
    ) -> StoredDefinition | None:
        """The requested or highest version, or None. Raises `IdentityQuarantined`."""
        ...

    def read_definitions(self, spec_ids: Sequence[str]) -> dict[str, StoredDefinition]:
        """Missing ids are omitted. Raises `IdentityQuarantined`."""
        ...

    def read_served_spec_ids(self, spec_id: str) -> tuple[str, ...] | None:
        """Newest binding first, None for an unregistered id. Raises `IdentityQuarantined`."""
        ...


def read_stored_definitions(
    tx: Transaction, spec_ids: Sequence[str], *, schema_version: int | None = None
) -> tuple[set[str], dict[str, StoredDefinition]]:
    """The refusing ids and the stored definitions, inside `tx`. Raises `StoredBytesMismatch`."""
    placeholders = ", ".join(["%s"] * len(spec_ids))
    quarantined_ids = _quarantined(tx, spec_ids)
    registry_rows = tx.fetch_all(
        "SELECT spec_id, identity_bytes, identity_digest, identity_version "
        f"FROM datasets.spec_registry WHERE spec_id IN ({placeholders})",
        tuple(spec_ids),
    )
    if schema_version is None:
        definition_rows = tx.fetch_all(
            "SELECT spec_id, schema_version, definition "
            f"FROM datasets.spec_definition WHERE spec_id IN ({placeholders})",
            tuple(spec_ids),
        )
    else:
        definition_rows = tx.fetch_all(
            "SELECT spec_id, schema_version, definition FROM datasets.spec_definition "
            f"WHERE spec_id IN ({placeholders}) AND schema_version = %s",
            (*spec_ids, schema_version),
        )

    registry_by_id = {cast(str, row["spec_id"]): row for row in registry_rows}
    latest_definition_by_id: dict[str, Mapping[str, object]] = {}
    for row in definition_rows:
        spec_id = cast(str, row["spec_id"])
        current = latest_definition_by_id.get(spec_id)
        if current is None or cast(int, row["schema_version"]) > cast(
            int, current["schema_version"]
        ):
            latest_definition_by_id[spec_id] = row

    result: dict[str, StoredDefinition] = {}
    for spec_id, definition_row in latest_definition_by_id.items():
        registry_row = registry_by_id.get(spec_id)
        if registry_row is None:
            continue
        version = cast(str, registry_row["identity_version"])
        identity_bytes = cast(bytes, registry_row["identity_bytes"])
        identity_digest = cast(str, registry_row["identity_digest"])
        if version == "2":
            identity = json.loads(stored_identity(spec_id, identity_bytes).identity_bytes)
        else:
            definition = cast(Mapping[str, object], definition_row["definition"])
            identity = definition["identity"]
            if isinstance(identity, (bytes, str)):
                identity = json.loads(identity)
        result[spec_id] = StoredDefinition(
            spec_id=spec_id,
            schema_version=cast(int, definition_row["schema_version"]),
            identity=registry_projection(cast(dict, identity), version),
            identity_bytes=identity_bytes,
            identity_digest=identity_digest,
            identity_version=version,
        )
    return quarantined_ids, result


def held_v2_bytes(tx: Transaction, spec_id: str) -> bytes | None:
    """The proved version 2 bytes under `spec_id`, or None."""
    row = tx.fetch_one(
        "SELECT identity_bytes FROM datasets.spec_registry "
        "WHERE spec_id = %s AND identity_version = '2'",
        (spec_id,),
    )
    if row is None:
        return None
    return stored_identity(spec_id, cast(bytes, row["identity_bytes"])).identity_bytes


def refused_ids(tx: Transaction, spec_ids: Sequence[str]) -> set[str]:
    if not spec_ids or not _quarantined(tx, spec_ids):
        return set()
    return {spec_id for spec_id in spec_ids if _quarantined(tx, [spec_id])}


def _quarantined(tx: Transaction, spec_ids: Sequence[str]) -> set[str]:
    """The one quarantine rule for every door: the ids and the served ids bound to them."""
    placeholders = ", ".join(["%s"] * len(spec_ids))
    rows = tx.fetch_all(
        "SELECT subject_id FROM datasets.identity_quarantine "
        f"WHERE id_kind = %s AND (subject_id IN ({placeholders}) OR subject_id IN ("
        f"SELECT served_spec_id FROM datasets.spec_alias WHERE posted_spec_id IN ({placeholders})))",
        ("spec", *spec_ids, *spec_ids),
    )
    return {cast(str, row["subject_id"]) for row in rows}


class LiveSpecReader:
    def __init__(self, *, store: DatasetStore) -> None:
        self._store = store

    def read_definition(
        self, spec_id: str, *, schema_version: int | None = None
    ) -> StoredDefinition | None:
        return self._read_many([spec_id], schema_version=schema_version).get(spec_id)

    def read_definitions(self, spec_ids: Sequence[str]) -> dict[str, StoredDefinition]:
        if not spec_ids:
            return {}
        return self._read_many(list(dict.fromkeys(spec_ids)), schema_version=None)

    def read_served_spec_ids(self, spec_id: str) -> tuple[str, ...] | None:
        failure: str | None = None
        transient = False
        unavailable = False
        registered = False
        served_ids: tuple[str, ...] = ()
        quarantined_ids: set[str] = set()
        try:
            with self._store.transaction() as tx:
                registered = (
                    tx.fetch_one(
                        "SELECT 1 FROM datasets.spec_definition "
                        "JOIN datasets.spec_registry USING (spec_id) "
                        "WHERE spec_id = %s LIMIT 1",
                        (spec_id,),
                    )
                    is not None
                )
                served_ids = tuple(
                    cast(str, row["served_spec_id"])
                    for row in tx.fetch_all(
                        "SELECT served_spec_id FROM datasets.spec_alias "
                        "WHERE posted_spec_id = %s ORDER BY bound_at DESC, served_spec_id",
                        (spec_id,),
                    )
                )
                quarantined_ids = _quarantined(tx, [spec_id])
        except PoolTimeoutError as exc:
            failure = f"reading served ids of spec_id {spec_id!r} failed: {safe_diagnostics(exc)}"
            unavailable = True
        except Exception as exc:
            failure = f"reading served ids of spec_id {spec_id!r} failed: {safe_diagnostics(exc)}"
            transient = store_is_unavailable(exc)

        if failure is not None:
            if unavailable:
                raise SpecRegistryUnavailable(failure)
            raise SpecRegistryStoreError(failure, transient=transient)

        if quarantined_ids:
            raise IdentityQuarantined(subject_id=sorted(quarantined_ids)[0], id_kind="spec")
        return served_ids if registered else None

    def _read_many(
        self, spec_ids: list[str], *, schema_version: int | None
    ) -> dict[str, StoredDefinition]:
        failure: str | None = None
        transient = False
        unavailable = False
        quarantined_ids: set[str] = set()
        result: dict[str, StoredDefinition] = {}
        try:
            with self._store.transaction() as tx:
                quarantined_ids, result = read_stored_definitions(
                    tx, spec_ids, schema_version=schema_version
                )
        except StoredBytesMismatch:
            raise
        except PoolTimeoutError as exc:
            failure = f"reading spec_id(s) {spec_ids!r} failed: {safe_diagnostics(exc)}"
            unavailable = True
        except Exception as exc:
            failure = f"reading spec_id(s) {spec_ids!r} failed: {safe_diagnostics(exc)}"
            transient = store_is_unavailable(exc)

        if failure is not None:
            if unavailable:
                raise SpecRegistryUnavailable(failure)
            raise SpecRegistryStoreError(failure, transient=transient)

        if quarantined_ids:
            raise IdentityQuarantined(subject_id=sorted(quarantined_ids)[0], id_kind="spec")
        return result
