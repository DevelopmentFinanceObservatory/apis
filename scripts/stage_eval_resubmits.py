"""Seed exact corpus resubmit identities into one disposable evaluation database."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.search.models.request import ResubmitIdentityEntry
from dfo_apis.stores.specs.issued import admitting
from search.eval.v2_requests import unchanged_base


def require_disposable(*, host: str, database: str, instance: str | None) -> None:
    """Never seed any store except the two local CI evaluation databases."""
    if (
        instance
        or host not in {"127.0.0.1", "localhost"}
        or database not in {"datasets_head", "datasets_base"}
    ):
        raise RuntimeError("resubmit fixtures require a disposable local CI database")


def seed(requests: Mapping[str, dict[str, Any]], *, registry: Any, reader: Any) -> int:
    """Register and read back each unchanged resubmit; refuse unsupported edits."""
    seeded = 0
    for case_id, request in requests.items():
        if request["input"]["kind"] != "dataset_resubmit":
            continue
        dataset_id = unchanged_base(request)
        if dataset_id is None:
            raise RuntimeError(f"{case_id}: resubmit needs an unsupported edit")
        with admitting("spec1"):
            entry = ResubmitIdentityEntry.model_validate(request["input"]["entries"][0])
        identity = entry.identity.model_dump(mode="json", exclude_none=True)
        registry.register_definition(
            identity_definition=identity, schema_version=1, supplied_spec_id=dataset_id
        )
        stored = reader.read_definition(dataset_id)
        if stored is None or stored.spec_id != dataset_id or stored.identity_version != "spec1":
            raise RuntimeError(f"{case_id}: fixture verification failed")
        seeded += 1
    return seeded


def main() -> None:
    from dfo_apis.stores.database.connection import ConnectionSettings
    from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
    from dfo_apis.stores.database.store import LiveDatasetStore
    from dfo_apis.stores.specs.reader import LiveSpecReader
    from dfo_apis.stores.specs.registry import LiveSpecRegistry
    from dfo_data_tools.indexes.binding.release import bound_served_release
    from dfo_data_tools.release.serving.service import get_release_service
    from search.eval.bank_cli import case_requests

    settings = ConnectionSettings.from_env(
        user_var="DATASET_STORE_RUNTIME_DB_USER",
        optional_password_var="DATASET_STORE_RUNTIME_DB_PASSWORD",
        enable_iam_auth=True,
    )
    require_disposable(
        host=settings.host, database=settings.database, instance=settings.instance_connection_name
    )
    store = LiveDatasetStore(connections=shared_pool())
    try:
        with bound_served_release(get_release_service()):
            count = seed(
                case_requests(()),
                registry=LiveSpecRegistry(store=store),
                reader=LiveSpecReader(store=store),
            )
        print(f"registered and verified {count} resubmit fixtures")
    finally:
        close_shared_pool()


if __name__ == "__main__":
    main()
