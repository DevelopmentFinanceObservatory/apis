from types import SimpleNamespace

from dfo_apis.stores.database.build_record import BuildRecord


def version_stand_in(*, manifest: dict | None = None, **fields: object) -> SimpleNamespace:
    return SimpleNamespace(manifest=manifest, record=BuildRecord(manifest or {}), **fields)
