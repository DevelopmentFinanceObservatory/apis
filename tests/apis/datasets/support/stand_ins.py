"""Stand-ins for a stored version with only the fields a test needs."""

from types import SimpleNamespace

from dfo_apis.stores.dataset_records.build_record import BuildRecord


def version_stand_in(*, manifest: dict | None = None, **fields: object) -> SimpleNamespace:
    """A `v2_versions.Version` with `fields`, whose `record` reads `manifest` as its own does."""
    return SimpleNamespace(manifest=manifest, record=BuildRecord(manifest or {}), **fields)
