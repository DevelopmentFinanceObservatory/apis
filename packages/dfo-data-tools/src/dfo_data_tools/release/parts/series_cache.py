"""The stored result of the builder's series statement, reused while nothing it reads has changed.

The series statement scans every `Observation` row and takes most of a build's time. Its table
is stored under `series-cache/` in the release root, named by a hash of what decides its rows
(`SeriesCache.uri`), so a build for a new image on an unchanged import reads it from there. The
release parts cannot stand in for it: they leave out `mask_years` and `outside_mask`, which
`dfo_data_tools.release.parts.platform` needs for its refusals.

The object is an Arrow IPC stream followed by a SHA-256 of the object's key and the stream. The
stream format allows each batch its own dictionaries. The digest is needed because a stream cut
between two batches still reads as a shorter table.

The stored table only saves time. A read or write of it that fails is logged, and the build goes
on with Spanner's rows.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from typing import Final

import pyarrow as pa

from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.publication.uri import (
    delete_uri_if_unchanged,
    join_uri,
    list_uri_object_generations,
    read_uri_bytes,
    write_uri_bytes,
)

SERIES_CACHE_DIR: Final[str] = "series-cache"
"""Under the release root. `dfo_data_tools.release.jobs.publish.prune_releases` does not list it."""

_DIGEST_BYTES: Final[int] = hashlib.sha256().digest_size


@dataclass(frozen=True)
class SeriesCache:
    """The stored series tables under `root_uri` for one import and DC serving revision of the
    Spanner database at the resource path `database`."""

    root_uri: str
    database: str
    import_execution_id: str
    dc_serving_revision: str

    def uri(self, *, sql: str, schema: pa.Schema) -> str:
        """Where the rows of `sql` in `schema` are stored. A change to any field of this class,
        to the statement or to the schema gives another object."""
        return join_uri(self.root_uri, SERIES_CACHE_DIR, self._name(sql, schema))

    def _name(self, sql: str, schema: pa.Schema) -> str:
        fields = [
            self.database,
            self.import_execution_id,
            self.dc_serving_revision,
            sql,
            schema.to_string(),
        ]
        return f"{hashlib.sha256(json.dumps(fields).encode()).hexdigest()}.arrows"

    def load(self, *, sql: str, schema: pa.Schema) -> pa.Table | None:
        """The stored rows of `sql`, or `None` when they are missing, cannot be read or do not
        match their digest. Logs `graph_release_series_cache` with `outcome` `hit` or `miss`, and
        a miss's `reason`."""
        uri = self.uri(sql=sql, schema=schema)
        try:
            table = _decode(uri, read_uri_bytes(uri))
        except FileNotFoundError:
            emit("graph_release_series_cache", outcome="miss", reason="missing", uri=uri)
            return None
        except Exception as exc:  # whatever went wrong, Spanner has the rows
            emit(
                "graph_release_series_cache",
                severity="WARNING",
                outcome="miss",
                reason="unreadable",
                detail=repr(exc),
                uri=uri,
            )
            return None
        emit("graph_release_series_cache", outcome="hit", rows=table.num_rows, uri=uri)
        return table

    def store(self, table: pa.Table, *, sql: str) -> None:
        """Stores `table`, the rows of `sql`, then deletes every other stored table. Run it with
        the build lease acquired. Logs `graph_release_series_cache` with `outcome` `stored` or
        `store_failed`."""
        uri = self.uri(sql=sql, schema=table.schema)
        try:
            data = _encode(uri, table)
            write_uri_bytes(uri, data)
            deleted = self._delete_others(self._name(sql, table.schema))
        except Exception as exc:  # the build already has the rows
            emit(
                "graph_release_series_cache",
                severity="WARNING",
                outcome="store_failed",
                detail=repr(exc),
                uri=uri,
            )
            return
        emit(
            "graph_release_series_cache",
            outcome="stored",
            rows=table.num_rows,
            bytes=len(data),
            deleted=deleted,
            uri=uri,
        )

    def _delete_others(self, kept: str) -> list[str]:
        directory = join_uri(self.root_uri, SERIES_CACHE_DIR)
        return [
            name
            for name, (_, generation) in sorted(list_uri_object_generations(directory).items())
            if name != kept
            and delete_uri_if_unchanged(join_uri(directory, name), expected_generation=generation)
        ]


def _digest(uri: str, stream: memoryview) -> bytes:
    """Covers the object's name, so a table copied to another key's object does not match."""
    digest = hashlib.sha256(uri.rpartition("/")[2].encode())
    digest.update(stream)
    return digest.digest()


def _encode(uri: str, table: pa.Table) -> bytes:
    sink = io.BytesIO()
    options = pa.ipc.IpcWriteOptions(compression="zstd")
    with pa.ipc.new_stream(sink, table.schema, options=options) as writer:
        writer.write_table(table)
    with sink.getbuffer() as stream:
        digest = _digest(uri, stream)
    sink.write(digest)
    return sink.getvalue()


def _decode(uri: str, data: bytes) -> pa.Table:
    """Raises `ValueError` when `data` does not end in its digest."""
    view = memoryview(data)
    stream = view[:-_DIGEST_BYTES]
    if view[-_DIGEST_BYTES:] != _digest(uri, stream):
        raise ValueError("the stored series table does not match its digest")
    with pa.ipc.open_stream(pa.py_buffer(stream)) as reader:
        return reader.read_all()


__all__ = ["SERIES_CACHE_DIR", "SeriesCache"]
