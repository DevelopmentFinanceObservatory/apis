"""Create-only writes under names the caller chooses, beside the content-addressed store.

A v2 build writes its files under names that include the job id and the attempt number
(`dfo_apis.datasets.serving.builds.files`), so no attempt overwrites another's bytes, and its
version row records the names. `NamedObjects` is that write: `create` opens a sink for one
new object, uploads it on a clean exit with `if_generation_match=0`, and raises
`ObjectNameTaken` when the name already has an object. A block that raises uploads nothing.
`GcsNamedObjects.read` returns one object's bytes, for a read that renders from a recorded file.
`GcsNamedObjects` writes through the artefact store's GCS client to one bucket
(`LiveArtifactStore.named_objects`). Nothing here reads or writes the artefact inventory.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from typing import Protocol, cast

from google.api_core.exceptions import PreconditionFailed
from google.cloud import storage
from google.cloud.storage import fileio

# The chunk size of a resumable upload, a multiple of GCS's required 256 KiB.
_CHUNK_BYTES = 16 * 1024 * 1024


class ObjectSink(Protocol):
    def write(self, data: bytes, /) -> int: ...


class ObjectNameTaken(RuntimeError):
    """The name already has an object, so the create-only write stored nothing."""

    def __init__(self, *, bucket: str, object_name: str) -> None:
        super().__init__(f"gs://{bucket}/{object_name} already exists")
        self.bucket = bucket
        self.object_name = object_name


class NamedObjects(Protocol):
    @property
    def bucket(self) -> str: ...

    def create(self, object_name: str, *, content_type: str) -> AbstractContextManager[ObjectSink]:
        """A sink for the new object `object_name`, stored when the block exits cleanly.
        Raises `ObjectNameTaken` on that exit when the name has an object."""
        ...


class GcsNamedObjects:
    """`NamedObjects` on one GCS bucket. Each object streams through a resumable upload, so
    no more than one chunk is buffered."""

    def __init__(self, *, client: storage.Client, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    @property
    def bucket(self) -> str:
        return self._bucket

    @contextmanager
    def create(self, object_name: str, *, content_type: str) -> Generator[ObjectSink]:
        blob = self._client.bucket(self._bucket).blob(object_name)
        writer = cast(
            "fileio.BlobWriter",
            blob.open(
                "wb",
                chunk_size=_CHUNK_BYTES,
                ignore_flush=True,
                content_type=content_type,
                if_generation_match=0,
            ),
        )
        try:
            yield writer
        except BaseException:
            # Terminating a resumable upload stores nothing under the name.
            writer.terminate()
            raise
        try:
            writer.close()
        except PreconditionFailed as exc:
            raise ObjectNameTaken(bucket=self._bucket, object_name=object_name) from exc

    def read(self, object_name: str) -> bytes:
        """The bytes of the object `object_name`."""
        return self._client.bucket(self._bucket).blob(object_name).download_as_bytes()


__all__ = ["GcsNamedObjects", "NamedObjects", "ObjectNameTaken", "ObjectSink"]
