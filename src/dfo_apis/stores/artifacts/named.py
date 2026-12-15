"""Create-only writes under names the caller chooses, beside the content-addressed store.

A v2 build writes its files under names that include the job id and the attempt number
(`dfo_apis.datasets.serving.builds.files`), so no attempt overwrites another's bytes, and its
version row records the names. `NamedObjects` is that write: `create` opens a sink for one
new object, uploads it on a clean exit with `if_generation_match=0`, and raises
`ObjectNameTaken` when the name already has an object. A block that raises uploads nothing.
`NamedReads.read` returns one object's bytes, for a read that renders from a recorded file, and
raises `ObjectMissing` when the bucket has no object under the name (`GcsNamedObjects.read`).
`GcsNamedObjects.open_reader` opens a seekable reader that downloads byte ranges, so a reader
of a Parquet file fetches the footer and the row groups it needs.
`GcsNamedObjects` writes through the artefact store's GCS client to one bucket
(`LiveArtifactStore.named_objects`).

`NamedCopies` copies an object named that way from one bucket to another under the same name,
create-only, and stamps the copy with the SHA-256 its version row records, so a repeat finds
the copy and compares it without reading its bytes (`GcsNamedCopies`,
`LiveArtifactStore.named_copies`).

`NamedDeletes` lists the objects under a name prefix and deletes one object, for a takedown
(`dfo_apis.datasets.serving.builds.takedown`). The identity that deletes needs
`storage.objects.delete` on the bucket. Nothing here reads or writes the artefact inventory.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from typing import BinaryIO, Protocol, cast

from google.api_core.exceptions import NotFound, PreconditionFailed
from google.cloud import storage
from google.cloud.storage import fileio

# The chunk size of a resumable upload, a multiple of GCS's required 256 KiB.
_CHUNK_BYTES = 16 * 1024 * 1024
# The least a ranged read downloads at once.
_READ_CHUNK_BYTES = 1024 * 1024


class ObjectSink(Protocol):
    def write(self, data: bytes, /) -> int: ...


class ObjectNameTaken(RuntimeError):
    """The name already has an object, so the create-only write stored nothing."""

    def __init__(self, *, bucket: str, object_name: str) -> None:
        super().__init__(f"gs://{bucket}/{object_name} already exists")
        self.bucket = bucket
        self.object_name = object_name


class ObjectMissing(LookupError):
    """The bucket has no object under the name."""

    def __init__(self, *, bucket: str, object_name: str) -> None:
        super().__init__(f"gs://{bucket}/{object_name} does not exist")
        self.bucket = bucket
        self.object_name = object_name


class NamedReads(Protocol):
    @property
    def bucket(self) -> str: ...

    def exists(self, object_name: str) -> bool:
        """Whether the bucket has an object under `object_name`."""
        ...

    def read(self, object_name: str) -> bytes:
        """The bytes of the object `object_name`.

        Raises:
            ObjectMissing: The bucket has no object under the name.
        """
        ...

    def open_reader(self, object_name: str) -> AbstractContextManager[BinaryIO]:
        """A seekable reader of the object `object_name`, which downloads the byte ranges its
        reads ask for.

        Raises:
            ObjectMissing: The bucket has no object under the name.
        """
        ...


class NamedObjects(Protocol):
    @property
    def bucket(self) -> str: ...

    def create(self, object_name: str, *, content_type: str) -> AbstractContextManager[ObjectSink]:
        """A sink for the new object `object_name`, stored when the block exits cleanly.
        Raises `ObjectNameTaken` on that exit when the name has an object."""
        ...


class NamedDeletes(Protocol):
    @property
    def bucket(self) -> str: ...

    def names(self, prefix: str) -> list[str]:
        """The names of the objects whose name starts with `prefix`, sorted."""
        ...

    def delete(self, object_name: str) -> bool:
        """Delete the object `object_name`. Return whether the bucket had it."""
        ...


class GcsNamedObjects:
    """`NamedObjects`, `NamedReads` and `NamedDeletes` on one GCS bucket. Each object streams through a resumable upload, so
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

    def exists(self, object_name: str) -> bool:
        """Whether the bucket has an object under `object_name`, by one metadata read."""
        return self._client.bucket(self._bucket).get_blob(object_name) is not None

    def read(self, object_name: str) -> bytes:
        """The bytes of the object `object_name`.

        Raises:
            ObjectMissing: The bucket has no object under the name.
        """
        try:
            return self._client.bucket(self._bucket).blob(object_name).download_as_bytes()
        except NotFound as exc:
            raise ObjectMissing(bucket=self._bucket, object_name=object_name) from exc

    @contextmanager
    def open_reader(self, object_name: str) -> Generator[BinaryIO]:
        """A seekable reader of the object `object_name` for the block, which downloads only
        the byte ranges its reads ask for, in chunks of `_READ_CHUNK_BYTES`, from the
        generation it found.

        Raises:
            ObjectMissing: The bucket has no object under the name, or it went in the block.
        """
        try:
            blob = self._client.bucket(self._bucket).get_blob(object_name)
            if blob is None:
                raise ObjectMissing(bucket=self._bucket, object_name=object_name)
            with blob.open("rb", chunk_size=_READ_CHUNK_BYTES) as reader:
                yield cast("BinaryIO", reader)
        except NotFound as exc:
            raise ObjectMissing(bucket=self._bucket, object_name=object_name) from exc

    def names(self, prefix: str) -> list[str]:
        return sorted(
            blob.name for blob in self._client.list_blobs(self._bucket, prefix=prefix) if blob.name
        )

    def delete(self, object_name: str) -> bool:
        try:
            self._client.bucket(self._bucket).blob(object_name).delete()
        except NotFound:
            return False
        return True


# The custom metadata key of a copy's SHA-256, as lowercase hex.
SHA256_METADATA_KEY = "sha256"


class SourceObjectMissing(LookupError):
    """The source bucket has no object under the name, and the target has no copy of it."""

    def __init__(self, *, bucket: str, object_name: str) -> None:
        super().__init__(f"gs://{bucket}/{object_name} does not exist")
        self.bucket = bucket
        self.object_name = object_name


class CopyDiffers(RuntimeError):
    """An object under the name has other bytes than the copy expects: the target's copy, or
    the source, has another size or SHA-256."""

    def __init__(self, *, bucket: str, object_name: str) -> None:
        super().__init__(f"gs://{bucket}/{object_name} differs from its recorded size or SHA-256")
        self.bucket = bucket
        self.object_name = object_name


class NamedCopies(Protocol):
    def copy(self, object_name: str, *, size: int, sha256: str) -> bool:
        """Copy `object_name` from the source bucket to the target bucket under the same name,
        create-only, unless the target has it already. Return whether this call created the
        copy. A copy found in the target counts only when its size and SHA-256 are `size` and
        `sha256`.

        Raises:
            SourceObjectMissing: Neither bucket has the object.
            CopyDiffers: The target's object, or the source, has another size or SHA-256.
        """
        ...


class GcsNamedCopies:
    """`NamedCopies` between two GCS buckets. A copy is a server-side rewrite with
    `if_generation_match=0` that keeps the source's content type and metadata and adds the
    SHA-256 under `SHA256_METADATA_KEY`. A copy found in the target is judged by its size and
    that key, one metadata read, so a repeat moves no bytes."""

    def __init__(self, *, client: storage.Client, source: str, target: str) -> None:
        self._client = client
        self._source = source
        self._target = target

    def copy(self, object_name: str, *, size: int, sha256: str) -> bool:
        target_bucket = self._client.bucket(self._target)
        if self._found(target_bucket.get_blob(object_name), size=size, sha256=sha256):
            return False
        source = self._client.bucket(self._source).get_blob(object_name)
        if source is None:
            raise SourceObjectMissing(bucket=self._source, object_name=object_name)
        if source.size != size:
            raise CopyDiffers(bucket=self._source, object_name=object_name)
        target = target_bucket.blob(object_name)
        target.content_type = source.content_type
        target.metadata = {**(source.metadata or {}), SHA256_METADATA_KEY: sha256}
        try:
            token, _, _ = target.rewrite(source, if_generation_match=0)
            while token is not None:
                token, _, _ = target.rewrite(source, token=token, if_generation_match=0)
        except PreconditionFailed:
            # A concurrent keep created it first.
            if self._found(target_bucket.get_blob(object_name), size=size, sha256=sha256):
                return False
            raise
        except NotFound as exc:
            # The lifecycle rule deleted the source between the read and the rewrite.
            raise SourceObjectMissing(bucket=self._source, object_name=object_name) from exc
        return True

    def _found(self, blob: storage.Blob | None, *, size: int, sha256: str) -> bool:
        if blob is None:
            return False
        if blob.size != size or (blob.metadata or {}).get(SHA256_METADATA_KEY) != sha256:
            raise CopyDiffers(bucket=self._target, object_name=blob.name or "")
        return True


__all__ = [
    "SHA256_METADATA_KEY",
    "CopyDiffers",
    "GcsNamedCopies",
    "GcsNamedObjects",
    "NamedCopies",
    "NamedDeletes",
    "NamedObjects",
    "NamedReads",
    "ObjectMissing",
    "ObjectNameTaken",
    "ObjectSink",
    "SourceObjectMissing",
]
