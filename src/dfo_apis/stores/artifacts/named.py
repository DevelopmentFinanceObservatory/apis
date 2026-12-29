"""Create-only writes under names the caller chooses, beside the content-addressed store.

A v2 build writes its files under names that include the job id and the attempt number
(`dfo_apis.datasets.serving.builds.files`), so no attempt overwrites another's bytes, and its
version row records the names. `NamedObjects` is that write: `create` opens a sink for one
new object, uploads it on a clean exit with `if_generation_match=0`, and raises
`ObjectNameTaken` when the name already has an object. A block that raises stores nothing.
GCS checks the precondition when the upload finalises, so a tombstone written while an upload
runs makes it fail too.

An object of up to `_ONE_REQUEST_BYTES` is held in memory and sent in one request on the exit; a
larger one streams through a resumable upload in chunks of `_CHUNK_BYTES`, the last sent on the
exit. An open sink holds less than one chunk between writes, and its exit a second copy of that
as the request body. The client sends a one-request upload again when its response is lost, and
the repeat meets the object the first send stored: a refusal whose stored object has the size and
CRC32C sent, and is no tombstone, is that object, and the create succeeds. Where that object cannot
be read, the name is taken (`ObjectNameTaken`), with the read's error as the cause.

Every create and copy names a `WriteGrant`, which only `write_grants.register` issues, and the
store refuses a name or a bucket tier the grant does not list (`write_grants.WriteNotGranted`),
before any byte moves. A name the writer did not register cannot be written, so takedown, which
takes the same lock as the registration, knows every name a withdrawn version can have.
`NamedReads.read` returns one object's bytes, for a read that renders from a recorded file, and
raises `ObjectMissing` when the bucket has no object under the name (`GcsNamedObjects.read`).
`GcsNamedObjects.open_reader` opens a seekable reader that downloads byte ranges, so a reader
of a Parquet file fetches the footer and the row groups it needs. Every read treats a tombstone
as no object: `exists` answers `False`, and `read` and `open_reader` raise `ObjectMissing`. Each
reads the object's metadata first and downloads only the generation it found, so a tombstone
written between the two reads makes the download miss too. A caller that knows an object's
recorded `size` passes it to `open_reader`, which downloads an object of up to
`_READ_CHUNK_BYTES` whole in one request, with no metadata read. The bytes are served only when
their length is `size`. A tombstone has none, so it is read again with its metadata and refused.
`GcsNamedObjects` writes through the artefact store's GCS client to one bucket
(`LiveArtifactStore.named_objects`).

`NamedCopies` copies an object named that way from one bucket to another under the same name,
create-only, and stamps the copy with the SHA-256 its version row records, so a repeat finds
the copy and compares it without reading its bytes (`GcsNamedCopies`,
`LiveArtifactStore.named_copies`).

`NamedDeletes` lists the objects under a name prefix, deletes one object, and writes and reads
tombstones, for a takedown (`dfo_apis.datasets.serving.builds.takedown`). A tombstone is a
zero-byte object whose metadata has `TOMBSTONE_METADATA_KEY`: it takes a name, so every later
create-only write of the name fails with `ObjectNameTaken`. Overwriting an object with one,
like a delete, needs `storage.objects.delete` on the bucket. Nothing here reads or writes the
artefact inventory.
"""

from __future__ import annotations

import base64
import io
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from typing import BinaryIO, Protocol, cast

import google_crc32c
from google.api_core.exceptions import NotFound, PreconditionFailed
from google.cloud import storage
from google.cloud.storage import fileio
from google.cloud.storage.exceptions import InvalidResponse

from dfo_apis.stores.database.write_grants import WriteGrant, WriteNotGranted

# The chunk size of a resumable upload, a multiple of GCS's required 256 KiB.
_CHUNK_BYTES = 16 * 1024 * 1024
# The largest object the storage client sends in one request.
_ONE_REQUEST_BYTES = 8 * 1024 * 1024
# The least a ranged read downloads at once, and the largest recorded size read in one request.
_READ_CHUNK_BYTES = 1024 * 1024
# The custom metadata key that marks a tombstone, a withdrawn version's placeholder object.
TOMBSTONE_METADATA_KEY = "dfo-withdrawn"


class ObjectSink(Protocol):
    def write(self, data: bytes, /) -> int: ...


class ObjectNameTaken(RuntimeError):
    """The create-only write was refused, since the name already has an object. That object is
    another write's or a tombstone, or, where it could not be read back, one an earlier send of
    this same write stored. A caller that meets it re-reads the version's withdrawal, since a
    tombstone may have taken the name."""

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
        """Whether the bucket has an object under `object_name` that is not a tombstone."""
        ...

    def read(self, object_name: str) -> bytes:
        """The bytes of the object `object_name`.

        Raises:
            ObjectMissing: The bucket has no object under the name, or a tombstone.
        """
        ...

    def open_reader(
        self, object_name: str, *, size: int | None = None
    ) -> AbstractContextManager[BinaryIO]:
        """A seekable reader of the object `object_name`, which downloads the byte ranges its
        reads ask for. `size` is the size recorded for the object, by which a small one is
        downloaded whole at once.

        Raises:
            ObjectMissing: The bucket has no object under the name, or a tombstone.
        """
        ...


class NamedObjects(Protocol):
    @property
    def bucket(self) -> str: ...

    def create(
        self, object_name: str, *, grant: WriteGrant, content_type: str
    ) -> AbstractContextManager[ObjectSink]:
        """A sink for the new object `object_name`, stored when the block exits cleanly.

        Raises:
            WriteNotGranted: `grant` does not list the name in this bucket's tier, before
                anything is opened.
            ObjectNameTaken: On that exit, the name has an object.
        """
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

    def tombstone(self, object_name: str) -> bool:
        """Put a tombstone under `object_name`, create-only where the name is free and over
        the object where it is not. Return whether this call wrote it: `False` when the name
        has a tombstone already."""
        ...

    def is_tombstone(self, object_name: str) -> bool:
        """Whether the object under `object_name` is a tombstone."""
        ...


class _Upload:
    """The sink of one create-only upload of `blob`: it holds the first `_ONE_REQUEST_BYTES`
    written, and opens a resumable upload once a write passes them."""

    def __init__(self, blob: storage.Blob, *, content_type: str) -> None:
        self._blob = blob
        self._content_type = content_type
        self._held = io.BytesIO()
        self._writer: fileio.BlobWriter | None = None

    def write(self, data: bytes, /) -> int:
        if self._writer is None:
            if self._held.tell() + len(data) <= _ONE_REQUEST_BYTES:
                return self._held.write(data)
            self._writer = cast(
                "fileio.BlobWriter",
                self._blob.open(
                    "wb",
                    chunk_size=_CHUNK_BYTES,
                    ignore_flush=True,
                    content_type=self._content_type,
                    if_generation_match=0,
                ),
            )
            self._writer.write(self._held.getvalue())
            self._held = io.BytesIO()
        self._writer.write(data)
        return len(data)

    def finish(self) -> None:
        """Send what is not sent yet, which stores the object."""
        if self._writer is not None:
            self._writer.close()
            return
        self._blob.upload_from_string(
            self._held.getvalue(), content_type=self._content_type, if_generation_match=0
        )

    def terminate(self) -> None:
        """Drop the upload, which stores nothing under the name."""
        if self._writer is not None:
            self._writer.terminate()

    def stored_as(self, found: storage.Blob | None) -> bool:
        """Whether `found`, the object under the name after a refusal, is what an earlier send of
        this one-request upload stored. A streamed upload's is not checked."""
        if self._writer is not None or found is None or _is_tombstone(found):
            return False
        data = self._held.getvalue()
        crc32c = base64.b64encode(google_crc32c.Checksum(data).digest()).decode("ascii")
        return found.size == len(data) and found.crc32c == crc32c


class GcsNamedObjects:
    """`NamedObjects`, `NamedReads` and `NamedDeletes` on one GCS bucket, the bucket of `tier`.
    With no `tier` the bucket does not take a create."""

    def __init__(self, *, client: storage.Client, bucket: str, tier: str | None = None) -> None:
        self._client = client
        self._bucket = bucket
        self._tier = tier

    @property
    def bucket(self) -> str:
        return self._bucket

    @property
    def tier(self) -> str | None:
        """The tier whose grants this bucket takes, `None` for a bucket that does not take a create."""
        return self._tier

    @contextmanager
    def create(
        self, object_name: str, *, grant: WriteGrant, content_type: str
    ) -> Generator[ObjectSink]:
        if self._tier is None:
            raise WriteNotGranted(
                version_id=grant.version_id, tier=self._bucket, object_name=object_name
            )
        grant.require(object_name, tier=self._tier)
        bucket = self._client.bucket(self._bucket)
        upload = _Upload(bucket.blob(object_name), content_type=content_type)
        try:
            yield upload
        except BaseException as exc:
            upload.terminate()
            if _precondition_failed(exc):
                raise ObjectNameTaken(bucket=self._bucket, object_name=object_name) from exc
            raise
        try:
            upload.finish()
        except (PreconditionFailed, InvalidResponse) as exc:
            if not _precondition_failed(exc):
                raise
            try:
                found = bucket.get_blob(object_name)
            except Exception as unread:
                raise ObjectNameTaken(bucket=self._bucket, object_name=object_name) from unread
            if upload.stored_as(found):
                return
            raise ObjectNameTaken(bucket=self._bucket, object_name=object_name) from exc

    def exists(self, object_name: str) -> bool:
        """Whether the bucket has an object under `object_name` that is not a tombstone, by one
        metadata read."""
        found = self._client.bucket(self._bucket).get_blob(object_name)
        return found is not None and not _is_tombstone(found)

    def read(self, object_name: str) -> bytes:
        """The bytes of the object `object_name`: one metadata read, then a download of the
        generation it found.

        Raises:
            ObjectMissing: The bucket has no object under the name, a tombstone, or the
                generation found went before the download.
        """
        bucket = self._client.bucket(self._bucket)
        try:
            found = bucket.get_blob(object_name)
            if found is None or _is_tombstone(found):
                raise ObjectMissing(bucket=self._bucket, object_name=object_name)
            return bucket.blob(object_name, generation=found.generation).download_as_bytes()
        except NotFound as exc:
            raise ObjectMissing(bucket=self._bucket, object_name=object_name) from exc

    @contextmanager
    def open_reader(self, object_name: str, *, size: int | None = None) -> Generator[BinaryIO]:
        """A seekable reader of the object `object_name` for the block, which downloads only
        the byte ranges its reads ask for, in chunks of `_READ_CHUNK_BYTES`, from the
        generation it found. With a recorded `size` of at most `_READ_CHUNK_BYTES` it first
        downloads the live object whole, and reads from memory when the length is `size`.

        Raises:
            ObjectMissing: The bucket has no object under the name, a tombstone, or the object
                went in the block.
        """
        bucket = self._client.bucket(self._bucket)
        try:
            # A recorded size of zero would match a tombstone.
            if size is not None and 0 < size <= _READ_CHUNK_BYTES:
                data = bucket.blob(object_name).download_as_bytes()
                if len(data) == size:
                    yield io.BytesIO(data)
                    return
            blob = bucket.get_blob(object_name)
            if blob is None or _is_tombstone(blob):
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

    def tombstone(self, object_name: str) -> bool:
        bucket = self._client.bucket(self._bucket)
        while True:
            found = bucket.get_blob(object_name)
            if _is_tombstone(found):
                return False
            blob = bucket.blob(object_name)
            blob.metadata = {TOMBSTONE_METADATA_KEY: "1"}
            try:
                blob.upload_from_string(
                    b"",
                    content_type="application/octet-stream",
                    if_generation_match=0 if found is None else found.generation,
                )
            except PreconditionFailed:
                # Another write took or replaced the name since the read: read it again.
                continue
            return True

    def is_tombstone(self, object_name: str) -> bool:
        return _is_tombstone(self._client.bucket(self._bucket).get_blob(object_name))


def _is_tombstone(blob: storage.Blob | None) -> bool:
    return blob is not None and TOMBSTONE_METADATA_KEY in (blob.metadata or {})


def _precondition_failed(exc: BaseException) -> bool:
    """Whether `exc` is GCS refusing a create-only write: `PreconditionFailed` from a single
    request or a rewrite, or a resumable upload's `InvalidResponse` with status 412."""
    if isinstance(exc, PreconditionFailed):
        return True
    if isinstance(exc, InvalidResponse):
        response = exc.response
        return getattr(response, "status_code", None) == 412
    return False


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
    def copy(self, object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        """Copy `object_name` from the source bucket to the target bucket under the same name,
        create-only, unless the target has it already. Return whether this call created the
        copy. A copy found in the target counts only when its size and SHA-256 are `size` and
        `sha256`.

        Raises:
            WriteNotGranted: `grant` does not list the name in the target's tier, before
                anything is read.
            ObjectNameTaken: The target has a tombstone under the name.
            SourceObjectMissing: Neither bucket has the object.
            CopyDiffers: The target's object, or the source, has another size or SHA-256.
        """
        ...


class GcsNamedCopies:
    """`NamedCopies` between two GCS buckets. A copy is a server-side rewrite with
    `if_generation_match=0` that keeps the source's content type and metadata and adds the
    SHA-256 under `SHA256_METADATA_KEY`. A copy found in the target is judged by its size and
    that key, one metadata read, so a repeat moves no bytes. GCS checks the precondition on the
    rewrite call that completes the copy, so a tombstone written during a multi-call rewrite
    makes it fail. `target_tier` is the tier the target bucket serves, which the grant names."""

    def __init__(
        self, *, client: storage.Client, source: str, target: str, target_tier: str
    ) -> None:
        self._client = client
        self._source = source
        self._target = target
        self._target_tier = target_tier

    def copy(self, object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        grant.require(object_name, tier=self._target_tier)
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
        except PreconditionFailed as exc:
            # A concurrent keep created it first, or a tombstone took the name.
            if self._found(target_bucket.get_blob(object_name), size=size, sha256=sha256):
                return False
            raise ObjectNameTaken(bucket=self._target, object_name=object_name) from exc
        except NotFound as exc:
            # The lifecycle rule deleted the source between the read and the rewrite.
            raise SourceObjectMissing(bucket=self._source, object_name=object_name) from exc
        return True

    def _found(self, blob: storage.Blob | None, *, size: int, sha256: str) -> bool:
        if blob is None:
            return False
        if _is_tombstone(blob):
            raise ObjectNameTaken(bucket=self._target, object_name=blob.name or "")
        if blob.size != size or (blob.metadata or {}).get(SHA256_METADATA_KEY) != sha256:
            raise CopyDiffers(bucket=self._target, object_name=blob.name or "")
        return True


__all__ = [
    "SHA256_METADATA_KEY",
    "TOMBSTONE_METADATA_KEY",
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
