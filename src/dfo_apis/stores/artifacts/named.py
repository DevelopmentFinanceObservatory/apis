"""Create-only writes under caller-chosen names, beside the content-addressed store.

Every create and copy names a `WriteGrant`, so takedown, which takes the registration's lock, knows
every name a withdrawn version can have. A takedown leaves a zero-byte tombstone under a name: it
blocks later creates, and every read treats it as no object. Nothing here touches the artefact
inventory.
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

# GCS requires a multiple of 256 KiB.
_CHUNK_BYTES = 16 * 1024 * 1024
# The largest object the storage client sends in one request.
_ONE_REQUEST_BYTES = 8 * 1024 * 1024
# The least a ranged read downloads, and the largest recorded size read in one request.
_READ_CHUNK_BYTES = 1024 * 1024
TOMBSTONE_METADATA_KEY = "dfo-withdrawn"


class ObjectSink(Protocol):
    def write(self, data: bytes, /) -> int: ...


class ObjectNameTaken(RuntimeError):
    """The name already has an object: another write's, a tombstone, or an unreadable earlier send.

    A caller re-reads the version's withdrawal, since a tombstone may have taken the name.
    """

    def __init__(self, *, bucket: str, object_name: str) -> None:
        super().__init__(f"gs://{bucket}/{object_name} already exists")
        self.bucket = bucket
        self.object_name = object_name


class ObjectMissing(LookupError):
    def __init__(self, *, bucket: str, object_name: str) -> None:
        super().__init__(f"gs://{bucket}/{object_name} does not exist")
        self.bucket = bucket
        self.object_name = object_name


class NamedReads(Protocol):
    @property
    def bucket(self) -> str: ...

    def exists(self, object_name: str) -> bool:
        """False for a tombstone."""
        ...

    def read(self, object_name: str) -> bytes:
        """Raises `ObjectMissing` for no object or a tombstone."""
        ...

    def open_reader(
        self, object_name: str, *, size: int | None = None
    ) -> AbstractContextManager[BinaryIO]:
        """A seekable reader that downloads byte ranges. A small recorded `size` is downloaded
        whole.

        Raises `ObjectMissing` for no object or a tombstone.
        """
        ...


class NamedObjects(Protocol):
    @property
    def bucket(self) -> str: ...

    def create(
        self, object_name: str, *, grant: WriteGrant, content_type: str
    ) -> AbstractContextManager[ObjectSink]:
        """A sink whose object is stored when the block exits cleanly.

        Raises `WriteNotGranted` before anything is opened, and `ObjectNameTaken` on exit.
        """
        ...


class NamedDeletes(Protocol):
    @property
    def bucket(self) -> str: ...

    def names(self, prefix: str) -> list[str]: ...

    def delete(self, object_name: str) -> bool:
        """Returns whether the bucket had it."""
        ...

    def tombstone(self, object_name: str) -> bool:
        """Put a tombstone, over any object. Returns False when one is already there."""
        ...

    def is_tombstone(self, object_name: str) -> bool: ...


class _Upload:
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
        if self._writer is not None:
            self._writer.close()
            return
        self._blob.upload_from_string(
            self._held.getvalue(), content_type=self._content_type, if_generation_match=0
        )

    def terminate(self) -> None:
        if self._writer is not None:
            self._writer.terminate()

    def stored_as(self, found: storage.Blob | None) -> bool:
        """Whether `found` is this one-request upload's earlier send.

        The client resends when a response is lost, and the repeat meets the object the first send
        stored.
        """
        if self._writer is not None or found is None or _is_tombstone(found):
            return False
        data = self._held.getvalue()
        crc32c = base64.b64encode(google_crc32c.Checksum(data).digest()).decode("ascii")
        return found.size == len(data) and found.crc32c == crc32c


class GcsNamedObjects:
    """With no `tier` the bucket does not take a create."""

    def __init__(self, *, client: storage.Client, bucket: str, tier: str | None = None) -> None:
        self._client = client
        self._bucket = bucket
        self._tier = tier

    @property
    def bucket(self) -> str:
        return self._bucket

    @property
    def tier(self) -> str | None:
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
        found = self._client.bucket(self._bucket).get_blob(object_name)
        return found is not None and not _is_tombstone(found)

    def read(self, object_name: str) -> bytes:
        """Reads only the generation the metadata read found, so a tombstone written between misses.

        Raises `ObjectMissing`.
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
        """A small recorded `size` is read whole and served only at that length, else read by
        ranges.

        Raises `ObjectMissing`.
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
    if isinstance(exc, PreconditionFailed):
        return True
    if isinstance(exc, InvalidResponse):
        response = exc.response
        return getattr(response, "status_code", None) == 412
    return False


SHA256_METADATA_KEY = "sha256"


class SourceObjectMissing(LookupError):
    """Neither bucket has the object."""

    def __init__(self, *, bucket: str, object_name: str) -> None:
        super().__init__(f"gs://{bucket}/{object_name} does not exist")
        self.bucket = bucket
        self.object_name = object_name


class CopyDiffers(RuntimeError):
    """The target's object, or the source, has another size or SHA-256."""

    def __init__(self, *, bucket: str, object_name: str) -> None:
        super().__init__(f"gs://{bucket}/{object_name} differs from its recorded size or SHA-256")
        self.bucket = bucket
        self.object_name = object_name


class NamedCopies(Protocol):
    def copy(self, object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        """Copy `object_name` to the target, create-only. Returns False when an identical copy is
        there.

        Raises `WriteNotGranted`, `ObjectNameTaken` (a tombstone), `SourceObjectMissing` or
        `CopyDiffers`.
        """
        ...


class GcsNamedCopies:
    """Server-side rewrite, create-only, stamping the SHA-256 so a repeat moves no bytes.

    GCS checks the precondition on the completing call, so a tombstone written mid-rewrite wins.
    """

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
